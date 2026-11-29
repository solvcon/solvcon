/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/app/RChromeStyle.hpp> // Must be the first include.

#include <algorithm>
#include <cmath>
#include <utility>

#include <QAbstractButton>
#include <QAction>
#include <QApplication>
#include <QChildEvent>
#include <QColor>
#include <QCoreApplication>
#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QMdiArea>
#include <QMdiSubWindow>
#include <QMenu>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QPen>
#include <QStyleFactory>
#include <QStyleOptionTab>
#include <QStyleOptionTitleBar>
#include <QTabBar>
#include <QToolButton>
#include <QWidget>
#include <Qt>

namespace solvcon
{

namespace
{

char const * const DETACHER_NAME = "subWindowDetacher";
char const * const HOVER_PROPERTY = "solvconChromeDetachHover";
char const * const DRESSED_PROPERTY = "solvconChrome";
char const * const PRESSED_PROPERTY = "solvconChromeDetachPressed";

/// The slots of the buttons, counted from the right end of the bar.
enum ButtonSlot : int
{
    SLOT_CLOSE = 0,
    SLOT_MAXIMIZE = 1,
    SLOT_DETACH = 2,
    SLOT_COUNT = 3
}; /* end enum ButtonSlot */

QRect slot_rect(QRect const & bar, int slot)
{
    int const right = bar.right() - ChromeMetrics::BAR_MARGIN - slot * (ChromeMetrics::BUTTON_SIDE + ChromeMetrics::BUTTON_GAP);
    int const top = bar.top() + (bar.height() - ChromeMetrics::BUTTON_SIDE) / 2;
    return QRect(right - ChromeMetrics::BUTTON_SIDE + 1, top, ChromeMetrics::BUTTON_SIDE, ChromeMetrics::BUTTON_SIDE);
}

QColor blend(QColor const & one, QColor const & other, double ratio)
{
    return QColor::fromRgbF(
        static_cast<float>(one.redF() + (other.redF() - one.redF()) * ratio),
        static_cast<float>(one.greenF() + (other.greenF() - one.greenF()) * ratio),
        static_cast<float>(one.blueF() + (other.blueF() - one.blueF()) * ratio));
}

double luminance(QColor const & color)
{
    auto channel = [](double value)
    {
        return value <= 0.03928 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(color.redF()) + 0.7152 * channel(color.greenF()) + 0.0722 * channel(color.blueF());
}

double contrast(QColor const & one, QColor const & other)
{
    double const lone = luminance(one);
    double const lother = luminance(other);
    return (std::max(lone, lother) + 0.05) / (std::min(lone, lother) + 0.05);
}

/// Step @p color toward the end farther from @p ground until it reads on it at @p floor.
QColor legible(QColor const & color, QColor const & ground, double floor)
{
    QColor const end = luminance(ground) > 0.5 ? QColor(Qt::black) : QColor(Qt::white);
    QColor stepped = color;
    for (int step = 1; step <= 50 && contrast(stepped, ground) < floor; ++step)
    {
        stepped = blend(color, end, step / 50.0);
    }
    return stepped;
}

/// The colors of the bar, mixed from the palette of the sub-window.
struct BarInk
{
    QColor ground;
    QColor rule;
    QColor text;
    QColor glyph;
    QColor hover;
    QColor press;
    QColor accent;

    BarInk(QPalette const & palette, bool active)
    {
        QColor const window = palette.color(QPalette::Window);
        QColor const ink = palette.color(QPalette::WindowText);
        ground = blend(window, ink, active ? ChromeMetrics::GROUND_ACTIVE_MIX : ChromeMetrics::GROUND_INACTIVE_MIX);
        rule = blend(window, ink, ChromeMetrics::RULE_MIX);
        text = active ? ink : legible(blend(ink, ground, 0.45), ground, ChromeMetrics::TEXT_CONTRAST);
        glyph = legible(blend(ink, ground, active ? 0.15 : 0.45), ground, ChromeMetrics::GRAPHIC_CONTRAST);
        hover = blend(ground, ink, ChromeMetrics::HOVER_MIX);
        press = blend(ground, ink, ChromeMetrics::PRESS_MIX);
        accent = legible(palette.color(QPalette::Highlight), ground, ChromeMetrics::GRAPHIC_CONTRAST);
    }
}; /* end struct BarInk */

void draw_glyph(QPainter * painter, QRect const & box, int slot, bool restore, QColor const & color)
{
    QPointF const c = QRectF(box).center();
    double const half = 4.0;
    QPen pen(color, 1.3);
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    painter->setPen(pen);
    painter->setBrush(Qt::NoBrush);
    if (SLOT_CLOSE == slot)
    {
        painter->drawLine(QPointF(c.x() - half, c.y() - half), QPointF(c.x() + half, c.y() + half));
        painter->drawLine(QPointF(c.x() - half, c.y() + half), QPointF(c.x() + half, c.y() - half));
    }
    else if (SLOT_MAXIMIZE == slot && !restore)
    {
        painter->drawRoundedRect(QRectF(c.x() - half, c.y() - half, 2 * half, 2 * half), 1.0, 1.0);
    }
    else if (SLOT_MAXIMIZE == slot)
    {
        painter->drawRoundedRect(QRectF(c.x() - half, c.y() - half + 2, 2 * half - 2, 2 * half - 2), 1.0, 1.0);
        QPainterPath back;
        back.moveTo(c.x() - half + 2, c.y() - half + 2);
        back.lineTo(c.x() - half + 2, c.y() - half);
        back.lineTo(c.x() + half, c.y() - half);
        back.lineTo(c.x() + half, c.y() + half - 2);
        back.lineTo(c.x() + half - 2, c.y() + half - 2);
        painter->drawPath(back);
    }
    else
    {
        // A box with an arrow leaving it by the upper right corner.
        QPainterPath box_path;
        box_path.moveTo(c.x() - 0.5, c.y() - half);
        box_path.lineTo(c.x() - half, c.y() - half);
        box_path.lineTo(c.x() - half, c.y() + half);
        box_path.lineTo(c.x() + half, c.y() + half);
        box_path.lineTo(c.x() + half, c.y() + 0.5);
        painter->drawPath(box_path);
        painter->drawLine(QPointF(c.x() - 0.5, c.y() + 0.5), QPointF(c.x() + half, c.y() - half));
        painter->drawLine(QPointF(c.x() + 1.0, c.y() - half), QPointF(c.x() + half, c.y() - half));
        painter->drawLine(QPointF(c.x() + half, c.y() - half), QPointF(c.x() + half, c.y() - 1.0));
    }
}

/// Whether @p widget is the tab bar of an area in tabbed view.
bool is_area_tab_bar(QWidget const * widget)
{
    return qobject_cast<QTabBar const *>(widget) != nullptr && qobject_cast<QMdiArea const *>(widget->parentWidget()) != nullptr;
}

/// Whether @p tab is on a bar along the top, the only place the area puts its tabs that the chrome draws.
bool is_north(QTabBar::Shape shape)
{
    return QTabBar::RoundedNorth == shape || QTabBar::TriangularNorth == shape;
}

bool is_north(QStyleOptionTab const * tab)
{
    return is_north(tab->shape);
}

/// Whether @p widget is the tab bar of an area in tabbed view along the top, which wears the chrome.
bool is_north_area_bar(QWidget const * widget)
{
    return is_area_tab_bar(widget) && is_north(static_cast<QTabBar const *>(widget)->shape());
}

/// Whether @p widget is a button on a tab of an area in tabbed view.
bool is_area_tab_button(QWidget const * widget)
{
    return widget != nullptr && is_area_tab_bar(widget->parentWidget());
}

QFont tab_font(QWidget const * widget, bool selected)
{
    QFont font = widget->font();
    font.setPixelSize(ChromeMetrics::TITLE_PX);
    font.setWeight(selected ? QFont::DemiBold : QFont::Normal);
    return font;
}

/// The room a tab gives its close button, on its right.
int tab_button_room(QStyleOptionTab const * tab)
{
    return tab->rightButtonSize.isEmpty() ? 0 : ChromeMetrics::BUTTON_SIDE + ChromeMetrics::BUTTON_GAP;
}

/// Lay out the tabs of @p bar and their buttons again, which QTabBar does on a change of style.
void relayout(QTabBar * bar)
{
    QCoreApplication::postEvent(bar, new QEvent(QEvent::StyleChange));
}

/// Paint the ground of a hovered or pressed button and its glyph.
void draw_button(QPainter * painter, QRect const & box, int slot, bool restore, BarInk const & ink, bool hovered, bool pressed)
{
    if (box.isEmpty())
    {
        return;
    }
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);
    if (pressed || hovered)
    {
        painter->setPen(Qt::NoPen);
        painter->setBrush(pressed ? ink.press : ink.hover);
        painter->drawRoundedRect(QRectF(box), 4.0, 4.0);
    }
    draw_glyph(painter, box, slot, restore, ink.glyph);
    painter->restore();
}

} /* end namespace */

bool chrome_enabled()
{
    return qgetenv("SOLVCON_PILOT_CHROME") != "native";
}

RChromeStyle::RChromeStyle(QStyle * base)
    : QProxyStyle(base)
{
}

int RChromeStyle::pixelMetric(PixelMetric metric, QStyleOption const * option, QWidget const * widget) const
{
    if (qobject_cast<QMdiSubWindow const *>(widget) != nullptr)
    {
        if (PM_TitleBarHeight == metric)
        {
            return ChromeMetrics::BAR_HEIGHT;
        }
        if (PM_MdiSubWindowFrameWidth == metric)
        {
            return 1;
        }
    }
    if (is_area_tab_bar(widget) || is_area_tab_button(widget))
    {
        switch (metric)
        {
        case PM_TabCloseIndicatorWidth:
        case PM_TabCloseIndicatorHeight:
            return ChromeMetrics::BUTTON_SIDE;
        case PM_TabBarTabShiftHorizontal:
        case PM_TabBarTabShiftVertical:
        case PM_TabBarBaseOverlap:
            return 0;
        default:
            break;
        }
    }
    return QProxyStyle::pixelMetric(metric, option, widget);
}

int RChromeStyle::styleHint(StyleHint hint, QStyleOption const * option, QWidget const * widget, QStyleHintReturn * ret) const
{
    if (qobject_cast<QMdiSubWindow const *>(widget) != nullptr)
    {
        // Keep the bar when maximized, on the platforms that would merge it into the menu bar.
        if (SH_Workspace_FillSpaceOnMaximize == hint)
        {
            return 1;
        }
        // The bar spans the sub-window rather than sitting inside a border of 4 pixels.
        if (SH_TitleBar_NoBorder == hint)
        {
            return 1;
        }
        if (SH_TitleBar_AutoRaise == hint)
        {
            return 1;
        }
        // The bar is square. A frame mask from the base (Fusion rounds the top corners) would clip it, and
        // QMdiSubWindow does not refresh the mask while hidden, so a stale one would also cut a resized window.
        if (SH_WindowFrame_Mask == hint)
        {
            return 0;
        }
    }
    if (is_area_tab_bar(widget))
    {
        switch (hint)
        {
        // The platform may put the close button first (macOS) and center or stretch the tabs.
        case SH_TabBar_CloseButtonPosition:
            return QTabBar::RightSide;
        case SH_TabBar_Alignment:
            return Qt::AlignLeft;
        default:
            break;
        }
    }
    return QProxyStyle::styleHint(hint, option, widget, ret);
}

QRect RChromeStyle::subControlRect(ComplexControl control, QStyleOptionComplex const * option, SubControl sub, QWidget const * widget) const
{
    auto const * bar = qstyleoption_cast<QStyleOptionTitleBar const *>(option);
    // QMdiSubWindow asks for the buttons without a widget when it carves them out of the region that moves the
    // window. Only sub-windows wear this style, so a title bar without a widget is still ours; answering with the
    // base style's buttons would leave ours inside the move region, and a press on them would start a drag.
    bool const ours = widget == nullptr || qobject_cast<QMdiSubWindow const *>(widget) != nullptr;
    if (CC_TitleBar != control || bar == nullptr || !ours)
    {
        return QProxyStyle::subControlRect(control, option, sub, widget);
    }
    QRect const rect = bar->rect;
    switch (sub)
    {
    case SC_TitleBarCloseButton:
        return (bar->titleBarFlags & Qt::WindowSystemMenuHint) ? slot_rect(rect, SLOT_CLOSE) : QRect();
    case SC_TitleBarMaxButton:
    case SC_TitleBarNormalButton:
        return (bar->titleBarFlags & Qt::WindowMaximizeButtonHint) ? slot_rect(rect, SLOT_MAXIMIZE) : QRect();
    case SC_TitleBarLabel:
    {
        int const used = hasDetacher(widget) ? SLOT_COUNT : SLOT_DETACH;
        QRect const leftmost = slot_rect(rect, used - 1);
        return QRect(rect.left() + ChromeMetrics::BAR_MARGIN + 2, rect.top(), std::max(0, leftmost.left() - rect.left() - 2 * ChromeMetrics::BAR_MARGIN), rect.height());
    }
    default:
        // No icon, no minimize, no shade, no help: the system menu opens on a right click of the bar.
        return QRect();
    }
}

QStyle::SubControl RChromeStyle::hitTestComplexControl(ComplexControl control, QStyleOptionComplex const * option, QPoint const & pos, QWidget const * widget) const
{
    auto const * bar = qstyleoption_cast<QStyleOptionTitleBar const *>(option);
    if (CC_TitleBar != control || bar == nullptr || qobject_cast<QMdiSubWindow const *>(widget) == nullptr)
    {
        return QProxyStyle::hitTestComplexControl(control, option, pos, widget);
    }
    if (!bar->rect.contains(pos))
    {
        return SC_None;
    }
    if (hasDetacher(widget) && slot_rect(bar->rect, SLOT_DETACH).contains(pos))
    {
        return SC_None;
    }
    SubControl const maxsub = (bar->titleBarState & Qt::WindowMaximized) ? SC_TitleBarNormalButton : SC_TitleBarMaxButton;
    for (SubControl sub : {SC_TitleBarCloseButton, maxsub})
    {
        if (subControlRect(control, option, sub, widget).contains(pos))
        {
            return sub;
        }
    }
    return SC_TitleBarLabel;
}

void RChromeStyle::drawComplexControl(ComplexControl control, QStyleOptionComplex const * option, QPainter * painter, QWidget const * widget) const
{
    auto const * bar = qstyleoption_cast<QStyleOptionTitleBar const *>(option);
    if (CC_TitleBar != control || bar == nullptr || widget == nullptr || qobject_cast<QMdiSubWindow const *>(widget) == nullptr)
    {
        QProxyStyle::drawComplexControl(control, option, painter, widget);
        return;
    }
    // QMdiSubWindow fills the option's palette from title bar colors of its own, so read the widget's.
    bool const active = bar->state & State_Active;
    BarInk const ink(widget->palette(), active);
    QRect const rect = bar->rect;

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, false);
    painter->fillRect(rect, ink.ground);
    if (active)
    {
        painter->fillRect(QRect(rect.left(), rect.bottom() + 1 - ChromeMetrics::ACCENT_WIDTH, rect.width(), ChromeMetrics::ACCENT_WIDTH), ink.accent);
    }
    else
    {
        painter->fillRect(QRect(rect.left(), rect.bottom(), rect.width(), 1), ink.rule);
    }

    QFont font = widget->font();
    font.setPixelSize(ChromeMetrics::TITLE_PX);
    font.setWeight(active ? QFont::DemiBold : QFont::Normal);
    painter->setFont(font);
    painter->setPen(ink.text);
    QRect const label = subControlRect(control, option, SC_TitleBarLabel, widget);
    QString const text = QFontMetrics(font).elidedText(bar->text, Qt::ElideRight, label.width());
    painter->drawText(label, Qt::AlignVCenter | Qt::AlignLeft, text);

    bool const maximized = bar->titleBarState & Qt::WindowMaximized;
    bool const over = bar->state & State_MouseOver;
    bool const sunken = bar->state & State_Sunken;
    SubControl const maxsub = maximized ? SC_TitleBarNormalButton : SC_TitleBarMaxButton;
    for (auto const & [sub, slot] : {std::pair{SC_TitleBarCloseButton, SLOT_CLOSE}, std::pair{maxsub, SLOT_MAXIMIZE}})
    {
        bool const hit = bar->activeSubControls & sub;
        draw_button(painter, subControlRect(control, option, sub, widget), slot, maximized, ink, hit && over, hit && sunken);
    }
    if (hasDetacher(widget))
    {
        draw_button(painter, slot_rect(rect, SLOT_DETACH), SLOT_DETACH, maximized, ink, widget->property(HOVER_PROPERTY).toBool(), false);
    }
    painter->restore();
}

void RChromeStyle::drawPrimitive(PrimitiveElement element, QStyleOption const * option, QPainter * painter, QWidget const * widget) const
{
    if (PE_FrameWindow == element && qobject_cast<QMdiSubWindow const *>(widget) != nullptr)
    {
        BarInk const ink(widget->palette(), option->state & State_Active);
        painter->save();
        painter->setPen(QPen(ink.rule, 1));
        painter->setBrush(Qt::NoBrush);
        painter->drawRect(option->rect.adjusted(0, 0, -1, -1));
        painter->restore();
        return;
    }
    // RChromeFilter paints the ground of the whole bar, under the fades of the platform too.
    bool const ground = PE_FrameTabBarBase == element || PE_IndicatorTabTearLeft == element || PE_IndicatorTabTearRight == element;
    if (ground && is_north_area_bar(widget))
    {
        return;
    }
    // QStyleSheetStyle hands the close button over as its tab bar, so either may come.
    if (PE_IndicatorTabClose == element && (is_area_tab_button(widget) || is_area_tab_bar(widget)))
    {
        QWidget const * bar = is_area_tab_bar(widget) ? widget : widget->parentWidget();
        bool const selected = option->state & State_Selected;
        BarInk ink(bar->palette(), selected);
        if (!selected)
        {
            // In the ink of the title beside it, which reads at the floor of text.
            ink.glyph = ink.text;
        }
        bool const enabled = option->state & State_Enabled;
        // CloseButton says hover with State_Raised.
        bool const hovered = option->state & State_Raised;
        draw_button(painter, option->rect, SLOT_CLOSE, false, ink, enabled && hovered, enabled && (option->state & State_Sunken));
        return;
    }
    QProxyStyle::drawPrimitive(element, option, painter, widget);
}

void RChromeStyle::drawControl(ControlElement element, QStyleOption const * option, QPainter * painter, QWidget const * widget) const
{
    auto const * tab = qstyleoption_cast<QStyleOptionTab const *>(option);
    bool const ours = CE_TabBarTab == element || CE_TabBarTabShape == element || CE_TabBarTabLabel == element;
    if (!ours || tab == nullptr || !is_north(tab) || !is_area_tab_bar(widget))
    {
        QProxyStyle::drawControl(element, option, painter, widget);
        return;
    }
    if (CE_TabBarTab == element)
    {
        drawControl(CE_TabBarTabShape, option, painter, widget);
        drawControl(CE_TabBarTabLabel, option, painter, widget);
        return;
    }
    bool const selected = tab->state & State_Selected;
    // The area disables the tab of a window it hides, such as one detached to its own window.
    bool const enabled = tab->state & State_Enabled;
    BarInk const ink(widget->palette(), selected);
    QRect const rect = tab->rect;
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, false);
    if (CE_TabBarTabShape == element)
    {
        if (selected)
        {
            painter->fillRect(rect, ink.ground);
        }
        else if (enabled && (tab->state & State_MouseOver))
        {
            painter->fillRect(rect, blend(ink.ground, ink.hover, 0.5));
        }
        painter->fillRect(visualRect(tab->direction, rect, QRect(rect.right(), rect.top(), 1, rect.height() - 1)), ink.rule);
        if (selected)
        {
            painter->fillRect(QRect(rect.left(), rect.bottom() + 1 - ChromeMetrics::ACCENT_WIDTH, rect.width(), ChromeMetrics::ACCENT_WIDTH), ink.accent);
        }
    }
    else
    {
        QFont const font = tab_font(widget, selected);
        painter->setFont(font);
        painter->setPen(enabled ? ink.text : blend(ink.text, ink.ground, 0.5));
        QRect const label = subElementRect(SE_TabBarTabText, option, widget);
        painter->drawText(label, visualAlignment(tab->direction, Qt::AlignVCenter | Qt::AlignLeft), QFontMetrics(font).elidedText(tab->text, Qt::ElideRight, label.width()));
    }
    painter->restore();
}

QSize RChromeStyle::sizeFromContents(ContentsType type, QStyleOption const * option, QSize const & size, QWidget const * widget) const
{
    auto const * tab = qstyleoption_cast<QStyleOptionTab const *>(option);
    if (CT_TabBarTab != type || tab == nullptr || !is_north(tab) || !is_area_tab_bar(widget))
    {
        return QProxyStyle::sizeFromContents(type, option, size, widget);
    }
    // Measured in the weight of a current tab, so a tab keeps its width when it becomes current.
    int const text = QFontMetrics(tab_font(widget, true)).horizontalAdvance(tab->text);
    int const width = 2 * ChromeMetrics::BAR_MARGIN + 2 + text + ChromeMetrics::BUTTON_GAP + tab_button_room(tab);
    return QSize(std::clamp(width, ChromeMetrics::TAB_MIN_WIDTH, ChromeMetrics::TAB_MAX_WIDTH), ChromeMetrics::BAR_HEIGHT);
}

QRect RChromeStyle::subElementRect(SubElement element, QStyleOption const * option, QWidget const * widget) const
{
    auto const * tab = qstyleoption_cast<QStyleOptionTab const *>(option);
    if (tab == nullptr || !is_north(tab) || !is_area_tab_bar(widget))
    {
        return QProxyStyle::subElementRect(element, option, widget);
    }
    QRect const rect = tab->rect;
    switch (element)
    {
    case SE_TabBarTabRightButton:
    {
        int const side = ChromeMetrics::BUTTON_SIDE;
        return visualRect(tab->direction, rect, QRect(rect.right() - ChromeMetrics::BAR_MARGIN - side + 1, rect.top() + (rect.height() - side) / 2, side, side));
    }
    case SE_TabBarTabLeftButton:
        return QRect();
    case SE_TabBarTabText:
    {
        int const left = rect.left() + ChromeMetrics::BAR_MARGIN + 2;
        int const right = rect.right() - ChromeMetrics::BAR_MARGIN - tab_button_room(tab);
        return visualRect(tab->direction, rect, QRect(left, rect.top(), std::max(0, right - left), rect.height()));
    }
    default:
        return QProxyStyle::subElementRect(element, option, widget);
    }
}

bool RChromeStyle::hasDetacher(QWidget const * subwin)
{
    return subwin != nullptr && subwin->findChild<QObject *>(DETACHER_NAME, Qt::FindDirectChildrenOnly) != nullptr;
}

QRect RChromeStyle::detachRect(QMdiSubWindow const * subwin)
{
    // The tabbed view draws no bar, so the content starts where the button would be.
    QMdiArea const * area = subwin != nullptr ? subwin->mdiArea() : nullptr;
    if (!hasDetacher(subwin) || (area != nullptr && QMdiArea::TabbedView == area->viewMode()))
    {
        return QRect();
    }
    return detachRect(subwin->width());
}

QRect RChromeStyle::detachRect(int width)
{
    return slot_rect(QRect(0, 0, width, ChromeMetrics::BAR_HEIGHT), SLOT_DETACH);
}

RChromeFilter::RChromeFilter(QMdiArea * area, RChromeStyle * style)
    : QObject(area)
    , m_style(style)
{
    area->viewport()->installEventFilter(this);
    // The tab bar of the tabbed view is a child of the area, not of its viewport.
    area->installEventFilter(this);
}

void RChromeFilter::dress(QTabBar * bar)
{
    if (bar->property(DRESSED_PROPERTY).toBool())
    {
        return;
    }
    bar->setProperty(DRESSED_PROPERTY, true);
    bar->setStyle(m_style);
    bar->setAttribute(Qt::WA_Hover, true);
    bar->setDrawBase(false);
    bar->setExpanding(false);
    // The style elides the title in the chrome type; QTabBar would elide it ahead in the font of the bar.
    bar->setElideMode(Qt::ElideNone);
    bar->setUsesScrollButtons(true);
    bar->installEventFilter(this);
    // The area makes a new bar for each tabbed view, and from the second on adds the tabs to it before it is
    // polished, so their close buttons sit where the platform puts them, the left on macOS. QTabBar finds the
    // button of a tab on the side the style names, so move them over.
    for (int index = 0; index < bar->count(); ++index)
    {
        QWidget * button = bar->tabButton(index, QTabBar::LeftSide);
        if (button != nullptr && button->inherits("CloseButton") && bar->tabButton(index, QTabBar::RightSide) == nullptr)
        {
            bar->setTabButton(index, QTabBar::LeftSide, nullptr);
            bar->setTabButton(index, QTabBar::RightSide, button);
        }
    }
    bool dressed = false;
    for (auto * button : bar->findChildren<QAbstractButton *>(Qt::FindDirectChildrenOnly))
    {
        dressed = dressTabButton(button) || dressed;
    }
    if (dressed)
    {
        relayout(bar);
    }
}

bool RChromeFilter::dressTabButton(QAbstractButton * button)
{
    // The close buttons draw through the style of their own; the scroll arrows stay native.
    if (qobject_cast<QToolButton *>(button) != nullptr || button->property(DRESSED_PROPERTY).toBool())
    {
        return false;
    }
    button->setProperty(DRESSED_PROPERTY, true);
    button->setStyle(m_style);
    // The bar sizes a button as it adds it, and places it by the style.
    button->resize(button->sizeHint());
    return true;
}

bool RChromeFilter::onTabBar(QTabBar * bar, QEvent * event)
{
    if (QEvent::ChildPolished == event->type())
    {
        // A tab added later shows its close button, which polishes it.
        auto * button = qobject_cast<QAbstractButton *>(static_cast<QChildEvent *>(event)->child());
        if (button != nullptr && dressTabButton(button))
        {
            relayout(bar);
        }
        return false;
    }
    if (QEvent::Paint == event->type() && is_north(bar->shape()))
    {
        // Under the tabs, before QTabBar paints them: the ground of the whole bar and its rule.
        BarInk const ink(bar->palette(), false);
        QPainter painter(bar);
        QRect const rect = bar->rect();
        painter.fillRect(rect, ink.ground);
        painter.fillRect(QRect(rect.left(), rect.bottom(), rect.width(), 1), ink.rule);
    }
    return false;
}

void RChromeFilter::dress(QMdiSubWindow * subwin)
{
    if (subwin->property(DRESSED_PROPERTY).toBool())
    {
        return;
    }
    subwin->setProperty(DRESSED_PROPERTY, true);
    subwin->setStyle(m_style);
    subwin->setAttribute(Qt::WA_Hover, true);
    subwin->installEventFilter(this);
    // The platform icons of the system menu do not match the glyphs of the bar.
    if (QMenu * menu = subwin->systemMenu())
    {
        for (QAction * action : menu->actions())
        {
            action->setIconVisibleInMenu(false);
        }
    }
}

bool RChromeFilter::onSubWindow(QMdiSubWindow * subwin, QEvent * event)
{
    QEvent::Type const type = event->type();
    // A sub-window hides as its widget moves out under the cursor, so it never hears the leave that would clear
    // the hover of the detach button.
    if (QEvent::Hide == type)
    {
        subwin->setProperty(HOVER_PROPERTY, false);
        subwin->setProperty(PRESSED_PROPERTY, false);
        return false;
    }
    if (QEvent::HoverMove == type || QEvent::HoverLeave == type)
    {
        bool hovered = false;
        if (QEvent::HoverMove == type)
        {
            hovered = RChromeStyle::detachRect(subwin).contains(static_cast<QHoverEvent *>(event)->position().toPoint());
        }
        if (hovered != subwin->property(HOVER_PROPERTY).toBool())
        {
            subwin->setProperty(HOVER_PROPERTY, hovered);
            subwin->update(0, 0, subwin->width(), ChromeMetrics::BAR_HEIGHT);
        }
        return false;
    }
    bool const pressing = subwin->property(PRESSED_PROPERTY).toBool();
    if (QEvent::MouseMove == type)
    {
        if (pressing && !(static_cast<QMouseEvent *>(event)->buttons() & Qt::LeftButton))
        {
            // The release went elsewhere, such as to a popup that took the grab.
            subwin->setProperty(PRESSED_PROPERTY, false);
            return false;
        }
        // QMdiSubWindow would take a drag from the button for a move from the press it never saw.
        return pressing;
    }
    if (QEvent::MouseButtonPress != type && QEvent::MouseButtonRelease != type && QEvent::MouseButtonDblClick != type)
    {
        return false;
    }
    auto * mouse = static_cast<QMouseEvent *>(event);
    if (Qt::LeftButton != mouse->button())
    {
        return false;
    }
    bool const inside = RChromeStyle::detachRect(subwin).contains(mouse->position().toPoint());
    if (QEvent::MouseButtonRelease == type)
    {
        subwin->setProperty(PRESSED_PROPERTY, false);
        if (pressing && inside)
        {
            QObject * detacher = subwin->findChild<QObject *>(DETACHER_NAME, Qt::FindDirectChildrenOnly);
            // Queued: the detach takes the widget out of the sub-window this event is still in.
            QMetaObject::invokeMethod(detacher, "toggle", Qt::QueuedConnection);
        }
        return pressing;
    }
    // The second press of a double click comes as a double click; only a press starts a click, and a press
    // elsewhere ends one whose release was lost.
    if (QEvent::MouseButtonPress == type)
    {
        subwin->setProperty(PRESSED_PROPERTY, inside);
    }
    return inside;
}

bool RChromeFilter::eventFilter(QObject * watched, QEvent * event)
{
    if (QEvent::ChildPolished == event->type())
    {
        auto * child = static_cast<QChildEvent *>(event)->child();
        if (auto * subwin = qobject_cast<QMdiSubWindow *>(child))
        {
            dress(subwin);
        }
        else if (auto * bar = qobject_cast<QTabBar *>(child); bar != nullptr && is_area_tab_bar(bar))
        {
            dress(bar);
        }
        if (qobject_cast<QTabBar *>(watched) == nullptr)
        {
            return false;
        }
    }
    if (auto * bar = qobject_cast<QTabBar *>(watched))
    {
        return onTabBar(bar, event);
    }
    if (auto * subwin = qobject_cast<QMdiSubWindow *>(watched))
    {
        return onSubWindow(subwin, event);
    }
    return QObject::eventFilter(watched, event);
}

void install_chrome(QMdiArea * area)
{
    if (area == nullptr || !chrome_enabled())
    {
        return;
    }
    // A fresh base: a proxy owns the style it wraps.
    auto * style = new RChromeStyle(QStyleFactory::create(QApplication::style()->name()));
    style->setParent(area);
    new RChromeFilter(area, style);
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
