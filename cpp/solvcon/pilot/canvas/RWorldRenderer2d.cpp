/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/canvas/RWorldRenderer2d.hpp> // Must be the first include.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <solvcon/pilot/theme/theme_qt.hpp>

#include <QBrush>
#include <QColor>
#include <QFontMetricsF>
#include <QLineF>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QStringList>

namespace solvcon
{

namespace
{

constexpr double BASE_GRID_SPACING_PX = 64.0;
constexpr double MIN_GRID_SPACING_PX = 16.0;
constexpr double MAX_GRID_SPACING_PX = 256.0;
constexpr double COORD_TICK_PX = 6.0;

// Cosmetic (zoom-independent) screen widths for world geometry.
constexpr double GEOMETRY_LINE_WIDTH_PX = 1.5;
constexpr int GEOMETRY_POINT_WIDTH_PX = 5;

/// Return a grid spacing in world units that maps to a screen spacing in pixels.
double grid_spacing_world(ViewTransform2dFp64 const & view)
{
    double const target_world = BASE_GRID_SPACING_PX / view.zoom();
    double const exponent = std::floor(std::log10(target_world));
    double const base = std::pow(10.0, exponent);
    double spacing_world = base;
    for (double mult : {1.0, 2.0, 5.0, 10.0})
    {
        double const candidate = base * mult;
        double const candidate_px = view.zoom() * candidate;
        if (candidate_px >= MIN_GRID_SPACING_PX && candidate_px <= MAX_GRID_SPACING_PX)
        {
            return candidate;
        }
        spacing_world = candidate;
    }
    return spacing_world;
}

/**
 * Ascending screen coordinates of the visible grid lines on one axis, as a
 * range so callers iterate with a for-loop instead of a visitor lambda. The
 * grid chrome and the coordinate labels share it, so lines and labels never
 * drift.
 */
class GridLineRange
{
public:
    GridLineRange(double pan, double spacing_px, double extent)
        : m_spacing(spacing_px)
        , m_extent(extent)
        , m_first(spacing_px > 0.0 ? first_line(pan, spacing_px) : extent)
    {
    }

    class Iterator
    {
    public:
        Iterator(double pos, double spacing)
            : m_pos(pos)
            , m_spacing(spacing)
        {
        }

        double operator*() const { return m_pos; }
        Iterator & operator++()
        {
            m_pos += m_spacing;
            return *this;
        }
        bool operator!=(double extent) const { return m_pos < extent; }

    private:
        double m_pos;
        double m_spacing;
    }; /* end class Iterator */

    Iterator begin() const { return Iterator(m_first, m_spacing); }
    double end() const { return m_extent; }

private:
    static double first_line(double pan, double spacing_px)
    {
        double first = std::fmod(pan, spacing_px);
        if (first < 0.0)
        {
            first += spacing_px;
        }
        return first;
    }

    double m_spacing;
    double m_extent;
    double m_first;
}; /* end class GridLineRange */

void paint_chrome(
    QPainter & painter,
    ViewTransform2dFp64 const & view,
    Canvas2dPalette const & palette,
    int width,
    int height)
{
    double const widget_w = static_cast<double>(width);
    double const widget_h = static_cast<double>(height);

    double const spacing_px = view.zoom() * grid_spacing_world(view);

    // Draw minor grid lines in screen space directly.
    QPen minor_pen(qcolor(palette.minor_grid));
    minor_pen.setCosmetic(true);
    minor_pen.setWidth(1);
    painter.setPen(minor_pen);

    for (double sx : GridLineRange(view.pan_x(), spacing_px, widget_w))
    {
        painter.drawLine(QPointF(sx, 0.0), QPointF(sx, widget_h));
    }
    for (double sy : GridLineRange(view.pan_y(), spacing_px, widget_h))
    {
        painter.drawLine(QPointF(0.0, sy), QPointF(widget_w, sy));
    }

    // Draw the world axes through the origin, if visible.
    QPen axis_pen(qcolor(palette.axis));
    axis_pen.setCosmetic(true);
    axis_pen.setWidth(1);
    painter.setPen(axis_pen);
    if (view.pan_y() >= 0.0 && view.pan_y() <= widget_h)
    {
        painter.drawLine(QPointF(0.0, view.pan_y()), QPointF(widget_w, view.pan_y()));
    }
    if (view.pan_x() >= 0.0 && view.pan_x() <= widget_w)
    {
        painter.drawLine(QPointF(view.pan_x(), 0.0), QPointF(view.pan_x(), widget_h));
    }
}

/// Return the decimal places that keep adjacent grid labels distinct.
int coordinate_decimals(double spacing_world)
{
    if (!std::isfinite(spacing_world) || spacing_world <= 0.0)
    {
        return 0;
    }
    double const places = std::ceil(-std::log10(spacing_world));
    return std::clamp(static_cast<int>(places), 0, 12);
}

/// Format a grid coordinate at the grid's own precision, snapping away floating-point noise.
QString format_coordinate(double value, double spacing_world, int decimals)
{
    double const snapped = std::round(value / spacing_world) * spacing_world;
    return QString::number(snapped, 'f', decimals);
}

/**
 * Labels the visible grid lines with their world coordinates and names the two
 * axes. Numerals land on the same lines as paint_chrome's grid; each label,
 * the numerals and the two axis letters alike, is drawn only where it stays on
 * the canvas and clear of the labels already placed, so the set stays readable
 * at any zoom. The per-frame state the placement steps share (metrics, the
 * placed rectangles) lives in members rather than a web of captured lambdas.
 */
class CoordinateLabelPainter
{
public:
    CoordinateLabelPainter(QPainter & painter, ViewTransform2dFp64 const & view, int width, int height)
        : m_painter(painter)
        , m_view(view)
        , m_widget_w(static_cast<double>(width))
        , m_widget_h(static_cast<double>(height))
        , m_spacing_world(grid_spacing_world(view))
        , m_spacing_px(view.zoom() * m_spacing_world)
        , m_metrics(painter.font())
        , m_decimals(coordinate_decimals(m_spacing_world))
        , m_ascent(m_metrics.ascent())
        , m_text_h(m_metrics.height())
    {
    }

    void paint(QColor const & overlay_text_color)
    {
        if (!(m_spacing_px > 0.0) || !std::isfinite(m_spacing_world))
        {
            return;
        }
        m_painter.setPen(overlay_text_color);
        paint_x_row();
        paint_y_column();
        paint_axis_letters();
    }

    /// Screen rectangles of the labels drawn, for other overlays to avoid.
    std::vector<QRectF> const & placed() const { return m_placed; }

private:
    /// On the canvas and clear of every label already placed.
    bool fits(QRectF const & r) const
    {
        if (r.left() < 0.0 || r.top() < 0.0 || r.right() > m_widget_w || r.bottom() > m_widget_h)
        {
            return false;
        }
        for (QRectF const & other : m_placed)
        {
            if (r.intersects(other))
            {
                return false;
            }
        }
        return true;
    }

    void paint_x_row()
    {
        constexpr double PAD = 8.0;
        double const x_baseline = m_widget_h - COORD_TICK_PX - 3.0;
        double last_right = -1.0e300;
        for (double sx : GridLineRange(m_view.pan_x(), m_spacing_px, m_widget_w))
        {
            if (sx <= last_right + PAD) // cheap necessary condition; the rect test refines it
            {
                continue;
            }
            double wx = 0.0, wy = 0.0;
            m_view.world_from_screen(sx, 0.0, wx, wy);
            QString const text = format_coordinate(wx, m_spacing_world, m_decimals);
            double const half = 0.5 * m_metrics.horizontalAdvance(text);
            QRectF const rect(sx - half, x_baseline - m_ascent, 2.0 * half, m_text_h);
            if (!fits(rect))
            {
                continue;
            }
            m_painter.drawLine(QPointF(sx, m_widget_h), QPointF(sx, m_widget_h - COORD_TICK_PX));
            m_painter.drawText(QPointF(sx - half, x_baseline), text);
            m_placed.push_back(rect);
            last_right = sx + half;
        }
    }

    void paint_y_column()
    {
        double const y_shift = 0.5 * (m_ascent - m_metrics.descent());
        double const min_dy = m_text_h + 4.0;
        double const label_x = COORD_TICK_PX + 3.0;
        double last_sy = -1.0e300;
        for (double sy : GridLineRange(m_view.pan_y(), m_spacing_px, m_widget_h))
        {
            if (sy - last_sy < min_dy)
            {
                continue;
            }
            double wx = 0.0, wy = 0.0;
            m_view.world_from_screen(0.0, sy, wx, wy);
            // The x row already carries a 0 at the visible x=0 column, so drop
            // the duplicate here only when that column is actually on screen.
            if (std::round(wy / m_spacing_world) == 0.0 && m_view.pan_x() >= 0.0 && m_view.pan_x() <= m_widget_w)
            {
                continue;
            }
            QString const text = format_coordinate(wy, m_spacing_world, m_decimals);
            QRectF const rect(label_x, sy + y_shift - m_ascent, m_metrics.horizontalAdvance(text), m_text_h);
            if (!fits(rect))
            {
                continue;
            }
            m_painter.drawLine(QPointF(0.0, sy), QPointF(COORD_TICK_PX, sy));
            m_painter.drawText(QPointF(label_x, sy + y_shift), text);
            m_placed.push_back(rect);
            last_sy = sy;
        }
    }

    void paint_axis_letters()
    {
        if (m_view.pan_y() >= 0.0 && m_view.pan_y() <= m_widget_h)
        {
            place_letter(m_widget_w - 12.0, m_view.pan_y() - 4.0, QStringLiteral("x"));
        }
        if (m_view.pan_x() >= 0.0 && m_view.pan_x() <= m_widget_w)
        {
            // A full ascent below the top, so the box clears the top edge.
            place_letter(m_view.pan_x() + 4.0, m_ascent + 2.0, QStringLiteral("y"));
        }
    }

    void place_letter(double base_x, double base_y, QString const & text)
    {
        QRectF const rect(base_x, base_y - m_ascent, m_metrics.horizontalAdvance(text), m_text_h);
        if (fits(rect))
        {
            m_painter.drawText(QPointF(base_x, base_y), text);
            m_placed.push_back(rect);
        }
    }

    QPainter & m_painter;
    ViewTransform2dFp64 const & m_view;
    double m_widget_w;
    double m_widget_h;
    double m_spacing_world;
    double m_spacing_px;
    QFontMetricsF m_metrics;
    int m_decimals;
    double m_ascent;
    double m_text_h;
    std::vector<QRectF> m_placed;
}; /* end class CoordinateLabelPainter */

/// Compact number for shape annotations: enough digits to read, no trailing noise.
QString format_measure(double value)
{
    return QString::number(value, 'g', 4);
}

QString format_point(double x, double y)
{
    return QStringLiteral("(%1, %2)").arg(format_measure(x), format_measure(y));
}

double segment_length(double x0, double y0, double x1, double y1)
{
    double const dx = x1 - x0;
    double const dy = y1 - y0;
    return std::sqrt(dx * dx + dy * dy);
}

/// Return a list of lines describing the shape's geometry, including the id/type line.
QStringList advanced_shape_label(WorldFp64 const & world, int32_t id)
{
    ShapeType const type = world.shape_type_of(id);
    QStringList lines;
    lines << QStringLiteral("#%1 %2").arg(id).arg(QString::fromStdString(shape_type_name(type)));

    switch (type)
    {
    case ShapeType::LINE:
    {
        auto const s = world.shape_segment(id, 0);
        lines << format_point(s.x0(), s.y0());
        lines << format_point(s.x1(), s.y1());
        lines << QStringLiteral("len=%1").arg(format_measure(segment_length(s.x0(), s.y0(), s.x1(), s.y1())));
        break;
    }
    case ShapeType::TRIANGLE:
    {
        auto const s0 = world.shape_segment(id, 0);
        auto const s1 = world.shape_segment(id, 1);
        double const x0 = s0.x0(), y0 = s0.y0();
        double const x1 = s0.x1(), y1 = s0.y1();
        double const x2 = s1.x1(), y2 = s1.y1();
        lines << format_point(x0, y0);
        lines << format_point(x1, y1);
        lines << format_point(x2, y2);
        lines << QStringLiteral("sides=%1, %2, %3")
                     .arg(format_measure(segment_length(x0, y0, x1, y1)),
                          format_measure(segment_length(x1, y1, x2, y2)),
                          format_measure(segment_length(x2, y2, x0, y0)));
        break;
    }
    case ShapeType::RECTANGLE:
    case ShapeType::SQUARE:
    {
        auto const obb = world.shape_obb(id);
        auto const tl = obb.corner(0);
        auto const br = obb.corner(2);
        lines << format_point(tl.x(), tl.y()) + QStringLiteral(" .. ") + format_point(br.x(), br.y());
        lines << QStringLiteral("w=%1 h=%2").arg(format_measure(obb.width()), format_measure(obb.height()));
        break;
    }
    case ShapeType::CIRCLE:
    {
        auto const bb = world.shape_bbox(id);
        double const cx = 0.5 * (bb.min_x() + bb.max_x());
        double const cy = 0.5 * (bb.min_y() + bb.max_y());
        double const r = 0.5 * (bb.max_x() - bb.min_x());
        lines << QStringLiteral("c=%1").arg(format_point(cx, cy));
        lines << QStringLiteral("r=%1").arg(format_measure(r));
        break;
    }
    case ShapeType::ELLIPSE:
    {
        auto const obb = world.shape_obb(id);
        auto const center = obb.center();
        lines << QStringLiteral("c=%1").arg(format_point(center.x(), center.y()));
        lines << QStringLiteral("rx=%1 ry=%2").arg(format_measure(obb.half_width()), format_measure(obb.half_height()));
        break;
    }
    case ShapeType::BEZIER:
    {
        auto const c = world.shape_curve(id, 0);
        lines << format_point(c.x0(), c.y0());
        lines << format_point(c.x3(), c.y3());
        break;
    }
    default:
        break;
    }
    return lines;
}

/**
 * Uniform-grid index of screen rectangles a label must not overlap: placed
 * labels, each shape's padded bbox, and strips over the visible world axes.
 * add() files a rectangle under the CELL-pixel cells it spans; hits() tests a
 * trial only against rectangles in the cells it spans. Cells are clamped to
 * the canvas, bounding the cost of a far-zoomed shape.
 */
struct LabelObstacles
{
    static constexpr double CELL = 128.0;

    explicit LabelObstacles(double canvas_w, double canvas_h)
        : max_cx(cell_of(canvas_w))
        , max_cy(cell_of(canvas_h))
    {
    }

    std::vector<QRectF> rects;
    std::unordered_map<int64_t, std::vector<size_t>> cells;
    int32_t max_cx;
    int32_t max_cy;

    static int64_t key(int32_t cx, int32_t cy)
    {
        return (static_cast<int64_t>(cy) << 32) ^ static_cast<uint32_t>(cx);
    }

    static int32_t cell_of(double v)
    {
        return static_cast<int32_t>(std::floor(v / CELL));
    }

    int32_t clamp_cx(int32_t cx) const { return std::clamp(cx, 0, max_cx); }
    int32_t clamp_cy(int32_t cy) const { return std::clamp(cy, 0, max_cy); }

    void add(QRectF const & r)
    {
        if (!(r.isValid() && r.width() > 0.0 && r.height() > 0.0))
        {
            return;
        }

        size_t const idx = rects.size();
        rects.push_back(r);
        int32_t const cy0 = clamp_cy(cell_of(r.top()));
        int32_t const cy1 = clamp_cy(cell_of(r.bottom()));
        int32_t const cx0 = clamp_cx(cell_of(r.left()));
        int32_t const cx1 = clamp_cx(cell_of(r.right()));
        for (int32_t cy = cy0; cy <= cy1; ++cy)
        {
            for (int32_t cx = cx0; cx <= cx1; ++cx)
            {
                cells[key(cx, cy)].push_back(idx);
            }
        }
    }

    bool hits(QRectF const & trial) const
    {
        int32_t const cy0 = clamp_cy(cell_of(trial.top()));
        int32_t const cy1 = clamp_cy(cell_of(trial.bottom()));
        int32_t const cx0 = clamp_cx(cell_of(trial.left()));
        int32_t const cx1 = clamp_cx(cell_of(trial.right()));
        for (int32_t cy = cy0; cy <= cy1; ++cy)
        {
            for (int32_t cx = cx0; cx <= cx1; ++cx)
            {
                auto const it = cells.find(key(cx, cy));
                if (it == cells.end())
                {
                    continue;
                }
                for (size_t const idx : it->second)
                {
                    if (trial.intersects(rects[idx]))
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    }
}; /* end struct LabelObstacles */

/**
 * Top-left for a block_w by block_h label placed outside `box`, on-canvas and
 * clear of `obstacles`. Tries ten fixed seats flanking the box, then rings at
 * growing radius, and keeps the clear seat nearest the box center. Falls back
 * to the nearest blocked on-canvas seat, or the top-left corner if none fits.
 */
QPointF place_label_block(
    QRectF const & box,
    double block_w,
    double block_h,
    double canvas_w,
    double canvas_h,
    LabelObstacles const & obstacles)
{
    constexpr double MARGIN = 10.0;
    constexpr double PI = 3.14159265358979323846;
    constexpr int MAX_RINGS = 8;

    auto on_canvas = [&](QPointF const & tl)
    {
        return tl.x() >= 2.0 && tl.y() >= 2.0 && tl.x() + block_w <= canvas_w - 2.0 && tl.y() + block_h <= canvas_h - 2.0;
    };

    bool found = false;
    QPointF best(2.0, 2.0);
    double best_dist2 = 1.0e300;
    QPointF fallback(2.0, 2.0);
    double fallback_dist2 = 1.0e300;
    bool have_fallback = false;
    QPointF const anchor = box.center();

    auto consider = [&](QPointF const & tl)
    {
        if (!on_canvas(tl))
        {
            return;
        }
        QRectF const trial(tl.x(), tl.y(), block_w, block_h);
        double const dx = trial.center().x() - anchor.x();
        double const dy = trial.center().y() - anchor.y();
        double const dist2 = dx * dx + dy * dy;
        if (obstacles.hits(trial))
        {
            if (!have_fallback || dist2 < fallback_dist2)
            {
                have_fallback = true;
                fallback_dist2 = dist2;
                fallback = tl;
            }
            return;
        }
        if (!found || dist2 < best_dist2)
        {
            found = true;
            best_dist2 = dist2;
            best = tl;
        }
    };

    consider(QPointF(box.left(), box.top() - block_h - MARGIN));
    consider(QPointF(box.right() + MARGIN, box.top()));
    consider(QPointF(box.right() + MARGIN, box.center().y() - block_h * 0.5));
    consider(QPointF(box.right() + MARGIN, box.bottom() - block_h));
    consider(QPointF(box.left(), box.bottom() + MARGIN));
    consider(QPointF(box.left() - block_w - MARGIN, box.bottom() - block_h));
    consider(QPointF(box.left() - block_w - MARGIN, box.center().y() - block_h * 0.5));
    consider(QPointF(box.left() - block_w - MARGIN, box.top()));
    consider(QPointF(box.center().x() - block_w * 0.5, box.top() - block_h - MARGIN));
    consider(QPointF(box.center().x() - block_w * 0.5, box.bottom() + MARGIN));
    if (found)
    {
        return best;
    }

    double const rx = 0.5 * box.width() + 0.5 * block_w;
    double const ry = 0.5 * box.height() + 0.5 * block_h;
    for (int ring = 0; ring < MAX_RINGS; ++ring)
    {
        double const clear = MARGIN + 8.0 * static_cast<double>(ring);
        int const n_ang = 12 + ring * 4;
        for (int a = 0; a < n_ang; ++a)
        {
            double const ang = (2.0 * PI * static_cast<double>(a)) / static_cast<double>(n_ang);
            double const cx = anchor.x() + (rx + clear) * std::cos(ang);
            double const cy = anchor.y() + (ry + clear) * std::sin(ang);
            consider(QPointF(cx - 0.5 * block_w, cy - 0.5 * block_h));
        }
        if (found)
        {
            return best;
        }
    }
    return have_fallback ? fallback : best;
}

} /* end namespace */

QPointF RWorldRenderer2d::map(double world_x, double world_y) const
{
    return m_view.screen_from_world(Point3dFp64(world_x, world_y)).asQPointF();
}

QPainterPath RWorldRenderer2d::shape_path(int32_t shape_id) const
{
    // Chain the pieces that meet end to start into one subpath, so a closed
    // outline fills as one region; a gap starts a new subpath.
    QPainterPath path;
    QPointF last;
    auto move_or_join = [&](QPointF const & p0)
    {
        if (path.elementCount() == 0 || QLineF(last, p0).length() > 1.0e-6)
        {
            path.moveTo(p0);
        }
    };
    for (size_t i = 0; i < m_world->shape_segment_count(shape_id); ++i)
    {
        auto const s = m_world->shape_segment(shape_id, static_cast<uint32_t>(i));
        move_or_join(map(s.x0(), s.y0()));
        last = map(s.x1(), s.y1());
        path.lineTo(last);
    }
    for (size_t i = 0; i < m_world->shape_curve_count(shape_id); ++i)
    {
        auto const c = m_world->shape_curve(shape_id, static_cast<uint32_t>(i));
        move_or_join(map(c.x0(), c.y0()));
        last = map(c.x3(), c.y3());
        path.cubicTo(map(c.x1(), c.y1()), map(c.x2(), c.y2()), last);
    }
    return path;
}

void RWorldRenderer2d::paint_shape(QPainter & painter, int32_t shape_id) const
{
    ShapeStyle const & style = m_world->shape_style(shape_id);
    auto const rgba = [](uint32_t v)
    {
        return QColor(static_cast<int>((v >> 24) & 0xFFu), static_cast<int>((v >> 16) & 0xFFu), static_cast<int>((v >> 8) & 0xFFu), static_cast<int>(v & 0xFFu));
    };
    QPen pen(style.stroke_rgba != 0 ? rgba(style.stroke_rgba) : qcolor(m_palette.geometry));
    pen.setCosmetic(true);
    pen.setWidthF(style.stroke_width > 0.0f ? style.stroke_width : GEOMETRY_LINE_WIDTH_PX);
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    switch (style.dash)
    {
    case StrokeDash::SOLID: pen.setStyle(Qt::SolidLine); break;
    case StrokeDash::DASH: pen.setStyle(Qt::DashLine); break;
    case StrokeDash::DOT: pen.setStyle(Qt::DotLine); break;
    }
    painter.setPen(pen);
    painter.setBrush(style.has_fill() ? QBrush(rgba(style.fill_rgba)) : QBrush(Qt::NoBrush));
    painter.drawPath(shape_path(shape_id));
    painter.setBrush(Qt::NoBrush);
}

void RWorldRenderer2d::paint(QPainter & painter) const
{
    if (!m_world)
    {
        return;
    }

    // Bare segments and curves, owned by no shape, keep the theme stroke.
    QPen geom_pen(qcolor(m_palette.geometry));
    geom_pen.setCosmetic(true);
    geom_pen.setWidthF(GEOMETRY_LINE_WIDTH_PX);
    painter.setPen(geom_pen);
    painter.setBrush(Qt::NoBrush);
    std::shared_ptr<SegmentPadFp64> segments = m_world->collect_bare_segments();
    for (size_t i = 0; i < segments->size(); ++i)
    {
        painter.drawLine(m_view.screen_from_world(segments->p0(i)).asQPointF(),
                         m_view.screen_from_world(segments->p1(i)).asQPointF());
    }
    std::shared_ptr<CurvePadFp64> curves = m_world->collect_bare_curves();
    if (curves->size() > 0)
    {
        QPainterPath path;
        for (size_t i = 0; i < curves->size(); ++i)
        {
            Bezier3dFp64 const c = curves->get(i);
            path.moveTo(m_view.screen_from_world(c.p0()).asQPointF());
            path.cubicTo(m_view.screen_from_world(c.p1()).asQPointF(),
                         m_view.screen_from_world(c.p2()).asQPointF(),
                         m_view.screen_from_world(c.p3()).asQPointF());
        }
        painter.drawPath(path);
    }

    // Shapes in creation order, so a filled shape covers the ones drawn
    // before it, as a sheet of paper laid on top would.
    for (size_t slot = 0; slot < m_world->shape_slot_count(); ++slot)
    {
        auto const id = static_cast<int32_t>(slot);
        if (m_world->shape_is_live(id))
        {
            paint_shape(painter, id);
        }
    }

    // 0D standalone points as dots with a fixed pixel size at any zoom.
    std::shared_ptr<PointPadFp64> const & points = m_world->points();
    if (points->size() > 0)
    {
        QPen point_pen(qcolor(m_palette.geometry));
        point_pen.setCosmetic(true);
        point_pen.setWidth(GEOMETRY_POINT_WIDTH_PX);
        point_pen.setCapStyle(Qt::RoundCap);
        painter.setPen(point_pen);
        for (size_t i = 0; i < points->size(); ++i)
        {
            painter.drawPoint(m_view.screen_from_world(points->get(i)).asQPointF());
        }
    }
}

void RWorldRenderer2d::paint_shape_annotations(
    QPainter & painter, int width, int height, std::vector<QRectF> const & reserved) const
{
    // Visible world rectangle from the two screen corners; world +Y is up, so
    // screen-top maps to the larger world y.
    double left = 0.0, top = 0.0, right = 0.0, bottom = 0.0;
    m_view.world_from_screen(0.0, 0.0, left, top);
    m_view.world_from_screen(static_cast<double>(width), static_cast<double>(height), right, bottom);

    std::vector<int32_t> const ids = m_world->query_visible(
        std::min(left, right), std::min(top, bottom), std::max(left, right), std::max(top, bottom));

    QColor const label_text_color = qcolor(m_palette.overlay_text);
    QColor const label_highlight_color = qcolor(m_palette.overlay_highlight);

    QPen bbox_pen(qcolor(m_palette.overlay_bbox));
    bbox_pen.setCosmetic(true);
    bbox_pen.setWidthF(1.0);
    bbox_pen.setStyle(Qt::DashLine);
    QPen highlight_pen(label_highlight_color);
    highlight_pen.setCosmetic(true);
    highlight_pen.setWidthF(2.0);
    highlight_pen.setStyle(Qt::DashLine);

    bool const place_labels = m_overlay.advanced_labels || m_overlay.shape_ids;
    constexpr double PAD = 4.0;
    constexpr double AXIS_HALF = 5.0;
    LabelObstacles obstacles(static_cast<double>(width), static_cast<double>(height));
    std::vector<QRectF> boxes;
    boxes.reserve(ids.size());
    for (int32_t const id : ids)
    {
        auto const bb = m_world->shape_bbox(id);
        QRectF box(map(bb.min_x(), bb.max_y()), map(bb.max_x(), bb.min_y()));
        box = box.normalized().adjusted(-PAD, -PAD, PAD, PAD);
        boxes.push_back(box);
        if (place_labels)
        {
            obstacles.add(box);
        }
    }
    if (place_labels && m_view.pan_y() >= 0.0 && m_view.pan_y() <= static_cast<double>(height))
    {
        obstacles.add(QRectF(
            0.0, m_view.pan_y() - AXIS_HALF, static_cast<double>(width), 2.0 * AXIS_HALF));
    }
    if (place_labels && m_view.pan_x() >= 0.0 && m_view.pan_x() <= static_cast<double>(width))
    {
        obstacles.add(QRectF(
            m_view.pan_x() - AXIS_HALF, 0.0, 2.0 * AXIS_HALF, static_cast<double>(height)));
    }
    if (place_labels)
    {
        for (QRectF const & r : reserved)
        {
            obstacles.add(r);
        }
    }

    // Cap how many shapes get a text label. Past this many visible shapes the
    // labels overlap into an unreadable mass, and each placement searches the
    // obstacle index, so an uncapped count degrades to quadratic work on a
    // dense canvas. Bounding boxes and the highlight box stay drawn for all
    // shapes (both are cheap), and the highlighted shape is always labeled.
    constexpr size_t MAX_LABELED_SHAPES = 200;

    QFontMetricsF const metrics(painter.font());
    double const line_h = metrics.lineSpacing();
    size_t labels_drawn = 0;
    for (size_t i = 0; i < ids.size(); ++i)
    {
        int32_t const id = ids[i];
        QRectF const & box = boxes[i];
        bool const highlighted = (id == m_overlay.highlight_id);

        if (m_overlay.bounding_boxes || highlighted)
        {
            painter.setPen(highlighted ? highlight_pen : bbox_pen);
            painter.setBrush(Qt::NoBrush);
            painter.drawRect(box.adjusted(PAD, PAD, -PAD, -PAD));
        }
        bool const label_this = place_labels && (highlighted || labels_drawn < MAX_LABELED_SHAPES);
        if (!label_this)
        {
            continue;
        }
        ++labels_drawn;

        QStringList rows;
        if (m_overlay.advanced_labels)
        {
            rows = advanced_shape_label(*m_world, id);
        }
        else
        {
            rows << QStringLiteral("#%1 %2")
                        .arg(id)
                        .arg(QString::fromStdString(shape_type_name(m_world->shape_type_of(id))));
        }
        double widest = 0.0;
        for (QString const & row : rows)
        {
            widest = std::max(widest, metrics.horizontalAdvance(row));
        }
        double const block_w = widest + 4.0;
        double const block_h = line_h * static_cast<double>(rows.size()) + 2.0;

        QPointF const tl = place_label_block(
            box, block_w, block_h, static_cast<double>(width), static_cast<double>(height), obstacles);
        QRectF const placed(tl.x(), tl.y(), block_w, block_h);
        obstacles.add(placed);

        painter.setPen(highlighted ? label_highlight_color : label_text_color);
        painter.drawText(placed, Qt::AlignLeft | Qt::AlignTop, rows.join(QChar('\n')));
    }
}

void RWorldRenderer2d::paint_overlay(QPainter & painter, int width, int height) const
{
    // Coordinate labels paint first, so shape labels (drawn last, on top) must
    // treat their rectangles as obstacles or a gutter shape label lands over
    // the coordinate text.
    std::vector<QRectF> coord_labels;
    if (m_overlay.coordinate_labels)
    {
        CoordinateLabelPainter labels(painter, m_view, width, height);
        labels.paint(qcolor(m_palette.overlay_text));
        coord_labels = labels.placed();
    }
    if (m_world && m_overlay.shape_annotations())
    {
        paint_shape_annotations(painter, width, height, coord_labels);
    }
}

void RWorldRenderer2d::paint_canvas(QPainter & painter, int width, int height, bool full_canvas) const
{
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.fillRect(0, 0, width, height, qcolor(m_palette.background));

    if (full_canvas)
    {
        paint_chrome(painter, m_view, m_palette, width, height);
    }

    paint(painter);

    if (full_canvas)
    {
        // Origin dot (cosmetic, fixed pixel size regardless of zoom).
        QPen origin_pen(qcolor(m_palette.origin));
        origin_pen.setCosmetic(true);
        origin_pen.setWidth(6);
        origin_pen.setCapStyle(Qt::RoundCap);
        painter.setPen(origin_pen);
        painter.drawPoint(QPointF(m_view.pan_x(), m_view.pan_y()));
    }

    if (m_overlay.any())
    {
        paint_overlay(painter, width, height);
    }
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
