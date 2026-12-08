/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/canvas/R2DWidget.hpp> // Must be the first include.

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <utility>

#include <solvcon/pilot/common/cursor.hpp>
#include <solvcon/pilot/theme/RThemeManager.hpp>
#include <solvcon/pilot/theme/theme_qt.hpp>

#include <QColor>
#include <QImage>
#include <QKeyEvent>
#include <QLineF>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPixmap>
#include <QPolygonF>
#include <QRectF>
#include <QResizeEvent>
#include <QString>
#include <QSvgGenerator>
#include <QWheelEvent>

namespace solvcon
{

namespace
{

// One wheel revolution (360 degrees) doubles the zoom.
constexpr double ZOOM_STEP_PER_DEGREE = 1.0 / 360.0;

constexpr double MIN_ZOOM = 1.0e-6;
constexpr double MAX_ZOOM = 1.0e6;

// Drags spanning fewer than this many screen pixels commit nothing, so a
// stray click in a shape tool does not drop a degenerate shape into the
// world.
constexpr double MIN_DRAW_DRAG_PX = 2.0;

// Screen-pixel slop for picking a shape with the select tool. Converted to a
// world tolerance through the current zoom so thin shapes stay selectable.
constexpr double PICK_TOLERANCE_PX = 5.0;

// Rotate-handle geometry in cosmetic screen pixels: the outward gap from the
// shape's corner, the drawn knob radius, and the hit radius.
constexpr double ROTATE_HANDLE_GAP_PX = 16.0;
constexpr double ROTATE_HANDLE_RADIUS_PX = 5.0;
constexpr double ROTATE_HANDLE_HIT_PX = 9.0;

// How far outside a corner of the selection box the pointer still rotates the
// shape, in screen pixels.
constexpr double ROTATE_CORNER_ZONE_PX = 20.0;

// Scale-handle geometry in cosmetic screen pixels: the half side of the square
// drawn on each corner of the selection box, and how far from a corner a press
// still grabs it.
constexpr double SCALE_HANDLE_HALF_PX = 4.0;
constexpr double SCALE_HANDLE_HIT_PX = 7.0;

// The least width or height a scale drag squeezes a shape to, in screen pixels.
constexpr double MIN_SCALE_EXTENT_PX = 2.0;

// A handle cursor is redrawn only when the direction it faces turns by more
// than this, in radians.
constexpr double HANDLE_CURSOR_STEP = 0.05;

// How far an arrow key nudges the selection, in screen pixels, and with Shift.
constexpr double NUDGE_PX = 1.0;
constexpr double NUDGE_SHIFT_PX = 10.0;

// How far a duplicate lands down and to the right of its source, in screen pixels.
constexpr double DUPLICATE_OFFSET_PX = 10.0;

// A selection box side shorter than this on screen is flat, as a line's is.
constexpr double FLAT_BOX_PX = 1.0;

/// Arrowhead at `end` pointing along the unit direction `dir`.
QPolygonF arrow_head(QPointF const & end, QPointF const & dir)
{
    QPointF const normal(-dir.y(), dir.x());
    QPolygonF tri;
    tri << end + dir * 3.5 << end - dir * 2.0 + normal * 3.5 << end - dir * 2.0 - normal * 3.5;
    return tri;
}

/**
 * A 32-pixel cursor of the double arrow `path` with arrowheads `heads`, drawn
 * about the hotspot at its center and turned by `angle` radians (screen, y
 * down). A white halo goes under the black arrow so it reads on any fill.
 */
QCursor arrow_cursor(QPainterPath const & path, std::array<QPolygonF, 2> const & heads, double angle, qreal dpr)
{
    constexpr int SIZE = 32;
    constexpr double HALF = SIZE / 2.0;
    QPixmap pixmap(static_cast<int>(std::ceil(SIZE * dpr)), static_cast<int>(std::ceil(SIZE * dpr)));
    pixmap.setDevicePixelRatio(dpr);
    pixmap.fill(Qt::transparent);

    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.translate(HALF, HALF);
    painter.rotate(angle * 180.0 / std::numbers::pi);
    for (auto const & [color, width] : {std::pair{QColor(Qt::white), 4.0}, std::pair{QColor(Qt::black), 1.6}})
    {
        painter.setPen(QPen(color, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);
        painter.setBrush(color);
        painter.drawPolygon(heads[0]);
        painter.drawPolygon(heads[1]);
    }
    painter.end();
    return QCursor(pixmap, static_cast<int>(HALF), static_cast<int>(HALF));
}

/**
 * A curved double arrow, the cursor that says a drag rotates the shape. The
 * arrow bows away from the pivot along @p angle, the screen direction from
 * the pivot to the pointer, so it hugs the corner it sits over.
 */
QCursor rotate_cursor(double angle, qreal dpr)
{
    // An arc of 100 degrees about a center behind the hotspot, bowing toward
    // +x; arrow_cursor turns it to face `angle`.
    constexpr double RADIUS = 11.0;
    constexpr double SPAN = 50.0 * std::numbers::pi / 180.0;
    constexpr int NSTEP = 16;
    auto arc = [](double t)
    { return QPointF(RADIUS * std::cos(t) - RADIUS + 3.0, RADIUS * std::sin(t)); };
    QPainterPath path(arc(-SPAN));
    for (int i = 1; i <= NSTEP; ++i)
    {
        path.lineTo(arc(-SPAN + 2.0 * SPAN * i / NSTEP));
    }
    // The heads point along the arc's tangent, away from its middle.
    std::array<QPolygonF, 2> const heads{
        arrow_head(arc(-SPAN), QPointF(std::sin(-SPAN), -std::cos(-SPAN))),
        arrow_head(arc(SPAN), QPointF(-std::sin(SPAN), std::cos(SPAN)))};
    return arrow_cursor(path, heads, angle, dpr);
}

/**
 * A straight double arrow, the cursor that says a drag scales the shape. It
 * lies along @p angle, the screen direction from the box's center to the
 * corner being dragged.
 */
QCursor scale_cursor(double angle, qreal dpr)
{
    constexpr double REACH = 9.0;
    QPainterPath path(QPointF(-REACH, 0.0));
    path.lineTo(REACH, 0.0);
    std::array<QPolygonF, 2> const heads{
        arrow_head(QPointF(-REACH, 0.0), QPointF(-1.0, 0.0)),
        arrow_head(QPointF(REACH, 0.0), QPointF(1.0, 0.0))};
    return arrow_cursor(path, heads, angle, dpr);
}

// Node-edit marker sizes in cosmetic screen pixels: the half-width of a node
// square, the radius of a handle knob, and how far from a node or knob a press
// still grabs it.
constexpr double NODE_MARKER_HALF_PX = 3.5;
constexpr double HANDLE_KNOB_RADIUS_PX = 3.0;
constexpr double NODE_HIT_PX = 6.0;

double clamp_zoom(double zoom)
{
    if (!std::isfinite(zoom))
    {
        return 1.0;
    }
    if (zoom < MIN_ZOOM)
    {
        return MIN_ZOOM;
    }
    if (zoom > MAX_ZOOM)
    {
        return MAX_ZOOM;
    }
    return zoom;
}

bool is_finite_view(ViewTransform2dFp64 const & v)
{
    return std::isfinite(v.pan_x()) && std::isfinite(v.pan_y()) && std::isfinite(v.zoom());
}

} /* end namespace */

R2DWidget::R2DWidget(QWidget * parent, Qt::WindowFlags f)
    : QWidget(parent, f)
    , m_tool(make_draw_tool(default_draw_tool_name()))
{
    setFocusPolicy(Qt::StrongFocus);
    setAttribute(Qt::WA_OpaquePaintEvent, true);
    // Hovering near a corner of the selection shows the rotate cursor.
    setMouseTracking(true);
    // Defer centering to the first resizeEvent, when geometry is real.
}

void R2DWidget::setViewTransform(ViewTransform2dFp64 const & v)
{
    if (!is_finite_view(v))
    {
        return;
    }
    m_view = v;
    m_view.set_zoom(clamp_zoom(m_view.zoom()));
    // An explicit view disables the deferred auto-centering.
    m_view_modified = true;
    update();
}

void R2DWidget::resetView()
{
    m_view.reset();
    centerViewOnOrigin();
    // Re-enable auto-centering on later resizes.
    m_view_modified = false;
    update();
}

void R2DWidget::setDrawTool(std::string const & name)
{
    if (name == drawTool())
    {
        return;
    }
    // make_draw_tool throws for an unknown name; let it propagate before any
    // state changes so an invalid request leaves the current tool untouched.
    std::unique_ptr<DrawToolBase> tool = make_draw_tool(name);
    m_tool = std::move(tool);

    finishEdit();
    m_drawing = false;
    m_selected = -1;
    m_editing = -1;
    clearNodeSelection();
    m_drag = EditDrag::None;
    m_handle_cursor = HandleCursor::None;
    // A crosshair signals draw mode; the select tool keeps the default arrow.
    if (m_tool->can_draw_shape())
    {
        setCursor(Qt::CrossCursor);
    }
    else
    {
        unsetCursor();
    }
    update();
}

void R2DWidget::setSelectedShape(int32_t shape_id)
{
    // A draw tool paints no selection; accepting one would leave a rotate
    // handle answering for a selection nothing draws.
    if (m_tool->can_draw_shape())
    {
        return;
    }
    if (shape_id >= 0 && (!m_world || !m_world->shape_is_live(shape_id)))
    {
        return;
    }
    // Normalize every negative to the sentinel picking itself writes.
    if (shape_id < 0)
    {
        shape_id = -1;
    }
    if (shape_id == m_selected)
    {
        return;
    }
    // End a gesture before the selection moves out from under its undo bracket.
    endEditDrag();

    m_selected = shape_id;
    m_editing = -1;
    clearNodeSelection();
    update();
}

int32_t R2DWidget::editingShape() const
{
    // An undo can delete the shape while m_editing still holds its id,
    // so check it is still live.
    return isEditable(m_editing) ? m_editing : -1;
}

void R2DWidget::setEditingShape(int32_t shape_id)
{
    if (shape_id < 0)
    {
        endEditDrag();
        m_editing = -1;
        clearNodeSelection();
        update();
        return;
    }
    if (m_tool->can_draw_shape() || !isEditable(shape_id))
    {
        return;
    }
    endEditDrag();
    m_selected = shape_id;
    m_editing = shape_id;
    clearNodeSelection();
    update();
}

std::shared_ptr<PointPadFp64> R2DWidget::selectedNodes() const
{
    std::shared_ptr<PointPadFp64> out = PointPadFp64::construct(/* ndim */ 2);
    if (editingShape() < 0)
    {
        return out;
    }
    for (ShapePointRef const & ref : m_edit_nodes)
    {
        out->append(worldPointFromRef(ref));
    }
    return out;
}

std::optional<Point3dFp64> R2DWidget::selectedHandle() const
{
    if (editingShape() < 0 || !m_edit_handle)
    {
        return std::nullopt;
    }
    return worldPointFromRef(*m_edit_handle);
}

bool R2DWidget::isEditable(int32_t shape_id) const
{
    return shape_id >= 0 && m_world && m_world->shape_is_live(shape_id) && m_world->shape_type_of(shape_id) != ShapeType::POINT;
}

void R2DWidget::updateWorld(std::shared_ptr<WorldFp64> const & world)
{
    // Close any edit gesture on the outgoing world before swapping it out.
    finishEdit();
    m_world = world;
    // A new world invalidates any shape id we held selected or highlighted;
    // the display toggles persist so the overlay mode carries across worlds.
    m_selected = -1;
    m_editing = -1;
    clearNodeSelection();
    m_overlay.highlight_id = -1;
    m_drag = EditDrag::None;
    update();
}

void R2DWidget::followTheme(RThemeManager * manager)
{
    if (manager == nullptr)
    {
        return;
    }

    auto apply = [this, manager](ThemeVariant)
    {
        setCanvasPalette(manager->canvas2dPalette());
    };
    apply(manager->currentVariant());
    connect(manager, &RThemeManager::themeChanged, this, apply);
}

void R2DWidget::centerViewOnOrigin()
{
    m_view.set_pan_x(static_cast<double>(width()) * 0.5);
    m_view.set_pan_y(static_cast<double>(height()) * 0.5);
}

void R2DWidget::paintEvent(QPaintEvent * /*event*/)
{
    QPainter painter(this);
    constexpr bool full_canvas = true;
    RWorldRenderer2d(m_world.get(), m_view, m_palette, m_overlay)
        .paint_canvas(painter, width(), height(), full_canvas);

    // Rubber-band preview of the shape currently being dragged, if any.
    paintDrawPreview(painter);

    // Selection box and rotate handle for the select tool, if any.
    paintSelection(painter);

    // Nodes and handles of the path in node-edit mode, if any.
    paintNodeEdit(painter);
}

QImage R2DWidget::renderImage(Overlay2dOptions const & overlay) const
{
    // Match grab()'s device-pixel-ratio-aware output: back the image with
    // device pixels and paint in logical coordinates, so a high-DPI export
    // keeps the same resolution as the on-screen frame.
    double const dpr = devicePixelRatioF();
    QImage image(size() * dpr, QImage::Format_ARGB32_Premultiplied);
    image.setDevicePixelRatio(dpr);
    QPainter painter(&image);
    constexpr bool full_canvas = true;
    RWorldRenderer2d(m_world.get(), m_view, m_palette, overlay)
        .paint_canvas(painter, width(), height(), full_canvas);
    return image;
}

bool R2DWidget::saveSvg(std::string const & filename, Overlay2dOptions const & overlay) const
{
    // SVG is resolution-independent: no devicePixelRatioF scaling here,
    // unlike renderImage's raster output.
    QSvgGenerator generator;
    generator.setFileName(QString::fromStdString(filename));
    generator.setSize(size());
    // Without an explicit viewBox, renderers map the unitless drawing
    // coordinates onto the physical size using the CSS 96-DPI convention,
    // which does not match the DPI QSvgGenerator itself used to compute
    // that physical size; the content then renders shrunk into a corner
    // of the canvas, padded with blank space. An identity viewBox pins
    // pixel coordinates 1:1 to the canvas regardless of DPI.
    generator.setViewBox(QRect(QPoint(0, 0), size()));
    generator.setTitle(QStringLiteral("solvcon 2D canvas"));

    QPainter painter;
    if (!painter.begin(&generator))
    {
        return false;
    }
    constexpr bool full_canvas = true;
    RWorldRenderer2d(m_world.get(), m_view, m_palette, overlay)
        .paint_canvas(painter, width(), height(), full_canvas);
    painter.end();
    return true;
}

void R2DWidget::paintDrawPreview(QPainter & painter) const
{
    if (!m_drawing)
    {
        return;
    }
    // avoid painting when the canvas is just re-entered
    if (m_draw_current == m_draw_start)
    {
        return;
    }
    std::array<Point3dFp64, 2> const points{m_draw_start, m_draw_current};
    m_tool->paint_preview(painter, m_view, qcolor(m_palette.draw_preview), points);
}

void R2DWidget::paintSelection(QPainter & painter) const
{
    if (!hasHandles())
    {
        return;
    }
    // The oriented bounding box wraps the shape at any orientation, so the
    // box and its handles rotate together and never separate.
    QPolygonF const box = selectionBoxScreen();

    // Draw the box and the rotate handle knob.
    QColor const selection = qcolor(m_palette.selection);
    QPen pen(selection);
    pen.setCosmetic(true);
    pen.setWidthF(1.5);
    pen.setStyle(Qt::DashLine);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    // A flat box, such as a line's, outlines the shape itself and would paint
    // over its stroke; the handles alone mark that selection.
    bool const flat = QLineF(box[0], box[1]).length() < FLAT_BOX_PX || QLineF(box[1], box[2]).length() < FLAT_BOX_PX;
    if (!flat)
    {
        painter.drawPolygon(box);
    }

    // Short stem from the box's top-left corner out to the rotate knob.
    QPointF const handle = rotateHandlePos();
    pen.setStyle(Qt::SolidLine);
    painter.setPen(pen);
    painter.drawLine(box.front(), handle);
    painter.setBrush(selection);
    painter.drawEllipse(handle, ROTATE_HANDLE_RADIUS_PX, ROTATE_HANDLE_RADIUS_PX);

    // A white square on each corner, where a drag scales the shape.
    painter.setBrush(Qt::white);
    for (QPointF const & corner : box)
    {
        painter.drawRect(QRectF(corner.x() - SCALE_HANDLE_HALF_PX, corner.y() - SCALE_HANDLE_HALF_PX, 2.0 * SCALE_HANDLE_HALF_PX, 2.0 * SCALE_HANDLE_HALF_PX));
    }
}

void R2DWidget::paintNodeEdit(QPainter & painter) const
{
    int32_t const sid = editingShape();
    if (sid < 0)
    {
        return;
    }

    QColor const selection = qcolor(m_palette.selection);
    QColor const node_selection = qcolor(m_palette.node_selection);
    QPen pen(selection);
    pen.setCosmetic(true);
    pen.setWidthF(1.0);
    painter.setPen(pen);

    // A selected knob is drawn in the node-selection color.
    auto draw_knob = [&](QPointF const & at, uint32_t index, PointType type)
    {
        bool const selected = m_edit_handle == ShapePointRef{.index = index, .type = type};
        QColor const color = selected ? node_selection : selection;
        pen.setColor(color);
        painter.setPen(pen);
        painter.setBrush(color);
        painter.drawEllipse(at, HANDLE_KNOB_RADIUS_PX, HANDLE_KNOB_RADIUS_PX);
    };

    // Handle lines run from each curve end to its control point.
    size_t const ncurve = m_world->shape_curve_count(sid);
    for (uint32_t i = 0; i < ncurve; ++i)
    {
        auto const c = m_world->shape_curve(sid, i);
        QPointF const p0 = m_view.screen_from_world(c.p0()).asQPointF();
        QPointF const p1 = m_view.screen_from_world(c.p1()).asQPointF();
        QPointF const p2 = m_view.screen_from_world(c.p2()).asQPointF();
        QPointF const p3 = m_view.screen_from_world(c.p3()).asQPointF();
        pen.setColor(selection);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawLine(p0, p1);
        painter.drawLine(p3, p2);
        draw_knob(p1, i, PointType::B3CURVE_P1);
        draw_knob(p2, i, PointType::B3CURVE_P2);
    }

    // Squares over the handles: a selected node is filled with the
    // node-selection color, the others with the backdrop so a handle line
    // ending at the node does not show through.
    QColor const background = qcolor(m_palette.background);
    for (EditNode const & node : editNodes())
    {
        bool const selected = isNodeSelected(node.p);
        pen.setColor(selected ? node_selection : selection);
        painter.setPen(pen);
        painter.setBrush(selected ? node_selection : background);
        QPointF const n = m_view.screen_from_world(node.p).asQPointF();
        painter.drawRect(QRectF(n.x() - NODE_MARKER_HALF_PX, n.y() - NODE_MARKER_HALF_PX, 2.0 * NODE_MARKER_HALF_PX, 2.0 * NODE_MARKER_HALF_PX));
    }
}

small_vector<R2DWidget::EditNode> R2DWidget::editNodes() const
{
    small_vector<EditNode> nodes;
    int32_t const sid = editingShape();
    if (sid < 0)
    {
        return nodes;
    }

    // The path keeps no order between its segments and curves, so the nodes
    // are the piece endpoints, with the ends that two pieces share listed once.
    // Nodes are compared exactly in world coordinates, so distinct endpoints
    // that land close on screen still count as their own nodes.
    auto add_node = [&nodes](Point3dFp64 const & p, ShapePointRef const & ref)
    {
        for (EditNode const & n : nodes)
        {
            if (n.p == p)
            {
                return;
            }
        }
        nodes.push_back(EditNode{p, ref});
    };

    size_t const ncurve = m_world->shape_curve_count(sid);
    for (uint32_t i = 0; i < ncurve; ++i)
    {
        auto const c = m_world->shape_curve(sid, i);
        add_node(c.p0(), ShapePointRef{.index = i, .type = PointType::B3CURVE_P0});
        add_node(c.p3(), ShapePointRef{.index = i, .type = PointType::B3CURVE_P3});
    }
    size_t const nsegment = m_world->shape_segment_count(sid);
    for (uint32_t i = 0; i < nsegment; ++i)
    {
        auto const s = m_world->shape_segment(sid, i);
        add_node(s.p0(), ShapePointRef{.index = i, .type = PointType::SEGMENT_P0});
        add_node(s.p1(), ShapePointRef{.index = i, .type = PointType::SEGMENT_P1});
    }
    return nodes;
}

Point3dFp64 R2DWidget::worldPointFromRef(ShapePointRef const & ref) const
{
    auto segment = [this, &ref]()
    {
        return m_world->shape_segment(m_editing, ref.index);
    };
    auto curve = [this, &ref]()
    {
        return m_world->shape_curve(m_editing, ref.index);
    };
    switch (ref.type)
    {
    case PointType::SEGMENT_P0: return segment().p0();
    case PointType::SEGMENT_P1: return segment().p1();
    case PointType::B3CURVE_P0: return curve().p0();
    case PointType::B3CURVE_P1: return curve().p1();
    case PointType::B3CURVE_P2: return curve().p2();
    case PointType::B3CURVE_P3: return curve().p3();
    }
    return {};
}

std::optional<ShapePointRef> R2DWidget::hitEditNode(QPointF const & screen_pos) const
{
    std::optional<ShapePointRef> best;
    double best_d = NODE_HIT_PX;
    for (EditNode const & node : editNodes())
    {
        QPointF const d_screen = m_view.screen_from_world(node.p).asQPointF() - screen_pos;
        double const d = std::hypot(d_screen.x(), d_screen.y());
        if (d <= best_d)
        {
            best = node.ref;
            best_d = d;
        }
    }
    return best;
}

std::optional<ShapePointRef> R2DWidget::hitEditHandle(QPointF const & screen_pos) const
{
    std::optional<ShapePointRef> best;
    int32_t const sid = editingShape();
    if (sid < 0)
    {
        return best;
    }
    double best_d = NODE_HIT_PX;
    auto consider = [&](Point3dFp64 const & p, ShapePointRef const & ref)
    {
        QPointF const d_screen = m_view.screen_from_world(p).asQPointF() - screen_pos;
        double const d = std::hypot(d_screen.x(), d_screen.y());
        if (d <= best_d)
        {
            best = ref;
            best_d = d;
        }
    };
    size_t const ncurve = m_world->shape_curve_count(sid);
    for (uint32_t i = 0; i < ncurve; ++i)
    {
        auto const c = m_world->shape_curve(sid, i);
        consider(c.p1(), ShapePointRef{.index = i, .type = PointType::B3CURVE_P1});
        consider(c.p2(), ShapePointRef{.index = i, .type = PointType::B3CURVE_P2});
    }
    return best;
}

bool R2DWidget::isNodeSelected(Point3dFp64 const & w) const
{
    // Compare positions rather than references: any piece end at the node may
    // stand for it.
    for (ShapePointRef const & ref : m_edit_nodes)
    {
        if (worldPointFromRef(ref) == w)
        {
            return true;
        }
    }
    return false;
}

ShapePointRefPad R2DWidget::expandSelectedNodes() const
{
    ShapePointRefPad refs;
    auto add = [&refs](ShapePointRef const & ref)
    {
        if (!refs.contains(ref))
        {
            refs.append(ref);
        }
    };

    // A curve end carries its handle: p1 rides with p0 and p2 with p3.
    size_t const ncurve = m_world->shape_curve_count(m_editing);
    for (uint32_t i = 0; i < ncurve; ++i)
    {
        auto const c = m_world->shape_curve(m_editing, i);
        if (isNodeSelected(c.p0()))
        {
            add(ShapePointRef{.index = i, .type = PointType::B3CURVE_P0});
            add(ShapePointRef{.index = i, .type = PointType::B3CURVE_P1});
        }
        if (isNodeSelected(c.p3()))
        {
            add(ShapePointRef{.index = i, .type = PointType::B3CURVE_P3});
            add(ShapePointRef{.index = i, .type = PointType::B3CURVE_P2});
        }
    }
    size_t const nsegment = m_world->shape_segment_count(m_editing);
    for (uint32_t i = 0; i < nsegment; ++i)
    {
        auto const s = m_world->shape_segment(m_editing, i);
        if (isNodeSelected(s.p0()))
        {
            add(ShapePointRef{.index = i, .type = PointType::SEGMENT_P0});
        }
        if (isNodeSelected(s.p1()))
        {
            add(ShapePointRef{.index = i, .type = PointType::SEGMENT_P1});
        }
    }
    return refs;
}

bool R2DWidget::pressNodeEdit(QPointF const & screen_pos, Qt::KeyboardModifiers modifiers)
{
    if (std::optional<ShapePointRef> const node = hitEditNode(screen_pos))
    {
        Point3dFp64 const w = worldPointFromRef(*node);
        bool const selected = isNodeSelected(w);
        m_edit_handle.reset();
        if (modifiers & Qt::ShiftModifier)
        {
            if (selected)
            {
                // Shift+click on a selected node only drops it; no drag follows.
                small_vector<ShapePointRef> kept;
                for (ShapePointRef const & ref : m_edit_nodes)
                {
                    if (worldPointFromRef(ref) != w)
                    {
                        kept.push_back(ref);
                    }
                }
                m_edit_nodes = kept;
                update();
                return true;
            }
            m_edit_nodes.push_back(*node);
        }
        else if (!selected)
        {
            // A plain click on a selected node keeps the group so it drags together.
            m_edit_nodes.clear();
            m_edit_nodes.push_back(*node);
        }
        m_edit_dragging_points = expandSelectedNodes();
        m_drag = EditDrag::Node;
    }
    else if (std::optional<ShapePointRef> const handle = hitEditHandle(screen_pos))
    {
        m_edit_nodes.clear();
        m_edit_handle = *handle;
        m_edit_dragging_points.clear();
        m_edit_dragging_points.append(*handle);
        m_drag = EditDrag::Handle;
    }
    else
    {
        return false;
    }

    m_move_last = m_view.world_from_screen(screen_pos);
    // Bracket the drag so its incremental steps undo as one.
    m_world->begin_operation();
    update();
    return true;
}

void R2DWidget::clearNodeSelection()
{
    m_edit_nodes.clear();
    m_edit_handle.reset();
    m_edit_dragging_points.clear();
}

int32_t R2DWidget::pickShapeAt(QPointF const & screen_pos) const
{
    if (!m_world)
    {
        return -1;
    }
    Point3dFp64 const w = m_view.world_from_screen(screen_pos);
    double const tol = PICK_TOLERANCE_PX / m_view.zoom();
    return m_world->pick_shape(w.x(), w.y(), tol);
}

Point3dFp64 R2DWidget::selectionCenterWorld() const
{
    return m_world->shape_obb(m_selected).center();
}

QPointF R2DWidget::rotateHandlePos() const
{
    // The handle anchor is always at the box's top-left corner (obb corner 0).
    OrientedBoundBox3dFp64 const obb = m_world->shape_obb(m_selected);
    QPointF const anchor = m_view.screen_from_world(obb.corner(0)).asQPointF();
    QPointF const outward = anchor - m_view.screen_from_world(obb.center()).asQPointF();
    double const len = std::hypot(outward.x(), outward.y());
    if (len > 1.0e-9)
    {
        return anchor + outward / len * ROTATE_HANDLE_GAP_PX;
    }
    return anchor;
}

QPointF R2DWidget::rotateHandleScreen() const
{
    if (m_selected < 0 || !m_world || !m_world->shape_is_live(m_selected))
    {
        return QPointF(-1.0, -1.0);
    }
    return rotateHandlePos();
}

bool R2DWidget::hasHandles() const
{
    // Node-edit mode hides the box handles, so nothing answers for them.
    return !m_tool->can_draw_shape() && m_selected >= 0 && m_world && m_world->shape_is_live(m_selected) && editingShape() < 0;
}

QPolygonF R2DWidget::selectionBoxScreen() const
{
    OrientedBoundBox3dFp64 const obb = m_world->shape_obb(m_selected);
    QPolygonF box;
    for (size_t i = 0; i < OrientedBoundBox3dFp64::NCORNER; ++i)
    {
        box << m_view.screen_from_world(obb.corner(i)).asQPointF();
    }
    return box;
}

int R2DWidget::scaleCornerAt(QPointF const & screen_pos) const
{
    if (!hasHandles())
    {
        return -1;
    }
    QPolygonF const box = selectionBoxScreen();
    for (int i = 0; i < box.size(); ++i)
    {
        QPointF const d = screen_pos - box[i];
        if (std::hypot(d.x(), d.y()) <= SCALE_HANDLE_HIT_PX)
        {
            return i;
        }
    }
    return -1;
}

bool R2DWidget::isOnRotateHandle(QPointF const & screen_pos) const
{
    if (!hasHandles())
    {
        return false;
    }
    QPointF const d = screen_pos - rotateHandlePos();
    if (std::hypot(d.x(), d.y()) <= ROTATE_HANDLE_HIT_PX)
    {
        return true;
    }
    // Just outside a corner, past its scale handle, rotates too; inside the
    // box a drag moves the shape.
    if (scaleCornerAt(screen_pos) >= 0)
    {
        return false;
    }
    QPolygonF const box = selectionBoxScreen();
    bool const near_corner = std::any_of(
        box.begin(),
        box.end(),
        [&](QPointF const & corner)
        { return std::hypot(screen_pos.x() - corner.x(), screen_pos.y() - corner.y()) <= ROTATE_CORNER_ZONE_PX; });
    return near_corner && !box.containsPoint(screen_pos, Qt::OddEvenFill);
}

double R2DWidget::angleFromSelectionCenter(QPointF const & screen_pos) const
{
    QPointF const center = m_view.screen_from_world(selectionCenterWorld()).asQPointF();
    return std::atan2(screen_pos.y() - center.y(), screen_pos.x() - center.x());
}

void R2DWidget::showHandleCursor(HandleCursor kind, double angle)
{
    if (m_handle_cursor == kind && std::fabs(std::remainder(angle - m_handle_cursor_angle, 2.0 * std::numbers::pi)) < HANDLE_CURSOR_STEP)
    {
        return;
    }
    setCursor(kind == HandleCursor::Rotate ? rotate_cursor(angle, devicePixelRatioF()) : scale_cursor(angle, devicePixelRatioF()));
    m_handle_cursor = kind;
    m_handle_cursor_angle = angle;
}

void R2DWidget::dropHandleCursor()
{
    if (m_handle_cursor != HandleCursor::None)
    {
        m_handle_cursor = HandleCursor::None;
        unsetCursor();
    }
}

void R2DWidget::updateHoverCursor(QPointF const & screen_pos)
{
    int const corner = scaleCornerAt(screen_pos);
    if (corner >= 0)
    {
        showHandleCursor(HandleCursor::Scale, angleFromSelectionCenter(selectionBoxScreen()[corner]));
    }
    else if (isOnRotateHandle(screen_pos))
    {
        showHandleCursor(HandleCursor::Rotate, angleFromSelectionCenter(screen_pos));
    }
    else
    {
        dropHandleCursor();
    }
}

void R2DWidget::scaleSelectionTo(double wx, double wy, bool keep_ratio)
{
    OrientedBoundBox3dFp64 const obb = m_world->shape_obb(m_selected);
    double const ux = obb.ux(), uy = obb.uy();
    Point3dFp64 const corner = obb.corner(static_cast<size_t>(m_scale_corner));
    // The dragged corner and the pointer, from the pivot along the box's x
    // axis u and y axis v = (-uy, ux).
    double const ca = (corner.x() - m_scale_px) * ux + (corner.y() - m_scale_py) * uy;
    double const cb = -(corner.x() - m_scale_px) * uy + (corner.y() - m_scale_py) * ux;
    double const pa = (wx - m_scale_px) * ux + (wy - m_scale_py) * uy;
    double const pb = -(wx - m_scale_px) * uy + (wy - m_scale_py) * ux;

    // The corner follows the pointer but never crosses the pivot or comes
    // nearer than a couple of pixels, so the factors stay positive. A side
    // with no length (a straight line's height) has nothing to scale.
    double const min_extent = MIN_SCALE_EXTENT_PX / m_view.zoom();
    auto factor = [&](double from, double to)
    { return std::max(from > 0.0 ? to : -to, min_extent) / std::fabs(from); };
    bool const has_a = std::fabs(ca) >= min_extent / 2.0;
    bool const has_b = std::fabs(cb) >= min_extent / 2.0;
    double sx = has_a ? factor(ca, pa) : 1.0;
    double sy = has_b ? factor(cb, pb) : 1.0;
    if (keep_ratio && has_a && has_b)
    {
        sx = std::max(sx, sy);
        sy = sx;
    }
    m_world->scale_shape(m_selected, sx, sy, m_scale_px, m_scale_py);
}

void R2DWidget::finishEdit()
{
    if (m_world && m_drag != EditDrag::None && m_drag != EditDrag::View)
    {
        m_world->end_operation();
    }
}

void R2DWidget::endEditDrag()
{
    if (m_drag == EditDrag::None)
    {
        return;
    }
    finishEdit();
    m_drag = EditDrag::None;
    m_handle_cursor = HandleCursor::None;
    unsetCursor();
}

void R2DWidget::wheelEvent(QWheelEvent * event)
{
    QPointF const pos = event->position();
    double const degrees = static_cast<double>(event->angleDelta().y()) / 8.0;
    double const factor = std::exp(degrees * ZOOM_STEP_PER_DEGREE * std::log(2.0));

    if (!std::isfinite(factor) || !(factor > 0.0))
    {
        event->ignore();
        return;
    }
    m_view.zoom_at_clamped(factor, pos.x(), pos.y(), MIN_ZOOM, MAX_ZOOM);
    m_view_modified = true;
    update();
    event->accept();
}

void R2DWidget::mousePressEvent(QMouseEvent * event)
{
    if (event->button() == Qt::LeftButton)
    {
        QPointF const pos = event->position();
        if (m_tool->can_draw_shape())
        {
            // Anchor the drag in world space so it is robust to any pan or
            // zoom that happens mid-stroke.
            m_draw_start = m_view.world_from_screen(pos);
            m_draw_current = m_draw_start;
            m_drawing = true;
            event->accept();
            return;
        }
        // In node-edit mode a press grabs a node or handle; a press elsewhere
        // on the path drops their selection and leaves the path in place; a
        // press anywhere else leaves the mode and goes on as usual.
        if (editingShape() >= 0)
        {
            if (pressNodeEdit(pos, event->modifiers()))
            {
                event->accept();
                return;
            }
            if (pickShapeAt(pos) == m_editing)
            {
                clearNodeSelection();
                update();
                event->accept();
                return;
            }
            m_editing = -1;
            clearNodeSelection();
        }
        // Select tool: scale or rotate the selection, move a picked shape, or
        // fall back to panning the view on empty space.
        if (int const corner = scaleCornerAt(pos); corner >= 0)
        {
            // The opposite corner stays put while the dragged one follows.
            Point3dFp64 const pivot = m_world->shape_obb(m_selected).corner((static_cast<size_t>(corner) + 2) % OrientedBoundBox3dFp64::NCORNER);
            m_scale_corner = corner;
            m_scale_px = pivot.x();
            m_scale_py = pivot.y();
            // Bracket the scale gesture so its incremental steps undo as one.
            m_world->begin_operation();
            m_drag = EditDrag::Scale;
            showHandleCursor(HandleCursor::Scale, angleFromSelectionCenter(selectionBoxScreen()[corner]));
            event->accept();
            return;
        }
        if (isOnRotateHandle(pos))
        {
            m_rotate_center = selectionCenterWorld();
            Point3dFp64 const arm = m_view.world_from_screen(pos) - m_rotate_center;
            m_rotate_last_angle = std::atan2(arm.y(), arm.x());
            // Bracket the rotate gesture so its incremental steps undo as one.
            m_world->begin_operation();
            m_drag = EditDrag::Rotate;
            showHandleCursor(HandleCursor::Rotate, angleFromSelectionCenter(pos));
            event->accept();
            return;
        }
        int32_t const hit = pickShapeAt(pos);
        if (hit >= 0)
        {
            m_selected = hit;
            m_move_last = m_view.world_from_screen(pos);
            // Bracket the move gesture so its incremental steps undo as one.
            m_world->begin_operation();
            m_drag = EditDrag::Move;
            setCursor(shapeCursor(Qt::SizeAllCursor));
            update();
            event->accept();
            return;
        }
        // Empty space: drop the selection and pan the view.
        m_selected = -1;
        m_drag = EditDrag::View;
        m_last_mouse_pos = pos;
        setCursor(Qt::ClosedHandCursor);
        update();
        event->accept();
        return;
    }
    QWidget::mousePressEvent(event);
}

void R2DWidget::mouseMoveEvent(QMouseEvent * event)
{
    QPointF const pos = event->position();
    if (m_drawing)
    {
        m_draw_current = m_view.world_from_screen(pos);
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::Move)
    {
        Point3dFp64 const w = m_view.world_from_screen(pos);
        if (m_world && m_world->shape_is_live(m_selected))
        {
            m_world->translate_shape(m_selected, w.x() - m_move_last.x(), w.y() - m_move_last.y());
        }
        m_move_last = w;
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::Node || m_drag == EditDrag::Handle)
    {
        Point3dFp64 const w = m_view.world_from_screen(pos);
        if (editingShape() >= 0)
        {
            m_world->move_shape_points(m_editing, m_edit_dragging_points, w.x() - m_move_last.x(), w.y() - m_move_last.y());
        }
        m_move_last = w;
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::Scale)
    {
        Point3dFp64 const target = m_view.world_from_screen(pos);
        if (m_world && m_world->shape_is_live(m_selected))
        {
            scaleSelectionTo(target.x(), target.y(), event->modifiers().testFlag(Qt::ShiftModifier));
            showHandleCursor(HandleCursor::Scale, angleFromSelectionCenter(selectionBoxScreen()[m_scale_corner]));
        }
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::Rotate)
    {
        Point3dFp64 const arm = m_view.world_from_screen(pos) - m_rotate_center;
        double const angle = std::atan2(arm.y(), arm.x());
        if (m_world && m_world->shape_is_live(m_selected))
        {
            m_world->rotate_shape(m_selected, angle - m_rotate_last_angle, m_rotate_center.x(), m_rotate_center.y());
            showHandleCursor(HandleCursor::Rotate, angleFromSelectionCenter(pos));
        }
        m_rotate_last_angle = angle;
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::View)
    {
        QPointF const delta = pos - m_last_mouse_pos;
        m_last_mouse_pos = pos;
        m_view.pan(delta.x(), delta.y());
        m_view_modified = true;
        update();
        event->accept();
        return;
    }
    if (m_drag == EditDrag::None)
    {
        updateHoverCursor(pos);
    }
    QWidget::mouseMoveEvent(event);
}

void R2DWidget::leaveEvent(QEvent * event)
{
    if (m_drag == EditDrag::None)
    {
        dropHandleCursor();
    }
    QWidget::leaveEvent(event);
}

void R2DWidget::mouseReleaseEvent(QMouseEvent * event)
{
    if (event->button() == Qt::LeftButton && m_drawing)
    {
        m_drawing = false;

        double const drag_px = m_view.zoom() * (m_draw_current - m_draw_start).calc_length();

        if (m_world && drag_px >= MIN_DRAW_DRAG_PX)
        {
            std::array<Point3dFp64, 2> const points{m_draw_start, m_draw_current};
            int32_t const created = m_tool->commit(*m_world, points);
            // Hand the new shape over to the select tool, ready to edit.
            if (created >= 0)
            {
                setDrawTool(default_draw_tool_name());
                setSelectedShape(created);
                emit drawToolChanged(QString::fromStdString(drawTool()));
            }
        }

        update();
        event->accept();
        return;
    }
    if (event->button() == Qt::LeftButton && m_drag != EditDrag::None)
    {
        endEditDrag();
        update();
        event->accept();
        return;
    }
    QWidget::mouseReleaseEvent(event);
}

void R2DWidget::mouseDoubleClickEvent(QMouseEvent * event)
{
    if (event->button() == Qt::LeftButton && !m_tool->can_draw_shape())
    {
        int32_t const hit = pickShapeAt(event->position());
        // A quick second click on the path already in the mode, or on one of
        // its nodes, is part of selecting, not a request to re-enter the mode.
        if (editingShape() >= 0 && (hit == m_editing || hitEditNode(event->position())))
        {
            event->accept();
            return;
        }
        if (isEditable(hit))
        {
            setEditingShape(hit);
            event->accept();
            return;
        }
    }
    QWidget::mouseDoubleClickEvent(event);
}

void R2DWidget::keyPressEvent(QKeyEvent * event)
{
    int const key = event->key();
    if ((key == Qt::Key_Return || key == Qt::Key_Enter) && !m_tool->can_draw_shape() && isEditable(m_selected))
    {
        setEditingShape(m_selected);
        event->accept();
        return;
    }
    if (key == Qt::Key_Escape && editingShape() >= 0)
    {
        setEditingShape(-1);
        event->accept();
        return;
    }
    if ((key == Qt::Key_Left || key == Qt::Key_Right || key == Qt::Key_Up || key == Qt::Key_Down) && hasHandles() && m_drag == EditDrag::None)
    {
        nudgeSelection(key, event->modifiers().testFlag(Qt::ShiftModifier));
        event->accept();
        return;
    }
    QWidget::keyPressEvent(event);
}

void R2DWidget::nudgeSelection(int key, bool far)
{
    double const step = (far ? NUDGE_SHIFT_PX : NUDGE_PX) / m_view.zoom();
    double dx = 0.0, dy = 0.0;
    switch (key)
    {
    case Qt::Key_Left: dx = -step; break;
    case Qt::Key_Right: dx = step; break;
    // World y points up while the screen's points down.
    case Qt::Key_Up: dy = step; break;
    case Qt::Key_Down: dy = -step; break;
    default: return;
    }
    // Each press is its own undo step.
    m_world->begin_operation();
    m_world->translate_shape(m_selected, dx, dy);
    m_world->end_operation();
    update();
}

int32_t R2DWidget::duplicateSelection()
{
    if (!hasHandles() || m_drag != EditDrag::None)
    {
        return -1;
    }
    double const step = DUPLICATE_OFFSET_PX / m_view.zoom();
    // World y points up while the screen's points down.
    int32_t const copy = m_world->duplicate_shape(m_selected, step, -step);
    setSelectedShape(copy);
    update();
    return copy;
}

void R2DWidget::resizeEvent(QResizeEvent * event)
{
    QWidget::resizeEvent(event);
    // Auto-center the origin until the view is set explicitly.
    if (!m_view_modified && width() > 0 && height() > 0)
    {
        centerViewOnOrigin();
        update();
    }
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
