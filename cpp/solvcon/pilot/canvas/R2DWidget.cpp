/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/canvas/R2DWidget.hpp> // Must be the first include.

#include <algorithm>
#include <array>
#include <cmath>

#include <solvcon/pilot/common/cursor.hpp>
#include <solvcon/pilot/theme/RThemeManager.hpp>
#include <solvcon/pilot/theme/theme_qt.hpp>

#include <QColor>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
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
    clearDrawPoints();
    m_selected = -1;
    m_editing = -1;
    clearNodeSelection();
    m_drag = EditDrag::None;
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
    // An undo can delete the path while m_editing still holds its id,
    // so check it is still a live path.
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
    return shape_id >= 0 && m_world && m_world->shape_is_live(shape_id) && m_world->shape_type_of(shape_id) == ShapeType::PATH;
}

void R2DWidget::updateWorld(std::shared_ptr<WorldFp64> const & world)
{
    // Close any edit gesture on the outgoing world before swapping it out.
    finishEdit();
    clearDrawPoints();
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
    // A gesture keeps at least the first point and the cursor point.
    size_t const npoint = m_draw_points->size();
    if (npoint < 2)
    {
        return;
    }
    QColor const color = qcolor(m_palette.draw_preview);
    // Nothing to outline before the cursor point leaves the first point.
    if (npoint > 2 || m_draw_points->get(0) != m_draw_points->get(1))
    {
        m_tool->paint_preview(painter, m_view, color, *m_draw_points);
    }
    if (m_tool->collects_points())
    {
        // A fixed-size square marks each placed point; the cursor point gets
        // none.
        painter.setPen(Qt::NoPen);
        painter.setBrush(color);
        for (size_t i = 0; i + 1 < npoint; ++i)
        {
            QPointF const c = m_view.screen_from_world(m_draw_points->get(i)).asQPointF();
            painter.drawRect(QRectF(c.x() - 3.0, c.y() - 3.0, 6.0, 6.0));
        }
    }
}

void R2DWidget::setFirstDrawPoint(QPointF const & pos)
{
    Point3dFp64 const point = m_view.world_from_screen(pos);
    m_draw_points = PointPadFp64::construct(/*ndim*/ 2);
    m_draw_points->append(point);
    m_draw_points->append(point);
}

void R2DWidget::setDrawCursorPoint(QPointF const & pos)
{
    m_draw_points->set_at(m_draw_points->size() - 1, m_view.world_from_screen(pos));
}

void R2DWidget::addDrawPoint(QPointF const & pos)
{
    size_t const npoint = m_draw_points->size();
    if (npoint == 0)
    {
        setFirstDrawPoint(pos);
        // Follow the pointer between clicks so the preview reaches it.
        setMouseTracking(true);
        update();
        return;
    }
    Point3dFp64 const point = m_view.world_from_screen(pos);
    // A click on the last placed point, such as the second click of a
    // double-click, would add a zero-length curve.
    if (m_view.zoom() * (point - m_draw_points->get(npoint - 2)).calc_length() < MIN_DRAW_DRAG_PX)
    {
        return;
    }
    // Keep the cursor point at the click, and append a new cursor point.
    m_draw_points->set_at(npoint - 1, point);
    m_draw_points->append(point);
    update();
}

void R2DWidget::commitDrawPoints()
{
    // Drop the cursor point and commit the rest; fewer than two placed
    // points keep waiting.
    if (m_draw_points->size() < 3)
    {
        return;
    }
    m_draw_points->pop_back();
    if (m_world)
    {
        m_tool->commit(*m_world, *m_draw_points);
    }
    clearDrawPoints();
}

void R2DWidget::clearDrawPoints()
{
    m_draw_points = PointPadFp64::construct(/*ndim*/ 2);
    setMouseTracking(false);
    update();
}

void R2DWidget::paintSelection(QPainter & painter) const
{
    if (m_tool->can_draw_shape() || m_selected < 0 || !m_world || !m_world->shape_is_live(m_selected) || editingShape() >= 0)
    {
        return;
    }
    // The oriented bounding box wraps the shape at any orientation, so the
    // box and its top-left handle rotate together and never separate.
    OrientedBoundBox3dFp64 const obb = m_world->shape_obb(m_selected);
    QPolygonF box;
    for (size_t i = 0; i < OrientedBoundBox3dFp64::NCORNER; ++i)
    {
        box << m_view.screen_from_world(obb.corner(i)).asQPointF();
    }

    // Draw the box and the rotate handle knob.
    QColor const selection = qcolor(m_palette.selection);
    QPen pen(selection);
    pen.setCosmetic(true);
    pen.setWidthF(1.5);
    pen.setStyle(Qt::DashLine);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    painter.drawPolygon(box);

    // Short stem from the box's top-left corner out to the rotate knob.
    QPointF const handle = rotateHandlePos();
    pen.setStyle(Qt::SolidLine);
    painter.setPen(pen);
    painter.drawLine(box.front(), handle);
    painter.setBrush(selection);
    painter.drawEllipse(handle, ROTATE_HANDLE_RADIUS_PX, ROTATE_HANDLE_RADIUS_PX);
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

bool R2DWidget::isOnRotateHandle(QPointF const & screen_pos) const
{
    // Node-edit mode hides the rotate knob, so nothing answers for it.
    if (m_selected < 0 || !m_world || !m_world->shape_is_live(m_selected) || editingShape() >= 0)
    {
        return false;
    }
    QPointF const d = screen_pos - rotateHandlePos();
    return std::hypot(d.x(), d.y()) <= ROTATE_HANDLE_HIT_PX;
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
        if (m_tool->collects_points())
        {
            addDrawPoint(pos);
            event->accept();
            return;
        }
        if (m_tool->can_draw_shape())
        {
            // Anchor the drag in world space so it is robust to any pan or
            // zoom that happens mid-stroke.
            setFirstDrawPoint(pos);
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
        // Select tool: rotate the selection, move a picked shape, or fall
        // back to panning the view on empty space.
        if (isOnRotateHandle(pos))
        {
            m_rotate_center = selectionCenterWorld();
            Point3dFp64 const arm = m_view.world_from_screen(pos) - m_rotate_center;
            m_rotate_last_angle = std::atan2(arm.y(), arm.x());
            // Bracket the rotate gesture so its incremental steps undo as one.
            m_world->begin_operation();
            m_drag = EditDrag::Rotate;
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
    if (m_drawing || m_draw_points->size() > 0)
    {
        setDrawCursorPoint(pos);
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
    if (m_drag == EditDrag::Rotate)
    {
        Point3dFp64 const arm = m_view.world_from_screen(pos) - m_rotate_center;
        double const angle = std::atan2(arm.y(), arm.x());
        if (m_world && m_world->shape_is_live(m_selected))
        {
            m_world->rotate_shape(m_selected, angle - m_rotate_last_angle, m_rotate_center.x(), m_rotate_center.y());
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
    QWidget::mouseMoveEvent(event);
}

void R2DWidget::mouseReleaseEvent(QMouseEvent * event)
{
    if (event->button() == Qt::LeftButton && m_drawing)
    {
        m_drawing = false;

        // The pad holds the press point and the release point.
        double const drag_px = m_view.zoom() * (m_draw_points->get(1) - m_draw_points->get(0)).calc_length();

        if (m_world && drag_px >= MIN_DRAW_DRAG_PX)
        {
            m_tool->commit(*m_world, *m_draw_points);
        }

        clearDrawPoints();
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
    // The first click of the double-click already placed the last point.
    if (event->button() == Qt::LeftButton && m_tool->collects_points())
    {
        commitDrawPoints();
        event->accept();
        return;
    }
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
    bool const collecting = m_tool->collects_points() && m_draw_points->size() > 0;
    if ((key == Qt::Key_Return || key == Qt::Key_Enter) && collecting)
    {
        commitDrawPoints();
        event->accept();
        return;
    }
    if (key == Qt::Key_Escape && collecting)
    {
        clearDrawPoints();
        event->accept();
        return;
    }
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
    QWidget::keyPressEvent(event);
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
