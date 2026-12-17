#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Strictly-2D drawing widget that paints world geometry with QPainter.
 *
 * @ingroup group_domain
 */

#include <solvcon/pilot/common/common_detail.hpp> // Must be the first include.

#include <solvcon/buffer/small_vector.hpp>
#include <solvcon/pilot/canvas/DrawTool.hpp>
#include <solvcon/pilot/canvas/RWorldRenderer2d.hpp>
#include <solvcon/pilot/theme/theme.hpp>
#include <solvcon/universe/ViewTransform2d.hpp>
#include <solvcon/universe/World.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <QPointF>
#include <QWidget>

class QImage;
class QMouseEvent;
class QPainter;
class QPaintEvent;
class QResizeEvent;
class QWheelEvent;

namespace solvcon
{

class RThemeManager;

/**
 * Strictly-2D drawing widget for the pilot. Paints the geometry of a
 * `World<double>` by mapping it to screen space through a 2D view
 * transform, drawn with QPainter.
 *
 * @ingroup group_domain
 */
class R2DWidget
    : public QWidget
{
    Q_OBJECT

public:

    explicit R2DWidget(QWidget * parent = nullptr, Qt::WindowFlags f = Qt::WindowFlags());

    /// Read-only access to the current view state.
    ViewTransform2dFp64 const & viewTransform() const { return m_view; }

    /// Get the name of the active draw tool.
    std::string drawTool() const { return m_tool->name(); }

    /// Select the active pointer tool by name.
    void setDrawTool(std::string const & name);

    /**
     * Id of the shape selected with the select tool, or -1 when none is selected.
     * Selection is cleared by switching tools or worlds.
     */
    int32_t selectedShape() const { return m_selected; }

    /// Select a shape from outside the canvas, such as a list that names it, or a negative id to drop the selection.
    void setSelectedShape(int32_t shape_id);

    /**
     * Copy the selected shape a short step down and to the right on screen
     * and select the copy, returning its id. Returns -1 and does nothing
     * without a selection or while a drag is under way.
     */
    int32_t duplicateSelection();

    /**
     * Id of the shape shown in node-edit mode with its nodes and handles, or
     * -1 when the mode is off. Double-click or Enter on a shape enters it; Esc
     * or a click outside the shape leaves it.
     */
    int32_t editingShape() const;

    /// Enter node-edit mode on a live shape, or leave it with a negative id. Other ids are ignored.
    void setEditingShape(int32_t shape_id);

    /**
     * World positions of the nodes selected in node-edit mode, as a 2D pad.
     * A click on a node selects it alone and Shift+click toggles it; dragging
     * any selected node moves them all, with their handles.
     */
    std::shared_ptr<PointPadFp64> selectedNodes() const;

    /// World position of the handle selected in node-edit mode, if any.
    std::optional<Point3dFp64> selectedHandle() const;

    /**
     * Screen position of the selection's rotate handle, or (-1, -1) when
     * nothing is selected. Exposed for tests and tooling.
     */
    QPointF rotateHandleScreen() const;

    /**
     * Replace the view state. Non-finite inputs are ignored and zoom is
     * clamped to the widget's internal bounds, so the widget's invariants
     * survive any caller. Setting a well-formed transform also disables the
     * deferred auto-centering that runs on the first positive-size resize.
     */
    void setViewTransform(ViewTransform2dFp64 const & v);

    /// Re-center the view so the world origin sits at the widget center.
    void resetView();

    /// Update the world being painted by this widget.
    void updateWorld(std::shared_ptr<WorldFp64> const & world);

    /// Get the world currently being painted.
    std::shared_ptr<WorldFp64> const & world() const { return m_world; }

    Canvas2dPalette const & canvasPalette() const { return m_palette; }

    /**
     * Repaint the canvas with a new set of colors. The widget fills every
     * pixel itself, so it cannot pick a theme switch up from the application
     * palette; whoever owns the theme hands the new table down here instead.
     */
    void setCanvasPalette(Canvas2dPalette const & palette)
    {
        m_palette = palette;
        update();
    }

    /**
     * Take the colors from the theme manager now and again on every switch.
     * The canvas fills its own pixels, so it cannot inherit a theme switch
     * from the application palette the way an ordinary widget does. The
     * canvas itself is the connection context, so the link dies with it.
     */
    void followTheme(RThemeManager * manager);

    Overlay2dOptions const & overlayOptions() const { return m_overlay; }

    void setOverlayOptions(Overlay2dOptions const & overlay)
    {
        m_overlay = overlay;
        update();
    }

    /**
     * Paint the world offscreen into an image at the widget's current size and
     * view, using the given overlay instead of the on-screen one. Draws only
     * the backdrop, chrome, and geometry overlay; the selection box and any
     * in-progress rubber band stay out of the exported frame.
     */
    QImage renderImage(Overlay2dOptions const & overlay) const;

    /**
     * Write the widget's current geometry, chrome, and given overlay to
     * filename as SVG, sized to the widget's current logical width and
     * height (no device-pixel scaling: SVG is resolution-independent).
     * Returns whether the file was opened for writing successfully. Like
     * renderImage, the selection box and any in-progress rubber band stay
     * out of the exported frame.
     */
    bool saveSvg(std::string const & filename, Overlay2dOptions const & overlay) const;

    /// Hook for subsequent stages; current implementation triggers a repaint.
    void requestRepaint() { update(); }

signals:

    /// Emitted when the canvas switches its own tool, as it does to select after a shape is drawn.
    void drawToolChanged(QString const & name);

protected:

    void paintEvent(QPaintEvent * event) override;
    void wheelEvent(QWheelEvent * event) override;
    void mousePressEvent(QMouseEvent * event) override;
    void mouseMoveEvent(QMouseEvent * event) override;
    void mouseReleaseEvent(QMouseEvent * event) override;
    void mouseDoubleClickEvent(QMouseEvent * event) override;
    void leaveEvent(QEvent * event) override;
    void keyPressEvent(QKeyEvent * event) override;
    void resizeEvent(QResizeEvent * event) override;

private:

    void centerViewOnOrigin();

    /**
     * Paint the active tool's rubber-band preview while a drag is in progress;
     * a no-op for the select tool or when no drag is underway.
     */
    void paintDrawPreview(QPainter & painter) const;

    /**
     * Paint the selection box and rotate handle for the active selection; a
     * no-op unless the select tool has a live shape selected.
     */
    void paintSelection(QPainter & painter) const;

    /// Move the selection one arrow-key step along `key`, or ten with `far`, as one undo step.
    void nudgeSelection(int key, bool far);

    /**
     * Paint the node-edit path's handle lines, handle knobs, and node markers;
     * a no-op unless node-edit mode is on.
     */
    void paintNodeEdit(QPainter & painter) const;

    /**
     * True when `shape_id` is a live shape with segments or curves, which
     * node-edit mode can show. Moving a node of a rectangle or an ellipse
     * turns it into a polygon or a path (see World::move_shape_points).
     */
    bool isEditable(int32_t shape_id) const;

    /// A distinct node of the node-edit path and one control point at it.
    struct EditNode
    {
        Point3dFp64 p;
        ShapePointRef ref;
    }; /* end struct EditNode */

    /**
     * Distinct nodes of the node-edit path: its piece endpoints, with the
     * ends that pieces share listed once. Empty unless node-edit mode is on.
     */
    small_vector<EditNode> editNodes() const;

    /// World position of one control point of the node-edit path.
    Point3dFp64 worldPointFromRef(ShapePointRef const & ref) const;

    /// The node within hit distance of `screen_pos` nearest to it, if any.
    std::optional<ShapePointRef> hitEditNode(QPointF const & screen_pos) const;

    /// The curve handle within hit distance of `screen_pos` nearest to it, if any.
    std::optional<ShapePointRef> hitEditHandle(QPointF const & screen_pos) const;

    /// True when a selected node sits at world point `w`.
    bool isNodeSelected(Point3dFp64 const & w) const;

    /**
     * Every control point a node drag moves: each piece endpoint at a selected
     * node, and the curve handle attached to that endpoint.
     */
    ShapePointRefPad expandSelectedNodes() const;

    /**
     * Select the node or handle under `screen_pos` and start dragging it.
     * Returns false, changing nothing, when no node or handle is there.
     */
    bool pressNodeEdit(QPointF const & screen_pos, Qt::KeyboardModifiers modifiers);

    /// Drop the node and handle selection of node-edit mode.
    void clearNodeSelection();

    /**
     * Pick the shape under a screen point, or -1. Uses a pixel-sized world
     * tolerance so thin shapes (lines) stay selectable at any zoom.
     */
    int32_t pickShapeAt(QPointF const & screen_pos) const;

    /**
     * Screen position of the rotate handle for the current selection; only
     * meaningful while a live shape is selected.
     */
    QPointF rotateHandlePos() const;

    /**
     * World center of the selection's oriented bounding box, the pivot a
     * rotate drag turns about. Only meaningful while a shape is selected.
     */
    Point3dFp64 selectionCenterWorld() const;

    /**
     * True when a press at `screen_pos` rotates the selection: on its rotate
     * handle, or just outside a corner of its box.
     */
    bool isOnRotateHandle(QPointF const & screen_pos) const;

    /// True while the select tool shows the box handles of a live selection.
    bool hasHandles() const;

    /// The corners of the selection's oriented bounding box, on screen.
    QPolygonF selectionBoxScreen() const;

    /// The corner of the selection box whose scale handle `screen_pos` lands on, or -1.
    int scaleCornerAt(QPointF const & screen_pos) const;

    /// Screen direction, in radians (y down), from the selection's center to `screen_pos`.
    double angleFromSelectionCenter(QPointF const & screen_pos) const;

    /// What a handle cursor tells a drag will do.
    enum class HandleCursor
    {
        None, ///< No handle cursor; the tool's own shows.
        Rotate, ///< A curved double arrow.
        Scale, ///< A straight double arrow.
    };

    /// Show the `kind` handle cursor, turned to face `angle` (screen radians).
    void showHandleCursor(HandleCursor kind, double angle);

    /// Put back the tool's own cursor if a handle cursor shows.
    void dropHandleCursor();

    /// Show the handle cursor for where a press at `screen_pos` would go, or drop it.
    void updateHoverCursor(QPointF const & screen_pos);

    /**
     * Scale the selection about the scale pivot so the dragged corner lands
     * at world point (wx, wy), or as near as the box's sides allow. With
     * `keep_ratio` both sides scale by the larger factor.
     */
    void scaleSelectionTo(double wx, double wy, bool keep_ratio);

    /**
     * Close the world's compound operation that brackets a move, rotate,
     * node, or handle drag, so the whole gesture is a single undo step. Safe
     * to call when no such drag is active; a no-op then.
     */
    void finishEdit();

    /**
     * End an active edit drag the way a mouse release ends it:
     * commit the undo bracket, clear the gesture, and restore the cursor.
     */
    void endEditDrag();

    /// Which gesture the current select-tool left-drag performs.
    enum class EditDrag
    {
        None, ///< No left-drag in progress.
        View, ///< Panning the view.
        Move, ///< Translating the selected shape.
        Rotate, ///< Rotating the selected shape about a fixed pivot.
        Scale, ///< Scaling the selected shape from one corner of its box.
        Node, ///< Moving the selected nodes of the node-edit path.
        Handle, ///< Moving the selected handle of the node-edit path.
    };

    ViewTransform2dFp64 m_view;
    std::shared_ptr<WorldFp64> m_world;

    /**
     * The colors every paint reads from. Seeded dark so a canvas built
     * without a theme owner still draws; RManager replaces it as the widget
     * is created and again on each theme change.
     */
    Canvas2dPalette m_palette = darkCanvas2dPalette();

    Overlay2dOptions m_overlay;
    bool m_view_modified = false;
    QPointF m_last_mouse_pos;

    std::unique_ptr<DrawToolBase> m_tool; ///< Active tool, shared by every 2D canvas.
    bool m_drawing = false; ///< Whether a shape drag is in progress.
    Point3dFp64 m_draw_start{0.0, 0.0}; ///< Press anchor, world coordinates.
    Point3dFp64 m_draw_current{0.0, 0.0}; ///< Live pointer, world coordinates.

    int32_t m_selected = -1; ///< Select-tool selected shape id, or -1.
    int32_t m_editing = -1; ///< Shape shown in node-edit mode, or -1.
    small_vector<ShapePointRef> m_edit_nodes; ///< One control point at each selected node.
    std::optional<ShapePointRef> m_edit_handle; ///< Selected curve handle, if any.
    ShapePointRefPad m_edit_dragging_points; ///< Control points the Node or Handle drag moves.
    EditDrag m_drag = EditDrag::None; ///< Active select-tool left-drag gesture.
    Point3dFp64 m_move_last{0.0, 0.0}; ///< Previous pointer, world coordinates (Move, Node, Handle).
    Point3dFp64 m_rotate_center{0.0, 0.0}; ///< Rotation pivot, world coordinates (Rotate).
    double m_rotate_last_angle = 0.0; ///< Previous pointer angle about pivot.
    int m_scale_corner = 0; ///< Box corner a Scale drag holds.
    double m_scale_px = 0.0; ///< Scale pivot, the opposite corner, world coordinates (Scale).
    double m_scale_py = 0.0;
    HandleCursor m_handle_cursor = HandleCursor::None; ///< Handle cursor shown, if any.
    double m_handle_cursor_angle = 0.0; ///< Screen angle the shown handle cursor faces, radians.

}; /* end class R2DWidget */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
