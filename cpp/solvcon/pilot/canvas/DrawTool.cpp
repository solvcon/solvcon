/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/canvas/DrawTool.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <QColor>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointF>
#include <QPolygonF>
#include <QRectF>

namespace solvcon
{

/**
 * Set the shared preview pen, then defer to `paint_outline`.
 *
 * The points are in world coordinates. The last one is the cursor point,
 * which follows the cursor position, so a drag tool gets its press point and
 * the cursor point, and a point-collecting tool gets its placed points and
 * the cursor point.
 */
void DrawToolBase::paint_preview(
    QPainter & painter,
    ViewTransform2dFp64 const & view,
    QColor const & color,
    PointPadFp64 const & points) const
{
    QPen pen(color);
    pen.setCosmetic(true);
    pen.setWidthF(1.5);
    pen.setStyle(Qt::DashLine);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    paint_outline(painter, view, points);
}

namespace
{

/// The default tool: a drag selects and edits a shape, or pans and zooms the view on empty space.
class SelectTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "select";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return false; }

    void commit(WorldFp64 &, PointPadFp64 const &) const override {}

protected:

    void paint_outline(QPainter &, ViewTransform2dFp64 const &, PointPadFp64 const &) const override {}

}; /* end class SelectTool */

/// Circle defined by two gesture points: the center and a point on the rim.
class CircleTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "circle";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CircleTool::commit: need at least two points");
        }
        Point3dFp64 const center = points.get(0);
        Point3dFp64 const rim = points.get(points.size() - 1);
        world.add_circle(center.x(), center.y(), (rim - center).calc_length());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CircleTool::paint_outline: need at least two points");
        }
        Point3dFp64 const center = points.get(0);
        Point3dFp64 const rim = points.get(points.size() - 1);
        double const radius = (rim - center).calc_length();
        if (radius <= 0.0)
        {
            throw std::invalid_argument("CircleTool::paint_outline: radius must be positive");
        }
        double const radius_px = view.zoom() * radius;
        painter.drawEllipse(view.screen_from_world(center).asQPointF(), radius_px, radius_px);
    }

}; /* end class CircleTool */

/// Straight line segment from the first gesture point to the second.
class LineTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "line";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("LineTool::commit: need at least two points");
        }

        Point3dFp64 const p0 = points.get(0);
        Point3dFp64 const p1 = points.get(points.size() - 1);
        world.add_line(p0.x(), p0.y(), p1.x(), p1.y());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("LineTool::paint_outline: need at least two points");
        }

        painter.drawLine(view.screen_from_world(points.get(0)).asQPointF(), view.screen_from_world(points.get(points.size() - 1)).asQPointF());
    }

}; /* end class LineTool */

/// Isosceles triangle inscribed in the rectangle closed by the first gesture
/// point and the cursor (opposite corners).
/// The base is the horizontal segment between the two corners, and the apex is
/// the midpoint of the base shifted vertically to the cursor's y coordinate.
class TriangleTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "triangle";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("TriangleTool::commit: need at least two points");
        }

        Point3dFp64 const anchor = points.get(0);
        Point3dFp64 const corner = points.get(points.size() - 1);
        double const apex_x = (anchor.x() + corner.x()) * 0.5;
        world.add_triangle(anchor.x(), anchor.y(), corner.x(), anchor.y(), apex_x, corner.y());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("TriangleTool::paint_outline: need at least two points");
        }

        Point3dFp64 const anchor = points.get(0);
        Point3dFp64 const corner = points.get(points.size() - 1);
        double const apex_x = (anchor.x() + corner.x()) * 0.5;
        QPolygonF const corners{view.screen_from_world(anchor).asQPointF(),
                                view.screen_from_world(Point3dFp64(corner.x(), anchor.y())).asQPointF(),
                                view.screen_from_world(Point3dFp64(apex_x, corner.y())).asQPointF()};
        painter.drawPolygon(corners);
    }

}; /* end class TriangleTool */

/// Axis-aligned rectangle spanning the two gesture points as opposite corners.
class RectangleTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "rectangle";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("RectangleTool::commit: need at least two points");
        }

        Point3dFp64 const corner0 = points.get(0);
        Point3dFp64 const corner1 = points.get(points.size() - 1);
        double const min_x = std::min(corner0.x(), corner1.x());
        double const max_x = std::max(corner0.x(), corner1.x());
        double const min_y = std::min(corner0.y(), corner1.y());
        double const max_y = std::max(corner0.y(), corner1.y());
        world.add_rectangle(min_x, min_y, max_x, max_y);
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("RectangleTool::paint_outline: need at least two points");
        }

        painter.drawRect(QRectF(view.screen_from_world(points.get(0)).asQPointF(), view.screen_from_world(points.get(points.size() - 1)).asQPointF()).normalized());
    }

}; /* end class RectangleTool */

/// Axis-aligned ellipse anchored like the circle tool: the first gesture point
/// is the center, the second fixes a bounding-box corner, so the two
/// half-axes are the absolute x and y offsets between them.
class EllipseTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "ellipse";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("EllipseTool::commit: need at least two points");
        }

        Point3dFp64 const center = points.get(0);
        Point3dFp64 const corner = points.get(points.size() - 1);
        world.add_ellipse(center.x(), center.y(), std::fabs(corner.x() - center.x()), std::fabs(corner.y() - center.y()));
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("EllipseTool::paint_outline: need at least two points");
        }

        Point3dFp64 const center = points.get(0);
        Point3dFp64 const corner = points.get(points.size() - 1);
        double const rx_px = view.zoom() * std::fabs(corner.x() - center.x());
        double const ry_px = view.zoom() * std::fabs(corner.y() - center.y());
        painter.drawEllipse(view.screen_from_world(center).asQPointF(), rx_px, ry_px);
    }

}; /* end class EllipseTool */

/**
 * A smooth curve through points placed one click at a time and finished with
 * a double-click or Enter. Each pair of neighboring points is joined by one
 * cubic Bezier, and the whole chain is committed as a single PATH shape.
 */
class CurveTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "curve";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    bool collects_points() const override { return true; }

    void commit(WorldFp64 & world, PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CurveTool::commit: need at least two points");
        }
        world.add_path(*SegmentPadFp64::construct(/*ndim*/ 2), *make_curves(points));
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       PointPadFp64 const & points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CurveTool::paint_outline: need at least two points");
        }
        std::shared_ptr<CurvePadFp64> const curves = make_curves(points);
        QPainterPath path(view.screen_from_world(curves->p0(0)).asQPointF());
        for (size_t i = 0; i < curves->size(); ++i)
        {
            path.cubicTo(view.screen_from_world(curves->p1(i)).asQPointF(),
                         view.screen_from_world(curves->p2(i)).asQPointF(),
                         view.screen_from_world(curves->p3(i)).asQPointF());
        }
        painter.drawPath(path);
    }

private:

    /**
     * Store the uniform Catmull-Rom spline through `points` as one chain of
     * cubic Beziers, one per pair of neighboring points. The tangent at Pi is
     * Ti = (Pi+1 - Pi-1) / 2, so the Bezier from Pi to Pi+1 has the inner
     * control points Pi + Ti / 3 and Pi+1 - Ti+1 / 3. Neighboring Beziers
     * share the tangent and join without a corner. An end point stands in for
     * its missing neighbor, so two points give a straight curve.
     */
    static std::shared_ptr<CurvePadFp64> make_curves(PointPadFp64 const & points)
    {
        std::shared_ptr<CurvePadFp64> curves = CurvePadFp64::construct(/*ndim*/ 2);
        size_t const last = points.size() - 1;
        for (size_t istart = 0; istart < last; ++istart)
        {
            size_t const ibefore_start = istart == 0 ? 0 : istart - 1;
            size_t const iend = istart + 1;
            size_t const iafterend = iend == last ? last : iend + 1;
            Point3dFp64 const p0 = points.get(istart);
            Point3dFp64 const p3 = points.get(iend);
            Point3dFp64 const p1(p0.x() + (p3.x() - points.x(ibefore_start)) / 6.0, p0.y() + (p3.y() - points.y(ibefore_start)) / 6.0);
            Point3dFp64 const p2(p3.x() - (points.x(iafterend) - p0.x()) / 6.0, p3.y() - (points.y(iafterend) - p0.y()) / 6.0);
            curves->append(p0, p1, p2, p3);
        }
        return curves;
    }

}; /* end class CurveTool */

/// The tool registry. The first entry is the default tool a fresh canvas
/// starts with. Add a new shape by writing a `DrawToolBase` subclass above
/// and appending one entry here.
struct ToolEntry
{
    char const * name;
    std::unique_ptr<DrawToolBase> (*make)();
}; /* end struct ToolEntry */

ToolEntry const TOOL_TABLE[] = {
    {SelectTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<SelectTool>(); }},
    {LineTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<LineTool>(); }},
    {TriangleTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<TriangleTool>(); }},
    {RectangleTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<RectangleTool>(); }},
    {EllipseTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<EllipseTool>(); }},
    {CircleTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<CircleTool>(); }},
    {CurveTool::NAME, []() -> std::unique_ptr<DrawToolBase>
     { return std::make_unique<CurveTool>(); }},
};

} /* end namespace */

std::vector<std::string> const & draw_tool_names()
{
    static std::vector<std::string> const names = []
    {
        std::vector<std::string> out;
        for (ToolEntry const & entry : TOOL_TABLE)
        {
            out.emplace_back(entry.name);
        }
        return out;
    }();
    return names;
}

std::string const & default_draw_tool_name()
{
    static_assert(std::size(TOOL_TABLE) > 0, "TOOL_TABLE must have at least one entry");
    return draw_tool_names().front();
}

std::unique_ptr<DrawToolBase> make_draw_tool(std::string const & name)
{
    for (ToolEntry const & entry : TOOL_TABLE)
    {
        if (name == entry.name)
        {
            return entry.make();
        }
    }
    throw std::invalid_argument("make_draw_tool: unknown draw tool '" + name + "'");
}

bool is_draw_tool(std::string const & name)
{
    for (ToolEntry const & entry : TOOL_TABLE)
    {
        if (name == entry.name)
        {
            return true;
        }
    }
    return false;
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
