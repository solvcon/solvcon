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

void DrawToolBase::paint_preview(
    QPainter & painter,
    ViewTransform2dFp64 const & view,
    QColor const & color,
    std::span<Point3dFp64 const> points) const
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

    int32_t commit(WorldFp64 &, std::span<Point3dFp64 const>) const override { return -1; }

protected:

    void paint_outline(QPainter &, ViewTransform2dFp64 const &, std::span<Point3dFp64 const>) const override {}

}; /* end class SelectTool */

/// Circle defined by two gesture points: the center and a point on the rim.
class CircleTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "circle";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CircleTool::commit: need at least two points");
        }
        Point3dFp64 const & center = points.front();
        Point3dFp64 const & rim = points.back();
        return world.add_circle(center.x(), center.y(), (rim - center).calc_length());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CircleTool::paint_outline: need at least two points");
        }
        Point3dFp64 const & center = points.front();
        Point3dFp64 const & rim = points.back();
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

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("LineTool::commit: need at least two points");
        }

        Point3dFp64 const & p0 = points.front();
        Point3dFp64 const & p1 = points.back();
        return world.add_line(p0.x(), p0.y(), p1.x(), p1.y());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("LineTool::paint_outline: need at least two points");
        }

        painter.drawLine(view.screen_from_world(points.front()).asQPointF(), view.screen_from_world(points.back()).asQPointF());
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

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("TriangleTool::commit: need at least two points");
        }

        Point3dFp64 const & anchor = points.front();
        Point3dFp64 const & corner = points.back();
        double const apex_x = (anchor.x() + corner.x()) * 0.5;
        return world.add_triangle(anchor.x(), anchor.y(), corner.x(), anchor.y(), apex_x, corner.y());
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("TriangleTool::paint_outline: need at least two points");
        }

        Point3dFp64 const & anchor = points.front();
        Point3dFp64 const & corner = points.back();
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

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("RectangleTool::commit: need at least two points");
        }

        Point3dFp64 const & corner0 = points.front();
        Point3dFp64 const & corner1 = points.back();
        double const min_x = std::min(corner0.x(), corner1.x());
        double const max_x = std::max(corner0.x(), corner1.x());
        double const min_y = std::min(corner0.y(), corner1.y());
        double const max_y = std::max(corner0.y(), corner1.y());
        return world.add_rectangle(min_x, min_y, max_x, max_y);
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("RectangleTool::paint_outline: need at least two points");
        }

        painter.drawRect(QRectF(view.screen_from_world(points.front()).asQPointF(), view.screen_from_world(points.back()).asQPointF()).normalized());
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

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("EllipseTool::commit: need at least two points");
        }

        Point3dFp64 const & center = points.front();
        Point3dFp64 const & corner = points.back();
        return world.add_ellipse(center.x(), center.y(), std::fabs(corner.x() - center.x()), std::fabs(corner.y() - center.y()));
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("EllipseTool::paint_outline: need at least two points");
        }

        Point3dFp64 const & center = points.front();
        Point3dFp64 const & corner = points.back();
        double const rx_px = view.zoom() * std::fabs(corner.x() - center.x());
        double const ry_px = view.zoom() * std::fabs(corner.y() - center.y());
        painter.drawEllipse(view.screen_from_world(center).asQPointF(), rx_px, ry_px);
    }

}; /* end class EllipseTool */

/**
 * A cubic Bezier bowed to the right of the drag, from the first gesture point
 * to the second: a drag to the right in the y-up world gives a curve sagging
 * down, like a smile. Node editing shapes it further.
 */
class CurveTool : public DrawToolBase
{

public:

    static constexpr char const * NAME = "curve";

    std::string name() const override { return NAME; }

    bool can_draw_shape() const override { return true; }

    int32_t commit(WorldFp64 & world, std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CurveTool::commit: need at least two points");
        }
        auto const c = control_points(points.front(), points.back());
        return world.add_bezier_shape(c[0], c[1], c[2], c[3]);
    }

protected:

    void paint_outline(QPainter & painter,
                       ViewTransform2dFp64 const & view,
                       std::span<Point3dFp64 const> points) const override
    {
        if (points.size() < 2)
        {
            throw std::invalid_argument("CurveTool::paint_outline: need at least two points");
        }
        auto const c = control_points(points.front(), points.back());
        QPainterPath path(view.screen_from_world(c[0]).asQPointF());
        path.cubicTo(view.screen_from_world(c[1]).asQPointF(), view.screen_from_world(c[2]).asQPointF(), view.screen_from_world(c[3]).asQPointF());
        painter.drawPath(path);
    }

private:

    /// Bow of the control points off the chord, as a fraction of its length.
    static constexpr double BOW = 0.4;

    static std::array<Point3dFp64, 4> control_points(Point3dFp64 const & p0, Point3dFp64 const & p3)
    {
        double const dx = p3.x() - p0.x();
        double const dy = p3.y() - p0.y();
        // (dy, -dx) is the chord turned a quarter clockwise, BOW of its length.
        double const nx = BOW * dy;
        double const ny = -BOW * dx;
        return {p0,
                Point3dFp64(p0.x() + dx / 3.0 + nx, p0.y() + dy / 3.0 + ny),
                Point3dFp64(p0.x() + 2.0 * dx / 3.0 + nx, p0.y() + 2.0 * dy / 3.0 + ny),
                p3};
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
