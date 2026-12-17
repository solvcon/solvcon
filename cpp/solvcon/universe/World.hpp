#pragma once

/*
 * Copyright (c) 2023, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Geometry world container for points, segments, cubic Bezier curves, and
 * shapes, with an R-tree spatial index.
 *
 * @ingroup group_geometry
 */

#include <solvcon/base.hpp>
#include <solvcon/buffer/SimpleCollector.hpp>
#include <solvcon/buffer/small_vector.hpp>
#include <solvcon/serialization/SerializableItem.hpp>
#include <solvcon/universe/WorldDiagnostics.hpp>
#include <solvcon/universe/bernstein.hpp>
#include <solvcon/universe/bezier.hpp>
#include <solvcon/universe/rtree.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace solvcon
{

/**
 * Kind of geometry shape, stored as a one-byte tag.
 *
 * DEAD marks a deleted or unused registry slot; the remaining values name
 * the 0D, 1D, and 2D shapes the world can hold.
 *
 * @ingroup group_geometry
 */
enum class ShapeType : uint8_t
{
    DEAD = 0, ///< Deleted or unused slot.
    POINT = 1,

    // Rectilinear family (straight edges only).
    LINE = 2,
    POLYLINE = 3, ///< Open chain of straight segments.
    POLYGON = 4, ///< Closed chain of straight segments.
    TRIANGLE = 5,
    RECTANGLE = 6,
    SQUARE = 7, ///< Specialization of RECTANGLE with equal side lengths.

    // Curvilinear family (one or more curved edges).
    BEZIER = 8, ///< Single cubic Bezier curve.
    ELLIPSE = 9,
    CIRCLE = 10, ///< Specialization of ELLIPSE with equal radii.
    PATH = 11, ///< Mixed segments and cubic Beziers (e.g. an SVG path).
}; /* end of enum class ShapeType */

inline std::string shape_type_name(ShapeType st)
{
    switch (st)
    {
    case ShapeType::DEAD: return "DEAD";
    case ShapeType::POINT: return "point";
    case ShapeType::LINE: return "line";
    case ShapeType::POLYLINE: return "polyline";
    case ShapeType::POLYGON: return "polygon";
    case ShapeType::TRIANGLE: return "triangle";
    case ShapeType::RECTANGLE: return "rectangle";
    case ShapeType::SQUARE: return "square";
    case ShapeType::BEZIER: return "bezier";
    case ShapeType::ELLIPSE: return "ellipse";
    case ShapeType::CIRCLE: return "circle";
    case ShapeType::PATH: return "path";
    default: return "unknown";
    }
}

/**
 * Level of detail for World::describe_state. C++ callers pass the enum; the
 * Python binding accepts the equivalent lower-case string.
 *
 * @ingroup group_geometry
 */
enum class DescribeLevel : uint8_t
{
    BASIC = 0, ///< Only what the 2D image draws.
    DIAGNOSTICS = 1, ///< BASIC plus derived facts: intersections, degeneracies.
}; /* end enum class DescribeLevel */

inline DescribeLevel describe_level_from_string(std::string const & level)
{
    if (level == "basic")
    {
        return DescribeLevel::BASIC;
    }
    if (level == "diagnostics")
    {
        return DescribeLevel::DIAGNOSTICS;
    }
    throw std::invalid_argument(
        std::format("World: describe_state level '{}' not supported", level));
}

// TODO: The shared JSON tool formats numbers with std::to_string, which keeps
// only 6 decimal places. Coordinates that differ past the 6th decimal then
// serialize identically and small magnitudes round to 0, which can confuse the
// numeric oracles downstream.
/**
 * JSON-serializable view of one shape's rendered 2D geometry: its id, type,
 * bounding box, segment endpoints, and curve control points. The z component
 * is not rendered, so coordinates are 2D.
 *
 * @ingroup group_geometry
 */
class WorldShapeState : public SerializableItem
{

public:

    using coords_type = std::vector<double>;
    using segment_list_type = std::vector<std::vector<double>>;
    using curve_list_type = std::vector<std::vector<std::vector<double>>>;

    WorldShapeState() = default;
    WorldShapeState(WorldShapeState const &) = default;
    WorldShapeState(WorldShapeState &&) = default;
    WorldShapeState & operator=(WorldShapeState const &) = default;
    WorldShapeState & operator=(WorldShapeState &&) = default;
    ~WorldShapeState() override = default;

    int32_t id() const { return m_id; }
    int32_t & id() { return m_id; }

    ShapeType type() const { return m_type; }
    ShapeType & type() { return m_type; }

    coords_type const & bbox() const { return m_bbox; }
    coords_type & bbox() { return m_bbox; }

    segment_list_type const & segments() const { return m_segments; }
    segment_list_type & segments() { return m_segments; }

    curve_list_type const & curves() const { return m_curves; }
    curve_list_type & curves() { return m_curves; }

    // The shape type serializes to its lower-case name (e.g. "triangle") so
    // the rendered JSON stays human-readable; this is an output-only view.
    SC_DECL_SERIALIZABLE(
        register_member("id", m_id);
        register_member("type", shape_type_name(m_type));
        register_member("bbox", m_bbox);
        register_member("segments", m_segments);
        register_member("curves", m_curves);)

private:

    int32_t m_id = 0;
    ShapeType m_type = ShapeType::DEAD;
    coords_type m_bbox; ///< Bounding box as [min_x, min_y, max_x, max_y].
    segment_list_type m_segments; ///< Each segment as [x0, y0, x1, y1].
    curve_list_type m_curves; ///< Each curve as four [x, y] points.

}; /* end class WorldShapeState */

/**
 * JSON view of the whole world: shapes plus the bare segments, bare curves,
 * and free points that also render but belong to no shape.
 *
 * @ingroup group_geometry
 */
class WorldState : public SerializableItem
{

public:

    using shape_list_type = std::vector<WorldShapeState>;
    using segment_list_type = std::vector<std::vector<double>>;
    using curve_list_type = std::vector<std::vector<std::vector<double>>>;
    using point_list_type = std::vector<std::vector<double>>;

    WorldState() = default;
    WorldState(WorldState const &) = default;
    WorldState(WorldState &&) = default;
    WorldState & operator=(WorldState const &) = default;
    WorldState & operator=(WorldState &&) = default;
    ~WorldState() override = default;

    shape_list_type const & shapes() const { return m_shapes; }
    shape_list_type & shapes() { return m_shapes; }

    segment_list_type const & segments() const { return m_segments; }
    segment_list_type & segments() { return m_segments; }

    curve_list_type const & curves() const { return m_curves; }
    curve_list_type & curves() { return m_curves; }

    point_list_type const & points() const { return m_points; }
    point_list_type & points() { return m_points; }

    std::optional<WorldDiagnostics> const & diagnostics() const { return m_diagnostics; }
    std::optional<WorldDiagnostics> & diagnostics() { return m_diagnostics; }

    SC_DECL_SERIALIZABLE(
        register_member("shapes", m_shapes);
        register_member("segments", m_segments);
        register_member("curves", m_curves);
        register_member("points", m_points);
        register_member("diagnostics", m_diagnostics);)

private:

    shape_list_type m_shapes;
    segment_list_type m_segments; ///< Bare segments.
    curve_list_type m_curves; ///< Bare curves.
    point_list_type m_points; ///< Free points, each [x, y].
    std::optional<WorldDiagnostics> m_diagnostics; ///< "diagnostics"-level facts; empty (omitted) at the basic level.

}; /* end class WorldState */

/**
 * Whether a polygon ring is the outer boundary or a hole. Recorded by
 * position (the first ring of a shape is OUTER, the rest are HOLE);
 * winding direction carries no meaning.
 *
 * @ingroup group_geometry
 */
enum class RingRole : uint8_t
{
    OUTER,
    HOLE,
}; /* end enum class RingRole */

/**
 * One ring (outer boundary or hole) of a polygon shape, as a range into
 * the shape's own segment run.
 *
 * @ingroup group_geometry
 */
struct RingEntry
{
    size_t segment_offset; ///< Absolute first index of this ring's run in SegmentPad.
    size_t segment_count; ///< Number of segments (== number of vertices) in this ring.
    RingRole role;
}; /* end struct RingEntry */

/**
 * Line pattern of a shape's stroke.
 *
 * @ingroup group_geometry
 */
enum class StrokeStyle : uint8_t
{
    SOLID = 0,
    DASH = 1,
    DOT = 2,
}; /* end enum class StrokeStyle */

/**
 * How a shape is drawn: its stroke and its fill. Colors are packed RGBA,
 * 0xRRGGBBAA. A stroke color of 0 means the canvas theme color, a stroke
 * width of 0 means the canvas default width, and a fill with zero alpha
 * means no fill.
 *
 * @ingroup group_geometry
 */
class ShapeStyle
{

public:

    ShapeStyle() = default;
    ShapeStyle(uint32_t stroke_color, float stroke_width, uint32_t fill_color, StrokeStyle stroke_style)
        : m_stroke_color(stroke_color)
        , m_fill_color(fill_color)
        , m_stroke_style(stroke_style)
    {
        set_stroke_width(stroke_width);
    }

    uint32_t stroke_color() const { return m_stroke_color; }
    void set_stroke_color(uint32_t value) { m_stroke_color = value; }

    float stroke_width() const { return m_stroke_width; }
    void set_stroke_width(float value);

    uint32_t fill_color() const { return m_fill_color; }
    void set_fill_color(uint32_t value) { m_fill_color = value; }

    StrokeStyle stroke_style() const { return m_stroke_style; }
    void set_stroke_style(StrokeStyle value) { m_stroke_style = value; }

    bool has_fill() const { return (m_fill_color & 0xFFU) != 0; }
    bool operator==(ShapeStyle const & other) const = default;

private:

    uint32_t m_stroke_color = 0;
    float m_stroke_width = 0.0F; ///< In screen pixels.
    uint32_t m_fill_color = 0;
    StrokeStyle m_stroke_style = StrokeStyle::SOLID;
}; /* end class ShapeStyle */

inline void ShapeStyle::set_stroke_width(float value)
{
    if (!std::isfinite(value) || value < 0.0F)
    {
        throw std::invalid_argument(std::format("ShapeStyle: stroke_width must be finite and not negative, got {}", value));
    }
    m_stroke_width = value;
}

/**
 * Lightweight record mapping a shape ID to the segment and curve ranges
 * it owns in the world's pads. A shape may own segments only
 * (triangle, line, rectangle), curves only (ellipse, circle), or both.
 *
 * @ingroup group_geometry
 */
struct ShapeRecord
{
    ShapeType type;
    size_t segment_offset; ///< First index in SegmentPad.
    size_t segment_count; ///< Number of segments this shape occupies.
    size_t curve_offset; ///< First index in CurvePad.
    size_t curve_count; ///< Number of cubic Beziers this shape occupies.
    size_t ring_offset; ///< First index in the ring registry. Only POLYGON shapes use this.
    size_t ring_count; ///< Number of rings this shape owns. Zero for non-polygon shapes.
    uint8_t ring_ndim; ///< Dimensionality (2 or 3) of this shape's rings. Zero for non-polygon shapes.

    /// Oriented bounding box, kept in double whatever the world's value type.
    OrientedBoundBox3d<double> obb;

    ShapeStyle style; ///< Stroke and fill the canvas draws the shape with.
}; /* end struct ShapeRecord */

/**
 * Which control point of a shape piece a ShapePointRef names: endpoint p0 or
 * p1 of a segment, or control point p0 to p3 of a cubic Bezier curve.
 *
 * @ingroup group_geometry
 */
enum class PointType : uint8_t
{
    SEGMENT_P0,
    SEGMENT_P1,
    B3CURVE_P0,
    B3CURVE_P1,
    B3CURVE_P2,
    B3CURVE_P3,
}; /* end enum class PointType */

/**
 * One control point of a shape: the point `type` of the shape's segment or
 * curve `index`. The index counts within the shape, as in
 * World::shape_segment() and World::shape_curve(); `type` tells which of the
 * two it counts.
 *
 * @ingroup group_geometry
 */
struct ShapePointRef
{
    uint32_t index = 0;
    PointType type = PointType::SEGMENT_P0;

    bool is_curve() const { return type >= PointType::B3CURVE_P0; }

    bool operator==(ShapePointRef const & other) const = default;
}; /* end struct ShapePointRef */

/**
 * Growable list of ShapePointRef, stored as one SimpleArray per field so it
 * crosses to Python without a per-element list conversion.
 *
 * @ingroup group_geometry
 */
class ShapePointRefPad
{

public:

    ShapePointRefPad() = default;

    explicit ShapePointRefPad(size_t nelem)
        : m_index(nelem)
        , m_type(nelem)
    {
        for (size_t i = 0; i < nelem; ++i)
        {
            m_index[i] = 0;
            m_type[i] = static_cast<uint8_t>(PointType::SEGMENT_P0);
        }
    }

    // Always clone the input arrays
    ShapePointRefPad(SimpleArray<uint32_t> const & index, SimpleArray<uint8_t> const & type)
        : m_index(index)
        , m_type(type)
    {
        if (index.size() != type.size())
        {
            throw std::invalid_argument(
                std::format("ShapePointRefPad::ShapePointRefPad: index.size() {} type.size() {} are not the same",
                            index.size(),
                            type.size()));
        }
    }

    void append(ShapePointRef const & ref) { append(ref.index, ref.type); }

    void append(uint32_t index, PointType type)
    {
        m_index.push_back(index);
        m_type.push_back(static_cast<uint8_t>(type));
    }

    size_t size() const { return m_index.size(); }
    bool empty() const { return m_index.empty(); }

    void clear()
    {
        m_index.clear();
        m_type.clear();
    }

    ShapePointRef get(size_t i) const
    {
        return ShapePointRef{.index = m_index[i], .type = static_cast<PointType>(m_type[i])};
    }

    ShapePointRef get_at(size_t i) const
    {
        return ShapePointRef{.index = m_index.at(i), .type = static_cast<PointType>(m_type.at(i))};
    }

    bool operator==(ShapePointRefPad const & other) const
    {
        if (size() != other.size())
        {
            return false;
        }
        for (size_t i = 0; i < size(); ++i)
        {
            if (get(i) != other.get(i))
            {
                return false;
            }
        }
        return true;
    }

    bool contains(ShapePointRef const & ref) const
    {
        for (size_t i = 0; i < size(); ++i)
        {
            if (get(i) == ref)
            {
                return true;
            }
        }
        return false;
    }

    SimpleArray<uint32_t> index() { return m_index.as_array(); }
    SimpleArray<uint8_t> type() { return m_type.as_array(); }

private:

    SimpleCollector<uint32_t> m_index;
    SimpleCollector<uint8_t> m_type; ///< PointType stored as its underlying byte.

}; /* end class ShapePointRefPad */

/**
 * Entry stored in the R-tree: shape ID + bounding box.
 *
 * @ingroup group_geometry
 */
template <typename T>
struct ShapeEntry
{
    int32_t shape_id;
    BoundBox3d<T> bbox;
    bool operator==(ShapeEntry const & other) const { return shape_id == other.shape_id; }
}; /* end struct ShapeEntry */

/**
 * RTreeValueOps specialization that gives the R-tree the bounding box of a
 * ShapeEntry.
 *
 * @ingroup group_geometry
 */
template <typename T>
struct RTreeValueOps<ShapeEntry<T>, BoundBox3d<T>>
{
    static BoundBox3d<T> calc_bound_box(ShapeEntry<T> const & entry) { return entry.bbox; }
}; /* end struct RTreeValueOps */

/**
 * Manage all geometry entities.
 *
 * @ingroup group_geometry
 */
template <typename T>
class World
    : public NumberBase<int32_t, T>
    , public std::enable_shared_from_this<World<T>>
{

private:

    class ctor_passkey
    {
    }; /* end class ctor_passkey */

public:

    using real_type = T;
    using value_type = T;
    using size_type = typename NumberBase<int32_t, T>::size_type;
    using point_type = Point3d<T>;
    using segment_type = Segment3d<T>;
    using bezier_type = Bezier3d<T>;
    using point_pad_type = PointPad<T>;
    using segment_pad_type = SegmentPad<T>;
    using curve_pad_type = CurvePad<T>;
    using ring_list_type = RingList<T>;
    using bbox_type = BoundBox3d<T>;
    using obb_type = OrientedBoundBox3d<T>;
    using rtree_type = RTree<ShapeEntry<T>, bbox_type>;

    template <typename... Args>
    static std::shared_ptr<World<T>> construct(Args &&... args)
    {
        return std::make_shared<World<T>>(std::forward<Args>(args)..., ctor_passkey());
    }

    explicit World(ctor_passkey const &)
        : m_points(point_pad_type::construct(/* ndim */ 3))
        , m_segments(segment_pad_type::construct(/* ndim */ 3))
        , m_curves(curve_pad_type::construct(/* ndim */ 3))
        , m_rtree(std::make_unique<rtree_type>())
    {
    }

    World() = delete;
    World(World const &) = delete;
    World(World &&) = delete;
    World & operator=(World const &) = delete;
    World & operator=(World &&) = delete;
    ~World() = default;

    void add_point(point_type const & vertex)
    {
        m_points->append(vertex);
        mark_changed();
    }
    void add_point(value_type x, value_type y, value_type z)
    {
        add_point(point_type(x, y, z));
    }
    size_t npoint() const { return m_points->size(); }
    point_type point(size_t i) const { return m_points->get(i); }
    point_type point_at(size_t i) const
    {
        check_size(i, m_points->size(), "point");
        return m_points->get(i);
    }
    std::shared_ptr<point_pad_type> const & points() const { return m_points; }

    void add_segment(segment_type const & segment)
    {
        m_segments->append(segment);
        m_bare_segment_indices.push_back(m_segments->size() - 1);
        mark_changed();
    }
    void add_segment(point_type const & p0, point_type const & p1)
    {
        add_segment(segment_type(p0, p1));
    }
    size_t nsegment() const { return m_segments->size(); }
    segment_type segment(size_t i) const { return m_segments->get(i); }
    segment_type segment_at(size_t i) const
    {
        check_size(i, m_segments->size(), "segment");
        return m_segments->get(i);
    }
    std::shared_ptr<segment_pad_type> const & segments() { return m_segments; }

    void add_bezier(bezier_type const & bezier)
    {
        m_curves->append(bezier);
        mark_changed();
    }
    void add_bezier(point_type const & p0, point_type const & p1, point_type const & p2, point_type const & p3)
    {
        m_curves->append(p0, p1, p2, p3);
        mark_changed();
    }
    size_t nbezier() const { return m_curves->size(); }
    bezier_type bezier(size_t i) const { return m_curves->get(i); }
    bezier_type bezier_at(size_t i) const
    {
        check_size(i, m_curves->size(), "bezier");
        return m_curves->get_at(i);
    }
    std::shared_ptr<curve_pad_type> const & curves() { return m_curves; }

    /**
     * Add a triangle by decomposing it into 3 segments in the pad.
     * Returns the shape ID for later reference.
     */
    int32_t add_triangle(T x0, T y0, T x1, T y1, T x2, T y2);

    /**
     * Add a line segment as a shape. One segment in the pad.
     */
    int32_t add_line(T x0, T y0, T x1, T y1);

    /**
     * Add an axis-aligned rectangle by decomposing it into 4 segments.
     * (x_min, y_min) is the lower-left corner; (x_max, y_max) the upper-right.
     */
    int32_t add_rectangle(T x_min, T y_min, T x_max, T y_max);

    /**
     * Specialization of add_rectangle with equal side lengths. Tagged SQUARE.
     */
    int32_t add_square(T x_min, T y_min, T size);

    /**
     * Add an axis-aligned ellipse as 4 cubic Bezier curves, one per quadrant,
     * using the standard k = 4*(sqrt(2) - 1)/3 circle approximation.
     * Ellipses own curves, not segments.
     */
    int32_t add_ellipse(T cx, T cy, T rx, T ry);

    /**
     * Specialization of add_ellipse with equal radii. Tagged CIRCLE.
     */
    int32_t add_circle(T cx, T cy, T r);

    /**
     * Add a cubic Bezier controlled by four points.
     */
    int32_t add_bezier_shape(point_type const & p0, point_type const & p1, point_type const & p2, point_type const & p3);

    /**
     * Add a cubic Bezier from a bezier_type struct.
     */
    int32_t add_bezier_shape(bezier_type const & bezier);

    /**
     * Add an open chain of straight segments through the given vertices.
     * Needs at least two vertices; consecutive vertices form one segment each.
     */
    int32_t add_polyline(std::vector<std::array<T, 2>> const & vertices);

    /**
     * Add a polygon with one outer ring and zero or more hole rings. The
     * first ring in `rings` is the outer boundary; the rest are holes.
     * Each ring needs at least 3 vertices. Rings are stored as one
     * contiguous segment run, outer ring first. `rings` may be 2- or
     * 3-dimensional; every ring in one call shares `rings`'s ndim.
     */
    int32_t add_polygon_rings(ring_list_type const & rings);

    /**
     * Add a closed chain of straight segments through the given vertices, with
     * a final segment back to the first. Needs at least three vertices.
     * One-ring special case of add_polygon_rings.
     */
    int32_t add_polygon(std::vector<std::array<T, 2>> const & vertices);

    /**
     * Add a path owning the given straight segments and cubic Beziers as one
     * shape. Either pad may be empty, but not both. The order between
     * segments and curves is not kept.
     */
    int32_t add_path(segment_pad_type const & segments, curve_pad_type const & curves);

    /**
     * Translate all segments and curves belonging to a shape by (dx, dy).
     */
    void translate_shape(int32_t shape_id, value_type dx, value_type dy);

    /**
     * Add a copy of a shape moved by (dx, dy) on top of the draw order and
     * return its id. The copy takes the geometry as it stands, with the
     * type, oriented bounding box, and style, so a turned or point-edited
     * shape copies as it looks. Undo removes the copy.
     */
    int32_t duplicate_shape(int32_t shape_id, value_type dx, value_type dy);

    /**
     * Rotate all segments and curves belonging to a shape by `angle`
     * radians (counter-clockwise in world space) about the pivot (cx, cy).
     */
    void rotate_shape(int32_t shape_id, value_type angle, value_type cx, value_type cy);

    /**
     * Scale a shape by `sx` along the x axis of its oriented bounding box and
     * `sy` along the box's y axis, about the pivot (cx, cy), so a turned
     * shape stretches along its own sides. A CIRCLE or SQUARE scaled unevenly
     * becomes an ELLIPSE or RECTANGLE; an undo restores the type.
     *
     * @throw std::invalid_argument if a factor is not finite and positive.
     */
    void scale_shape(int32_t shape_id, value_type sx, value_type sy, value_type cx, value_type cy);

    /**
     * Move the given control points of a shape by (dx, dy), leaving the rest
     * in place. The oriented bounding box is refitted around the new geometry
     * and keeps its orientation. A RECTANGLE or SQUARE becomes a POLYGON, and
     * an ELLIPSE or CIRCLE a PATH, since the moved points no longer keep the
     * shape they had; an undo restores the type.
     *
     * @throw std::out_of_range if a reference falls outside the shape.
     */
    void move_shape_points(int32_t shape_id, ShapePointRefPad const & refs, value_type dx, value_type dy);

    /**
     * Remove a shape from the R-tree and registry.
     * Segments and curves remain in their pads as dead data; use clear() to reclaim.
     */
    void remove_shape(int32_t shape_id);

    ShapeType shape_type_of(int32_t shape_id) const { return find_shape_or_throw(shape_id).type; }

    /// Segment ``i`` owned by a live shape (0-based within the shape).
    segment_type shape_segment(int32_t shape_id, uint32_t i) const
    {
        ShapeRecord const & rec = find_shape_or_throw(shape_id);
        check_size(i, rec.segment_count, "shape segment");
        return m_segments->get(rec.segment_offset + i);
    }

    /// Curve ``i`` owned by a live shape (0-based within the shape).
    bezier_type shape_curve(int32_t shape_id, uint32_t i) const
    {
        ShapeRecord const & rec = find_shape_or_throw(shape_id);
        check_size(i, rec.curve_count, "shape curve");
        return m_curves->get(rec.curve_offset + i);
    }

    /// Number of straight segments owned by a live shape.
    size_t shape_segment_count(int32_t shape_id) const { return find_shape_or_throw(shape_id).segment_count; }

    /// Number of cubic Beziers owned by a live shape.
    size_t shape_curve_count(int32_t shape_id) const { return find_shape_or_throw(shape_id).curve_count; }

    /**
     * One ring of a live shape (0-based within the shape), with vertices
     * reconstructed from the segment pad in input order (no repeated
     * closing vertex) and its role (outer for ring 0, hole otherwise).
     * Each vertex has 2 elements for a 2-dimensional ring, 3 for a
     * 3-dimensional one.
     */
    struct RingInfo
    {
        RingRole role = RingRole::OUTER;
        std::vector<std::vector<T>> vertices;
    }; /* end struct RingInfo */

    std::vector<RingInfo> shape_rings(int32_t shape_id) const;

    /**
     * Undo the most recent change. A change is any shape operation: creation,
     * deletion, move, rotate, or a future attribute edit. A no-op when nothing
     * is undoable.
     */
    void undo();

    /// Redo the most recently undone change. A no-op when nothing is redoable.
    void redo();

    /**
     * Whether a change is available to undo. False while a compound is open,
     * matching how undo() refuses to run mid-gesture.
     */
    bool can_undo() const { return !m_in_operation && !m_undo_stack.empty(); }

    /**
     * Whether an undone change is available to redo. False while a compound is
     * open, matching how redo() refuses to run mid-gesture.
     */
    bool can_redo() const { return !m_in_operation && !m_redo_stack.empty(); }

    /**
     * Open a compound operation, which groups multiple shape changes into a
     * single undo step. A no-op if a compound is already open.
     */
    void begin_operation();

    /**
     * Close a compound operation, which groups multiple shape changes into a
     * single undo step. A no-op if a compound is not open.
     */
    void end_operation();

    size_t nshape() const { return m_nshape; }

    ShapeStyle const & shape_style(int32_t shape_id) const { return find_shape_or_throw(shape_id).style; }

    /// Change how a shape is drawn. Records an undo step unless nothing changes.
    void set_shape_style(int32_t shape_id, ShapeStyle const & style);

    /**
     * Ids of the live shapes from the bottom of the stack to the top: the
     * order the canvas paints them in, so a later shape covers an earlier one.
     */
    std::vector<int32_t> draw_order() const;

    /// Move a shape to the top of the stack. Each move records an undo step.
    void bring_to_front(int32_t shape_id) { reorder(shape_id, m_draw_order.size() - 1); }
    /// Move a shape to the bottom of the stack.
    void send_to_back(int32_t shape_id) { reorder(shape_id, 0); }
    /// Move a shape above the next live shape over it, if any.
    void bring_forward(int32_t shape_id);
    /// Move a shape below the next live shape under it, if any.
    void send_backward(int32_t shape_id);

    /// The style a newly added shape starts with.
    ShapeStyle const & default_shape_style() const { return m_default_style; }
    void set_default_shape_style(ShapeStyle const & style) { m_default_style = style; }

    uint64_t state_stamp() const { return m_state_stamp; }

    /**
     * True if `shape_id` refers to a live (non-DEAD) shape. Unlike the
     * accessors above this never throws, so callers can probe a stale id.
     */
    bool shape_is_live(int32_t shape_id) const
    {
        return shape_id >= 0 &&
               static_cast<size_t>(shape_id) < m_shape_registry.size() &&
               m_shape_registry[shape_id].type != ShapeType::DEAD;
    }

    /// Axis-aligned bounding box of a live shape, with a zero z extent.
    bbox_type shape_bbox(int32_t shape_id) const { return compute_shape_bbox(find_shape_or_throw(shape_id)); }

    /**
     * World position of a live shape's rotate-handle anchor (the oriented
     * bounding box's top-left corner). Carried by every translate and
     * rotate, so it stays put relative to the shape.
     */
    point_type shape_handle(int32_t shape_id) const
    {
        return shape_obb(shape_id).corner(0);
    }

    /// Oriented bounding box of a live shape, as a copy in the world's value type.
    obb_type shape_obb(int32_t shape_id) const
    {
        return obb_type(find_shape_or_throw(shape_id).obb);
    }

    /// Pick the live shape at world point (x, y).
    int32_t pick_shape(value_type x, value_type y, value_type tol) const;

    /**
     * Query the R-tree for shapes whose bounding box overlaps the viewport.
     */
    std::vector<int32_t> query_visible(T min_x, T min_y, T max_x, T max_y) const;

    /**
     * Collect all segments except those belonging to DEAD shapes.
     * Includes bare segments (added via add_segment) and live shape segments.
     */
    std::shared_ptr<segment_pad_type> collect_live_segments() const;

    /**
     * Collect all curves except those belonging to DEAD shapes.
     * Includes bare curves (added via add_bezier) and live shape curves.
     */
    std::shared_ptr<curve_pad_type> collect_live_curves() const;

    /// Segments that belong to no shape, such as those added by add_segment.
    std::shared_ptr<segment_pad_type> collect_bare_segments() const;
    /// Curves that belong to no shape, such as those added by add_bezier.
    std::shared_ptr<curve_pad_type> collect_bare_curves() const;

    /**
     * Remove all geometry entities (points, segments, curves, shapes)
     * from the world. Rebuilds pads from scratch to reclaim memory.
     */
    void clear();

    /**
     * Describe the world state as a JSON-serializable object.
     */
    std::string describe_state(DescribeLevel level = DescribeLevel::BASIC) const;

private:

    /// Stamp the world as changed; see state_stamp().
    void mark_changed() { ++m_state_stamp; }

    /// 2D endpoints of segment i, as [x0, y0, x1, y1].
    std::vector<double> segment_coords(size_t i) const
    {
        return {m_segments->x0(i), m_segments->y0(i), m_segments->x1(i), m_segments->y1(i)};
    }

    /// 2D control points of curve i, as four [x, y] pairs.
    std::vector<std::vector<double>> curve_coords(size_t i) const
    {
        return {{m_curves->x0(i), m_curves->y0(i)},
                {m_curves->x1(i), m_curves->y1(i)},
                {m_curves->x2(i), m_curves->y2(i)},
                {m_curves->x3(i), m_curves->y3(i)}};
    }

    void check_size(size_t i, size_t s, char const * msg) const
    {
        if (i >= s)
        {
            throw std::out_of_range(std::format("World: ({}) i {} >= size {}", msg, i, s));
        }
    }

    bbox_type compute_shape_bbox(ShapeRecord const & rec) const;

    /**
     * Minimum distance from world point (px, py) to a shape's drawn geometry:
     * its segments and its curves (sampled along each cubic).
     */
    T shape_point_distance(ShapeRecord const & rec, T px, T py) const;

    /// Distance from point (px, py) to the segment (ax, ay)-(bx, by).
    static T point_segment_distance(T px, T py, T ax, T ay, T bx, T by);

    /**
     * Derived facts for the "diagnostics" level: proper crossings between
     * live segments and degenerate shapes/primitives.
     */
    WorldDiagnostics compute_diagnostics() const;

    /**
     * Owner id of each segment and curve: a live shape id, -1 for bare
     * geometry, or the dead sentinel for geometry whose shape was removed.
     */
    void compute_geometry_owners(small_vector<int32_t> & seg_owner, small_vector<int32_t> & curve_owner) const;

    /**
     * Append every proper crossing between two live segments, in ascending
     * index order so the output is deterministic.
     */
    void append_intersections(WorldDiagnostics & diag, small_vector<int32_t> const & seg_owner) const;

    /// Append the degeneracy (if any) of one live shape, dispatched by type.
    void append_shape_degeneracy(WorldDiagnostics & diag, int32_t sid, ShapeRecord const & rec) const;

    /**
     * Append degeneracies of bare segments and curves (those with no owning
     * shape), leaving live-shape degeneracies to append_shape_degeneracy.
     */
    void append_bare_degeneracies(
        WorldDiagnostics & diag, small_vector<int32_t> const & seg_owner, small_vector<int32_t> const & curve_owner) const;

    /**
     * Append a rectangle's four boundary segments and return the pad offset of
     * the first. Shared by add_rectangle and add_square.
     */
    size_t build_rectangle_segments(T x_min, T y_min, T x_max, T y_max);

    /**
     * Append an ellipse's four quadrant cubic Beziers and return the pad
     * offset of the first. Shared by add_ellipse and add_circle.
     */
    size_t build_ellipse_curves(T cx, T cy, T rx, T ry);

    /**
     * Register a new shape owning [segment_offset, segment_offset +
     * segment_count) in the segment pad and [curve_offset, curve_offset +
     * curve_count) in the curve pad. Pushes into the registry and R-tree.
     * Either range may be empty.
     */
    int32_t register_shape(ShapeType type,
                           size_t segment_offset,
                           size_t segment_count,
                           size_t curve_offset = 0,
                           size_t curve_count = 0,
                           size_t ring_offset = 0,
                           size_t ring_count = 0,
                           uint8_t ring_ndim = 0);

    /**
     * Check if shape_id is valid and not DEAD.
     *
     * @throw std::out_of_range if shape_id is out of bounds or shape is DEAD.
     */
    void check_shape_id(int32_t shape_id) const;

    ShapeRecord const & find_shape_or_throw(int32_t shape_id) const
    {
        check_shape_id(shape_id);
        return m_shape_registry[shape_id];
    }

    ShapeRecord & find_shape_or_throw(int32_t shape_id)
    {
        check_shape_id(shape_id);
        return m_shape_registry[shape_id];
    }

    std::shared_ptr<point_pad_type> m_points;

    std::shared_ptr<segment_pad_type> m_segments;
    SimpleCollector<size_t> m_bare_segment_indices; ///< Indices of segments not owned by any shape.

    std::shared_ptr<curve_pad_type> m_curves;

    // TODO: Replace std::vector with a custom SoA container and BoundBoxPad
    // auxiliary class. Consider moving the registry into the R-tree.
    std::vector<ShapeRecord> m_shape_registry;
    // TODO: Replace std::vector with a container that supports moving an
    // element, once the stack order settles.
    std::vector<int32_t> m_draw_order; ///< Every shape id, live or DEAD, bottom of the stack first.

    // TODO: Replace std::vector with SimpleCollector or fold into the same
    // SoA container as m_shape_registry (see the TODO above).
    std::vector<RingEntry> m_ring_registry; ///< Polygon ring ranges; empty for non-polygon shapes.

    size_t m_nshape = 0; ///< Count of live (non-DEAD) shapes.
    uint64_t m_state_stamp = 0; ///< Moves on every change; see state_stamp().
    std::unique_ptr<rtree_type> m_rtree; ///< Spatial index for shapes for viewport query.
    ShapeStyle m_default_style; ///< Style given to each new shape.

    /// The kind of an undoable shape change.
    enum class ShapeOp : uint8_t
    {
        CREATE,
        REMOVE,
        TRANSLATE,
        ROTATE,
        SCALE,
        MOVE_POINTS,
        STYLE,
        REORDER,
    }; /* end enum class ShapeOp */

    /// Record of a single shape change, for undo/redo.
    struct ShapeOperationRecord
    {
        ShapeOp op = ShapeOp::CREATE;
        int32_t shape_id = -1;
        ShapeType type = ShapeType::DEAD; ///< Shape type to restore on undo or redo.
        ShapeType retype = ShapeType::DEAD; ///< Type a MOVE_POINTS or SCALE turned the shape into, or DEAD when it kept its type.

        value_type dx = 0; ///< Net x of a TRANSLATE or MOVE_POINTS.
        value_type dy = 0; ///< Net y of a TRANSLATE or MOVE_POINTS.
        value_type angle = 0; ///< Net angle of a ROTATE, in radians.
        value_type cx = 0; ///< Pivot x of a ROTATE or SCALE.
        value_type cy = 0; ///< Pivot y of a ROTATE or SCALE.
        value_type sx = 1; ///< Net factor of a SCALE along the box's x axis.
        value_type sy = 1; ///< Net factor of a SCALE along the box's y axis.

        // NOLINTNEXTLINE(readability-redundant-member-init)
        ShapePointRefPad refs{}; ///< Points a MOVE_POINTS moved.

        // NOLINTNEXTLINE(readability-redundant-member-init)
        ShapeStyle style_before{}; ///< Style a STYLE change replaced.
        // NOLINTNEXTLINE(readability-redundant-member-init)
        ShapeStyle style_after{}; ///< Style a STYLE change set.

        size_t order_from = 0; ///< Stack position a REORDER moved the shape from.
        size_t order_to = 0; ///< Stack position a REORDER moved the shape to.
    }; /* end struct ShapeOperationRecord */

    /// Translate a shape's geometry in place and reindex it.
    void apply_translate(int32_t shape_id, value_type dx, value_type dy);
    /// Rotate a shape's geometry about (cx, cy) and reindex it.
    void apply_rotate(int32_t shape_id, value_type angle, value_type cx, value_type cy);
    /// Scale a shape's geometry along its box axes about (cx, cy) and reindex it.
    void apply_scale(int32_t shape_id, value_type sx, value_type sy, value_type cx, value_type cy);
    /// Move some control points of a shape, refit its oriented box, and reindex it.
    void translate_points(int32_t shape_id, ShapePointRefPad const & refs, value_type dx, value_type dy);
    /**
     * The type a shape of type @p type becomes once its control points move
     * freely. A rectangle or square is no longer one after a corner moves,
     * and an ellipse or circle no longer one after a control point moves;
     * the other types stay what they are.
     */
    static ShapeType freeform_type(ShapeType type);
    /// Stack position of `shape_id` in the draw order.
    size_t draw_position(int32_t shape_id) const;
    /// Move a live shape to stack position `to` and record the move.
    void reorder(int32_t shape_id, size_t to);
    /// Move the entry at stack position `from` to `to`, shifting those between.
    void apply_reorder(size_t from, size_t to);
    /// Set a shape's type, giving a shape that becomes a POLYGON its outer ring.
    void set_shape_type(ShapeRecord & rec, ShapeType type);
    /**
     * Refit a shape's oriented bounding box tightly around its control
     * points, keeping the box's current orientation.
     */
    void refit_obb(ShapeRecord & rec) const;
    /// Drop a live shape from the spatial index and the live count.
    void kill_shape(int32_t shape_id);
    /// Restore a DEAD shape slot as @p type and reindex it.
    void revive_shape(int32_t shape_id, ShapeType type);

    /// Record one change, merging it into the open compound when one is active.
    void record_op(ShapeOperationRecord const & rec);
    /// Push a finished record as a new undo step and drop the redo history.
    void commit_record(ShapeOperationRecord const & rec);
    /// Apply a record's inverse effect, undoing the change.
    void undo_record(ShapeOperationRecord const & rec);
    /// Apply a record's forward effect, redoing the change.
    void redo_record(ShapeOperationRecord const & rec);
    /// True for a move or rotate record whose net effect is nothing.
    static bool is_noop(ShapeOperationRecord const & rec);

    // TODO: The undo/redo history uses std::vector while the painter is a
    // prototype. Revisit the container (and a memory cap on history depth)
    // when the canvas editing model stabilizes.
    std::vector<ShapeOperationRecord> m_undo_stack; ///< Committed changes; back is next to undo.
    std::vector<ShapeOperationRecord> m_redo_stack; ///< Undone changes; back is next to redo.
    bool m_in_operation = false; ///< Whether a begin/end_operation compound is open.
    bool m_has_open = false; ///< Whether the open compound holds an uncommitted record.
    ShapeOperationRecord m_open_operation; ///< Merged record of the open compound.

}; /* end class World */

template <typename T>
int32_t World<T>::register_shape(ShapeType type,
                                 size_t segment_offset,
                                 size_t segment_count,
                                 size_t curve_offset,
                                 size_t curve_count,
                                 size_t ring_offset,
                                 size_t ring_count,
                                 uint8_t ring_ndim)
{
    auto shape_id = static_cast<int32_t>(m_shape_registry.size());
    m_shape_registry.push_back(ShapeRecord{type, segment_offset, segment_count, curve_offset, curve_count, ring_offset, ring_count, ring_ndim, {}, m_default_style}); // NOLINT(modernize-use-designated-initializers)
    ++m_nshape;
    bbox_type const bb = compute_shape_bbox(m_shape_registry[shape_id]);

    // Seed the oriented bounding box to the axis-aligned bbox.
    // TODO: store the OBB directly in ShapeRecord at construction.
    m_shape_registry[shape_id].obb = OrientedBoundBox3d<double>(
        BoundBox3d<double>(bb.min_x(), bb.min_y(), bb.min_z(), bb.max_x(), bb.max_y(), bb.max_z()));
    m_rtree->insert(ShapeEntry<T>{shape_id, bb});
    m_draw_order.push_back(shape_id);

    // Record the creation so undo removes the shape and redo brings it back
    // with the same type.
    record_op({.op = ShapeOp::CREATE, .shape_id = shape_id, .type = type});
    mark_changed();

    return shape_id;
}

template <typename T>
int32_t World<T>::add_triangle(T x0, T y0, T x1, T y1, T x2, T y2)
{
    size_t const offset = m_segments->size();
    m_segments->append(point_type(x0, y0, 0), point_type(x1, y1, 0));
    m_segments->append(point_type(x1, y1, 0), point_type(x2, y2, 0));
    m_segments->append(point_type(x2, y2, 0), point_type(x0, y0, 0));
    return register_shape(ShapeType::TRIANGLE, offset, 3);
}

template <typename T>
int32_t World<T>::add_line(T x0, T y0, T x1, T y1)
{
    size_t const offset = m_segments->size();
    m_segments->append(point_type(x0, y0, 0), point_type(x1, y1, 0));
    return register_shape(ShapeType::LINE, offset, 1);
}

template <typename T>
size_t World<T>::build_rectangle_segments(T x_min, T y_min, T x_max, T y_max)
{
    size_t const offset = m_segments->size();
    point_type const p00(x_min, y_min, 0);
    point_type const p10(x_max, y_min, 0);
    point_type const p11(x_max, y_max, 0);
    point_type const p01(x_min, y_max, 0);
    m_segments->append(p00, p10);
    m_segments->append(p10, p11);
    m_segments->append(p11, p01);
    m_segments->append(p01, p00);
    return offset;
}

template <typename T>
int32_t World<T>::add_rectangle(T x_min, T y_min, T x_max, T y_max)
{
    return register_shape(ShapeType::RECTANGLE, build_rectangle_segments(x_min, y_min, x_max, y_max), 4);
}

template <typename T>
int32_t World<T>::add_square(T x_min, T y_min, T size)
{
    return register_shape(ShapeType::SQUARE, build_rectangle_segments(x_min, y_min, x_min + size, y_min + size), 4);
}

template <typename T>
size_t World<T>::build_ellipse_curves(T cx, T cy, T rx, T ry)
{
    // Standard cubic-Bezier circle approximation: control-point offset along
    // the tangent is k * radius, with k = 4*(sqrt(2) - 1)/3.
    T const k = T(4) * (std::sqrt(T(2)) - T(1)) / T(3);
    T const kx = k * rx;
    T const ky = k * ry;
    size_t const offset = m_curves->size();
    // Quadrant 1: (cx+rx, cy) -> (cx, cy+ry), sweeping counter-clockwise.
    m_curves->append(
        point_type(cx + rx, cy, 0),
        point_type(cx + rx, cy + ky, 0),
        point_type(cx + kx, cy + ry, 0),
        point_type(cx, cy + ry, 0));
    // Quadrant 2: (cx, cy+ry) -> (cx-rx, cy).
    m_curves->append(
        point_type(cx, cy + ry, 0),
        point_type(cx - kx, cy + ry, 0),
        point_type(cx - rx, cy + ky, 0),
        point_type(cx - rx, cy, 0));
    // Quadrant 3: (cx-rx, cy) -> (cx, cy-ry).
    m_curves->append(
        point_type(cx - rx, cy, 0),
        point_type(cx - rx, cy - ky, 0),
        point_type(cx - kx, cy - ry, 0),
        point_type(cx, cy - ry, 0));
    // Quadrant 4: (cx, cy-ry) -> (cx+rx, cy).
    m_curves->append(
        point_type(cx, cy - ry, 0),
        point_type(cx + kx, cy - ry, 0),
        point_type(cx + rx, cy - ky, 0),
        point_type(cx + rx, cy, 0));
    return offset;
}

template <typename T>
int32_t World<T>::add_ellipse(T cx, T cy, T rx, T ry)
{
    return register_shape(ShapeType::ELLIPSE, /*seg_off*/ 0, /*seg_cnt*/ 0, build_ellipse_curves(cx, cy, rx, ry), 4);
}

template <typename T>
int32_t World<T>::add_circle(T cx, T cy, T r)
{
    return register_shape(ShapeType::CIRCLE, /*seg_off*/ 0, /*seg_cnt*/ 0, build_ellipse_curves(cx, cy, r, r), 4);
}

template <typename T>
int32_t World<T>::add_bezier_shape(point_type const & p0, point_type const & p1, point_type const & p2, point_type const & p3)
{
    size_t const offset = m_curves->size();
    m_curves->append(p0, p1, p2, p3);
    return register_shape(ShapeType::BEZIER, /*seg_off*/ 0, /*seg_cnt*/ 0, offset, 1);
}

template <typename T>
int32_t World<T>::add_bezier_shape(bezier_type const & bezier)
{
    size_t const offset = m_curves->size();
    m_curves->append(bezier);
    return register_shape(ShapeType::BEZIER, /*seg_off*/ 0, /*seg_cnt*/ 0, offset, 1);
}

template <typename T>
int32_t World<T>::add_polyline(std::vector<std::array<T, 2>> const & vertices)
{
    if (vertices.size() < 2)
    {
        throw std::invalid_argument("World: add_polyline needs at least 2 vertices");
    }
    size_t const offset = m_segments->size();
    for (size_t i = 0; i + 1 < vertices.size(); ++i)
    {
        m_segments->append(
            point_type(vertices[i][0], vertices[i][1], 0),
            point_type(vertices[i + 1][0], vertices[i + 1][1], 0));
    }
    return register_shape(ShapeType::POLYLINE, offset, vertices.size() - 1);
}

template <typename T>
int32_t World<T>::add_polygon_rings(ring_list_type const & rings)
{
    if (rings.nring() == 0)
    {
        throw std::invalid_argument("World: add_polygon_rings needs at least one ring");
    }
    for (size_t r = 0; r < rings.nring(); ++r)
    {
        if (rings.ring_size(r) < 3)
        {
            throw std::invalid_argument("World: add_polygon_rings needs at least 3 vertices per ring");
        }
    }
    // Right-hand rule: the outer ring is counter-clockwise (positive signed
    // area), every hole is clockwise (negative). The XY-projected shoelace
    // formula would silently misjudge -- or always read as degenerate -- a
    // 3D ring not aligned with the XY plane (e.g. a vertical wall), so this
    // check only applies to 2-dimensional rings.
    if (rings.ndim() == 2)
    {
        constexpr T ring_area_eps = std::numeric_limits<T>::epsilon() * 100;
        for (size_t r = 0; r < rings.nring(); ++r)
        {
            auto const [area, scale] = rings.signed_area(r);
            if (std::abs(area) <= ring_area_eps * std::max(scale, T(1)))
            {
                throw std::invalid_argument("World: add_polygon_rings rejects a degenerate (zero-area) ring");
            }
            if (r == 0 && area <= 0)
            {
                throw std::invalid_argument("World: add_polygon_rings needs the outer ring wound counter-clockwise");
            }
            if (r != 0 && area >= 0)
            {
                throw std::invalid_argument("World: add_polygon_rings needs hole rings wound clockwise");
            }
        }
    }

    size_t const segment_offset = m_segments->size();
    size_t const ring_offset = m_ring_registry.size();
    for (size_t r = 0; r < rings.nring(); ++r)
    {
        size_t const ring_seg_offset = m_segments->size();
        size_t const nvert = rings.ring_size(r);
        for (size_t i = 0; i < nvert; ++i)
        {
            size_t const j = (i + 1) % nvert;
            m_segments->append(rings.vertex(r, i), rings.vertex(r, j));
        }
        m_ring_registry.push_back(RingEntry{.segment_offset = ring_seg_offset, .segment_count = nvert, .role = r == 0 ? RingRole::OUTER : RingRole::HOLE});
    }
    return register_shape(ShapeType::POLYGON, segment_offset, m_segments->size() - segment_offset,
                          /*curve_offset*/ 0,
                          /*curve_count*/ 0,
                          ring_offset,
                          rings.nring(),
                          rings.ndim());
}

template <typename T>
int32_t World<T>::add_polygon(std::vector<std::array<T, 2>> const & vertices)
{
    if (vertices.size() < 3)
    {
        throw std::invalid_argument("World: add_polygon needs at least 3 vertices");
    }
    ring_list_type rings(/* ndim */ 2);
    rings.begin_ring();
    for (auto const & v : vertices)
    {
        rings.add_vertex(v[0], v[1]);
    }
    return add_polygon_rings(rings);
}

template <typename T>
int32_t World<T>::add_path(segment_pad_type const & segments, curve_pad_type const & curves)
{
    if (segments.size() == 0 && curves.size() == 0)
    {
        throw std::invalid_argument("World: add_path needs at least one segment or curve");
    }
    size_t const segment_offset = m_segments->size();
    size_t const curve_offset = m_curves->size();
    for (size_t i = 0; i < segments.size(); ++i)
    {
        m_segments->append(segments.get(i));
    }
    for (size_t i = 0; i < curves.size(); ++i)
    {
        m_curves->append(curves.get(i));
    }
    return register_shape(ShapeType::PATH, segment_offset, segments.size(), curve_offset, curves.size());
}

template <typename T>
std::vector<typename World<T>::RingInfo> World<T>::shape_rings(int32_t shape_id) const
{
    ShapeRecord const & rec = find_shape_or_throw(shape_id);
    std::vector<RingInfo> result;
    result.reserve(rec.ring_count);
    for (size_t r = 0; r < rec.ring_count; ++r)
    {
        RingEntry const & ring = m_ring_registry[rec.ring_offset + r];
        RingInfo info;
        info.role = ring.role;
        info.vertices.reserve(ring.segment_count);
        for (size_t i = 0; i < ring.segment_count; ++i)
        {
            segment_type const seg = m_segments->get(ring.segment_offset + i);
            if (rec.ring_ndim == 3)
            {
                info.vertices.push_back({seg.p0().x(), seg.p0().y(), seg.p0().z()});
            }
            else
            {
                info.vertices.push_back({seg.p0().x(), seg.p0().y()});
            }
        }
        result.push_back(std::move(info));
    }
    return result;
}

template <typename T>
void World<T>::apply_translate(int32_t shape_id, value_type dx, value_type dy)
{
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    // Remove old entry from R-tree before modifying segments/curves.
    m_rtree->remove(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    for (uint32_t i = 0; i < rec.segment_count; ++i)
    {
        size_t const idx = rec.segment_offset + i;
        m_segments->x0(idx) += dx;
        m_segments->y0(idx) += dy;
        m_segments->x1(idx) += dx;
        m_segments->y1(idx) += dy;
    }
    for (uint32_t i = 0; i < rec.curve_count; ++i)
    {
        size_t const idx = rec.curve_offset + i;
        m_curves->x0(idx) += dx;
        m_curves->y0(idx) += dy;
        m_curves->x1(idx) += dx;
        m_curves->y1(idx) += dy;
        m_curves->x2(idx) += dx;
        m_curves->y2(idx) += dy;
        m_curves->x3(idx) += dx;
        m_curves->y3(idx) += dy;
    }
    // The oriented bounding box rides along with the shape.
    rec.obb.translate(dx, dy);
    // Reinsert with updated bounding box.
    m_rtree->insert(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    mark_changed();
}

template <typename T>
void World<T>::translate_shape(int32_t shape_id, value_type dx, value_type dy)
{
    find_shape_or_throw(shape_id);
    // A zero move changes nothing, so do not churn the R-tree or record an
    // empty undo step (a drag's first event often lands on the press point).
    if (dx == value_type(0) && dy == value_type(0))
    {
        return;
    }
    apply_translate(shape_id, dx, dy);
    record_op({.op = ShapeOp::TRANSLATE, .shape_id = shape_id, .dx = dx, .dy = dy});
}

template <typename T>
int32_t World<T>::duplicate_shape(int32_t shape_id, value_type dx, value_type dy)
{
    // Copy the record, since appending to the registries may move it.
    ShapeRecord const src = find_shape_or_throw(shape_id);

    size_t const segment_offset = m_segments->size();
    for (size_t i = 0; i < src.segment_count; ++i)
    {
        m_segments->append(m_segments->get(src.segment_offset + i));
        size_t const idx = segment_offset + i;
        m_segments->x0(idx) += dx;
        m_segments->y0(idx) += dy;
        m_segments->x1(idx) += dx;
        m_segments->y1(idx) += dy;
    }
    size_t const curve_offset = m_curves->size();
    for (size_t i = 0; i < src.curve_count; ++i)
    {
        m_curves->append(m_curves->get(src.curve_offset + i));
        size_t const idx = curve_offset + i;
        m_curves->x0(idx) += dx;
        m_curves->y0(idx) += dy;
        m_curves->x1(idx) += dx;
        m_curves->y1(idx) += dy;
        m_curves->x2(idx) += dx;
        m_curves->y2(idx) += dy;
        m_curves->x3(idx) += dx;
        m_curves->y3(idx) += dy;
    }
    size_t const ring_offset = m_ring_registry.size();
    for (size_t r = 0; r < src.ring_count; ++r)
    {
        RingEntry ring = m_ring_registry[src.ring_offset + r];
        ring.segment_offset = segment_offset + (ring.segment_offset - src.segment_offset);
        m_ring_registry.push_back(ring);
    }

    int32_t const copy_id = register_shape(
        src.type, segment_offset, src.segment_count, curve_offset, src.curve_count, ring_offset, src.ring_count, src.ring_ndim);
    // The new record starts axis-aligned and in the default style; take the
    // source's turned box and style instead.
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(copy_id)];
    rec.obb = src.obb;
    rec.obb.translate(dx, dy);
    rec.style = src.style;
    return copy_id;
}

template <typename T>
void World<T>::apply_rotate(int32_t shape_id, value_type angle, value_type cx, value_type cy)
{
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];

    // Remove old entry from R-tree before modifying segments/curves.
    m_rtree->remove(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});

    T const cos_a = std::cos(angle);
    T const sin_a = std::sin(angle);

    // Rotate one point about (cx, cy) in place; reads both coordinates
    // before writing either, so x and y rotate from the same origin.
    auto rotate = [&](T & x, T & y)
    {
        T const dx = x - cx;
        T const dy = y - cy;
        x = cx + cos_a * dx - sin_a * dy;
        y = cy + sin_a * dx + cos_a * dy;
    };

    for (uint32_t i = 0; i < rec.segment_count; ++i)
    {
        size_t const idx = rec.segment_offset + i;
        rotate(m_segments->x0(idx), m_segments->y0(idx));
        rotate(m_segments->x1(idx), m_segments->y1(idx));
    }
    for (uint32_t i = 0; i < rec.curve_count; ++i)
    {
        size_t const idx = rec.curve_offset + i;
        rotate(m_curves->x0(idx), m_curves->y0(idx));
        rotate(m_curves->x1(idx), m_curves->y1(idx));
        rotate(m_curves->x2(idx), m_curves->y2(idx));
        rotate(m_curves->x3(idx), m_curves->y3(idx));
    }

    // Rotate the oriented bounding box about the same pivot so it stays
    // fixed relative to the shape.
    rec.obb.rotate(angle, cx, cy);
    // Reinsert with updated bounding box.
    m_rtree->insert(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    mark_changed();
}

template <typename T>
void World<T>::rotate_shape(int32_t shape_id, value_type angle, value_type cx, value_type cy)
{
    find_shape_or_throw(shape_id);
    // A zero rotation changes nothing; skip it like a zero translate so a
    // drag's first event does not record an empty undo step.
    if (angle == value_type(0))
    {
        return;
    }
    apply_rotate(shape_id, angle, cx, cy);
    record_op({.op = ShapeOp::ROTATE, .shape_id = shape_id, .angle = angle, .cx = cx, .cy = cy});
}

template <typename T>
void World<T>::apply_scale(int32_t shape_id, value_type sx, value_type sy, value_type cx, value_type cy)
{
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    m_rtree->remove(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});

    // Along the box's x axis u and y axis v = (-uy, ux), which a positive
    // scale leaves where they are.
    T const ux = static_cast<T>(rec.obb.ux());
    T const uy = static_cast<T>(rec.obb.uy());
    auto scale = [&](T & x, T & y)
    {
        T const dx = x - cx;
        T const dy = y - cy;
        T const a = sx * (dx * ux + dy * uy);
        T const b = sy * (-dx * uy + dy * ux);
        x = cx + a * ux - b * uy;
        y = cy + a * uy + b * ux;
    };

    for (uint32_t i = 0; i < rec.segment_count; ++i)
    {
        size_t const idx = rec.segment_offset + i;
        scale(m_segments->x0(idx), m_segments->y0(idx));
        scale(m_segments->x1(idx), m_segments->y1(idx));
    }
    for (uint32_t i = 0; i < rec.curve_count; ++i)
    {
        size_t const idx = rec.curve_offset + i;
        scale(m_curves->x0(idx), m_curves->y0(idx));
        scale(m_curves->x1(idx), m_curves->y1(idx));
        scale(m_curves->x2(idx), m_curves->y2(idx));
        scale(m_curves->x3(idx), m_curves->y3(idx));
    }

    rec.obb.scale(sx, sy, cx, cy);
    m_rtree->insert(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    mark_changed();
}

template <typename T>
void World<T>::scale_shape(int32_t shape_id, value_type sx, value_type sy, value_type cx, value_type cy)
{
    find_shape_or_throw(shape_id);
    if (!(std::isfinite(sx) && sx > 0) || !(std::isfinite(sy) && sy > 0))
    {
        throw std::invalid_argument(std::format("World::scale_shape: factors ({}, {}) must be finite and positive", sx, sy));
    }
    if (sx == value_type(1) && sy == value_type(1))
    {
        return;
    }
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    ShapeType const type = rec.type;
    ShapeType retype = ShapeType::DEAD;
    if (sx != sy && (type == ShapeType::CIRCLE || type == ShapeType::SQUARE))
    {
        retype = type == ShapeType::CIRCLE ? ShapeType::ELLIPSE : ShapeType::RECTANGLE;
        set_shape_type(rec, retype);
    }
    apply_scale(shape_id, sx, sy, cx, cy);
    record_op({.op = ShapeOp::SCALE, .shape_id = shape_id, .type = type, .retype = retype, .cx = cx, .cy = cy, .sx = sx, .sy = sy});
}

template <typename T>
void World<T>::refit_obb(ShapeRecord & rec) const
{
    // The box keeps its axis, so a shape squeezed to no width (a vertical
    // line) still remembers which way it was turned.
    rec.obb.refit(
        [&](auto && take)
        {
            for (uint32_t i = 0; i < rec.segment_count; ++i)
            {
                size_t const idx = rec.segment_offset + i;
                take(m_segments->x0(idx), m_segments->y0(idx));
                take(m_segments->x1(idx), m_segments->y1(idx));
            }
            for (uint32_t i = 0; i < rec.curve_count; ++i)
            {
                size_t const idx = rec.curve_offset + i;
                take(m_curves->x0(idx), m_curves->y0(idx));
                take(m_curves->x1(idx), m_curves->y1(idx));
                take(m_curves->x2(idx), m_curves->y2(idx));
                take(m_curves->x3(idx), m_curves->y3(idx));
            }
        });
}

template <typename T>
void World<T>::translate_points(int32_t shape_id, ShapePointRefPad const & refs, value_type dx, value_type dy)
{
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    m_rtree->remove(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    auto translate = [dx, dy](T & x, T & y)
    {
        x += dx;
        y += dy;
    };
    for (size_t i = 0; i < refs.size(); ++i)
    {
        ShapePointRef const ref = refs.get(i);
        size_t const idx = (ref.is_curve() ? rec.curve_offset : rec.segment_offset) + ref.index;
        switch (ref.type)
        {
        case PointType::SEGMENT_P0: translate(m_segments->x0(idx), m_segments->y0(idx)); break;
        case PointType::SEGMENT_P1: translate(m_segments->x1(idx), m_segments->y1(idx)); break;
        case PointType::B3CURVE_P0: translate(m_curves->x0(idx), m_curves->y0(idx)); break;
        case PointType::B3CURVE_P1: translate(m_curves->x1(idx), m_curves->y1(idx)); break;
        case PointType::B3CURVE_P2: translate(m_curves->x2(idx), m_curves->y2(idx)); break;
        case PointType::B3CURVE_P3: translate(m_curves->x3(idx), m_curves->y3(idx)); break;
        }
    }
    refit_obb(rec);
    m_rtree->insert(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    mark_changed();
}

template <typename T>
void World<T>::move_shape_points(int32_t shape_id, ShapePointRefPad const & refs, value_type dx, value_type dy)
{
    ShapeRecord const & rec = find_shape_or_throw(shape_id);
    // Check every reference before touching any geometry, so a bad one leaves
    // the shape as it was.
    for (size_t i = 0; i < refs.size(); ++i)
    {
        ShapePointRef const ref = refs.get(i);
        // A pad built from Python arrays may carry a byte outside PointType.
        check_size(static_cast<uint8_t>(ref.type), static_cast<uint8_t>(PointType::B3CURVE_P3) + 1, "point type");
        if (ref.is_curve())
        {
            check_size(ref.index, rec.curve_count, "shape curve");
        }
        else
        {
            check_size(ref.index, rec.segment_count, "shape segment");
        }
    }
    // Like translate_shape, a zero or empty move records no undo step.
    if (refs.empty() || (dx == value_type(0) && dy == value_type(0)))
    {
        return;
    }
    ShapeType const type = rec.type;
    ShapeType const moved_type = freeform_type(type);
    ShapeType const retype = moved_type == type ? ShapeType::DEAD : moved_type;
    if (retype != ShapeType::DEAD)
    {
        set_shape_type(m_shape_registry[static_cast<size_t>(shape_id)], retype);
    }
    translate_points(shape_id, refs, dx, dy);
    record_op({.op = ShapeOp::MOVE_POINTS, .shape_id = shape_id, .type = type, .retype = retype, .dx = dx, .dy = dy, .refs = refs});
}

template <typename T>
ShapeType World<T>::freeform_type(ShapeType type)
{
    switch (type)
    {
    case ShapeType::RECTANGLE:
    case ShapeType::SQUARE: return ShapeType::POLYGON;
    case ShapeType::ELLIPSE:
    case ShapeType::CIRCLE: return ShapeType::PATH;
    default: return type;
    }
}

template <typename T>
void World<T>::set_shape_type(ShapeRecord & rec, ShapeType type)
{
    // The rectangle segments run counter-clockwise as one closed chain, which
    // is the outer ring a POLYGON needs. The ring stays when an undo restores
    // the rectangle, so a redo finds it in place.
    if (type == ShapeType::POLYGON && rec.ring_count == 0)
    {
        rec.ring_offset = m_ring_registry.size();
        rec.ring_count = 1;
        rec.ring_ndim = 2;
        m_ring_registry.push_back(RingEntry{.segment_offset = rec.segment_offset, .segment_count = rec.segment_count, .role = RingRole::OUTER});
    }
    rec.type = type;
}

template <typename T>
std::vector<int32_t> World<T>::draw_order() const
{
    std::vector<int32_t> result;
    result.reserve(m_nshape);
    for (int32_t const id : m_draw_order)
    {
        if (m_shape_registry[static_cast<size_t>(id)].type != ShapeType::DEAD)
        {
            result.push_back(id);
        }
    }
    return result;
}

template <typename T>
size_t World<T>::draw_position(int32_t shape_id) const
{
    auto const it = std::find(m_draw_order.begin(), m_draw_order.end(), shape_id);
    return static_cast<size_t>(it - m_draw_order.begin());
}

template <typename T>
void World<T>::bring_forward(int32_t shape_id)
{
    check_shape_id(shape_id);
    // Step over DEAD entries: a removed shape keeps its place so an undo
    // brings it back where it was, but it covers nothing.
    for (size_t pos = draw_position(shape_id) + 1; pos < m_draw_order.size(); ++pos)
    {
        if (shape_is_live(m_draw_order[pos]))
        {
            reorder(shape_id, pos);
            return;
        }
    }
}

template <typename T>
void World<T>::send_backward(int32_t shape_id)
{
    check_shape_id(shape_id);
    for (size_t pos = draw_position(shape_id); pos > 0; --pos)
    {
        if (shape_is_live(m_draw_order[pos - 1]))
        {
            reorder(shape_id, pos - 1);
            return;
        }
    }
}

template <typename T>
void World<T>::reorder(int32_t shape_id, size_t to)
{
    check_shape_id(shape_id);
    size_t const from = draw_position(shape_id);
    if (from == to)
    {
        return;
    }
    apply_reorder(from, to);
    record_op({.op = ShapeOp::REORDER, .shape_id = shape_id, .order_from = from, .order_to = to});
}

template <typename T>
void World<T>::apply_reorder(size_t from, size_t to)
{
    int32_t const id = m_draw_order[from];
    m_draw_order.erase(m_draw_order.begin() + static_cast<std::ptrdiff_t>(from));
    m_draw_order.insert(m_draw_order.begin() + static_cast<std::ptrdiff_t>(to), id);
    mark_changed();
}

template <typename T>
void World<T>::set_shape_style(int32_t shape_id, ShapeStyle const & style)
{
    ShapeRecord & rec = find_shape_or_throw(shape_id);
    if (rec.style == style)
    {
        return;
    }
    ShapeStyle const before = rec.style;
    rec.style = style;
    mark_changed();
    record_op({.op = ShapeOp::STYLE, .shape_id = shape_id, .style_before = before, .style_after = style});
}

template <typename T>
T World<T>::point_segment_distance(T px, T py, T ax, T ay, T bx, T by)
{
    T const dx = bx - ax;
    T const dy = by - ay;
    T const len2 = dx * dx + dy * dy;
    if (len2 <= T(0)) // degenerate segment: distance to the point
    {
        return std::hypot(px - ax, py - ay);
    }
    T t = ((px - ax) * dx + (py - ay) * dy) / len2;
    t = std::max(T(0), std::min(T(1), t)); // clamp to the segment
    return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
}

template <typename T>
T World<T>::shape_point_distance(ShapeRecord const & rec, T px, T py) const
{
    T best = std::numeric_limits<T>::max();
    for (uint32_t i = 0; i < rec.segment_count; ++i)
    {
        size_t const idx = rec.segment_offset + i;
        best = std::min(best, point_segment_distance(px, py, m_segments->x0(idx), m_segments->y0(idx), m_segments->x1(idx), m_segments->y1(idx)));
    }
    // Flatten each cubic into short chords and measure the point against them.
    constexpr uint32_t SAMPLES = 16;
    for (uint32_t i = 0; i < rec.curve_count; ++i)
    {
        size_t const idx = rec.curve_offset + i;
        T const x0 = m_curves->x0(idx), y0 = m_curves->y0(idx);
        T const x1 = m_curves->x1(idx), y1 = m_curves->y1(idx);
        T const x2 = m_curves->x2(idx), y2 = m_curves->y2(idx);
        T const x3 = m_curves->x3(idx), y3 = m_curves->y3(idx);
        T prev_x = x0, prev_y = y0;
        for (uint32_t s = 1; s <= SAMPLES; ++s)
        {
            T const u = static_cast<T>(s) / static_cast<T>(SAMPLES);
            T const v = T(1) - u;
            T const b0 = v * v * v, b1 = T(3) * v * v * u, b2 = T(3) * v * u * u, b3 = u * u * u;
            T const cx = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3;
            T const cy = b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3;
            best = std::min(best, point_segment_distance(px, py, prev_x, prev_y, cx, cy));
            prev_x = cx;
            prev_y = cy;
        }
    }
    return best;
}

template <typename T>
int32_t World<T>::pick_shape(value_type x, value_type y, value_type tol) const
{
    T const t = tol > T(0) ? tol : T(0);
    std::vector<int32_t> const candidates = query_visible(x - t, y - t, x + t, y + t);
    int32_t best = -1;
    T best_area = T(0);
    for (int32_t const id : candidates)
    {
        ShapeRecord const & rec = m_shape_registry[static_cast<size_t>(id)];
        if (rec.type == ShapeType::DEAD)
        {
            continue;
        }
        bbox_type const bb = compute_shape_bbox(rec);
        bool const inside = x >= bb.min_x() && x <= bb.max_x() && y >= bb.min_y() && y <= bb.max_y();
        if (!inside && shape_point_distance(rec, x, y) > t)
        {
            continue;
        }
        // Prefer the smallest box (inner shapes), ties to the newest shape.
        T const area = (bb.max_x() - bb.min_x()) * (bb.max_y() - bb.min_y());
        if (best == -1 || area < best_area || (area == best_area && id > best))
        {
            best = id;
            best_area = area;
        }
    }
    return best;
}

template <typename T>
void World<T>::kill_shape(int32_t shape_id)
{
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    m_rtree->remove(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    rec.type = ShapeType::DEAD;
    --m_nshape;
    mark_changed();
}

template <typename T>
void World<T>::revive_shape(int32_t shape_id, ShapeType type)
{
    // Geometry stays in the pads while a shape is DEAD, so reviving only
    // restores the type and re-indexes the shape at its current geometry.
    ShapeRecord & rec = m_shape_registry[static_cast<size_t>(shape_id)];
    rec.type = type;
    ++m_nshape;
    m_rtree->insert(ShapeEntry<T>{shape_id, compute_shape_bbox(rec)});
    mark_changed();
}

template <typename T>
void World<T>::remove_shape(int32_t shape_id)
{
    ShapeRecord const & rec = find_shape_or_throw(shape_id);
    ShapeType const type = rec.type;
    kill_shape(shape_id);
    record_op({.op = ShapeOp::REMOVE, .shape_id = shape_id, .type = type});
}

template <typename T>
bool World<T>::is_noop(ShapeOperationRecord const & rec)
{
    // A point drag that ends where it started still changed the shape's type.
    if (rec.retype != ShapeType::DEAD)
    {
        return false;
    }
    return ((rec.op == ShapeOp::TRANSLATE || rec.op == ShapeOp::MOVE_POINTS) && rec.dx == value_type(0) && rec.dy == value_type(0)) ||
           (rec.op == ShapeOp::ROTATE && rec.angle == value_type(0)) ||
           (rec.op == ShapeOp::SCALE && rec.sx == value_type(1) && rec.sy == value_type(1)) ||
           (rec.op == ShapeOp::STYLE && rec.style_before == rec.style_after) ||
           (rec.op == ShapeOp::REORDER && rec.order_from == rec.order_to);
}

template <typename T>
void World<T>::commit_record(ShapeOperationRecord const & rec)
{
    if (is_noop(rec))
    {
        return;
    }
    m_undo_stack.push_back(rec);
    m_redo_stack.clear();
}

template <typename T>
void World<T>::record_op(ShapeOperationRecord const & rec)
{
    if (m_in_operation)
    {
        // Merge the incremental edits of one gesture (same shape, operation,
        // pivot, and moved points) into a single net record, so a drag is one
        // undo step. Translations and point moves add; rotations about a fixed
        // pivot add their angles; scales about a fixed pivot multiply.
        if (m_has_open && m_open_operation.shape_id == rec.shape_id &&
            m_open_operation.op == rec.op && m_open_operation.cx == rec.cx &&
            m_open_operation.cy == rec.cy && m_open_operation.refs == rec.refs)
        {
            m_open_operation.dx += rec.dx;
            m_open_operation.dy += rec.dy;
            m_open_operation.angle += rec.angle;
            m_open_operation.sx *= rec.sx;
            m_open_operation.sy *= rec.sy;
            // A later step may be the one that changed the type; the first
            // step's type stays the one an undo restores.
            if (rec.retype != ShapeType::DEAD)
            {
                m_open_operation.retype = rec.retype;
            }
            m_open_operation.style_after = rec.style_after;
            m_open_operation.order_to = rec.order_to;
        }
        else
        {
            if (m_has_open)
            {
                commit_record(m_open_operation);
            }
            m_open_operation = rec;
            m_has_open = true;
        }
        return;
    }
    commit_record(rec);
}

template <typename T>
void World<T>::undo_record(ShapeOperationRecord const & rec)
{
    // apply_translate, apply_rotate, translate_points, kill_shape, and
    // revive_shape are the internal mutation primitives: they change geometry
    // or the registry and reindex, but never touch the undo history. The
    // public translate_shape, rotate_shape, move_shape_points, and
    // remove_shape wrap these and record an undo step.

    switch (rec.op)
    {
    case ShapeOp::CREATE: kill_shape(rec.shape_id); break;
    case ShapeOp::REMOVE: revive_shape(rec.shape_id, rec.type); break;
    case ShapeOp::TRANSLATE: apply_translate(rec.shape_id, -rec.dx, -rec.dy); break;
    case ShapeOp::ROTATE: apply_rotate(rec.shape_id, -rec.angle, rec.cx, rec.cy); break;
    case ShapeOp::SCALE:
        if (rec.retype != ShapeType::DEAD)
        {
            set_shape_type(m_shape_registry[static_cast<size_t>(rec.shape_id)], rec.type);
        }
        apply_scale(rec.shape_id, 1 / rec.sx, 1 / rec.sy, rec.cx, rec.cy);
        break;
    case ShapeOp::MOVE_POINTS:
        if (rec.retype != ShapeType::DEAD)
        {
            set_shape_type(m_shape_registry[static_cast<size_t>(rec.shape_id)], rec.type);
        }
        translate_points(rec.shape_id, rec.refs, -rec.dx, -rec.dy);
        break;
    case ShapeOp::STYLE:
        m_shape_registry[static_cast<size_t>(rec.shape_id)].style = rec.style_before;
        mark_changed();
        break;
    case ShapeOp::REORDER: apply_reorder(rec.order_to, rec.order_from); break;
    }
}

template <typename T>
void World<T>::redo_record(ShapeOperationRecord const & rec)
{
    switch (rec.op)
    {
    case ShapeOp::CREATE: revive_shape(rec.shape_id, rec.type); break;
    case ShapeOp::REMOVE: kill_shape(rec.shape_id); break;
    case ShapeOp::TRANSLATE: apply_translate(rec.shape_id, rec.dx, rec.dy); break;
    case ShapeOp::ROTATE: apply_rotate(rec.shape_id, rec.angle, rec.cx, rec.cy); break;
    case ShapeOp::SCALE:
        if (rec.retype != ShapeType::DEAD)
        {
            set_shape_type(m_shape_registry[static_cast<size_t>(rec.shape_id)], rec.retype);
        }
        apply_scale(rec.shape_id, rec.sx, rec.sy, rec.cx, rec.cy);
        break;
    case ShapeOp::MOVE_POINTS:
        if (rec.retype != ShapeType::DEAD)
        {
            set_shape_type(m_shape_registry[static_cast<size_t>(rec.shape_id)], rec.retype);
        }
        translate_points(rec.shape_id, rec.refs, rec.dx, rec.dy);
        break;
    case ShapeOp::STYLE:
        m_shape_registry[static_cast<size_t>(rec.shape_id)].style = rec.style_after;
        mark_changed();
        break;
    case ShapeOp::REORDER: apply_reorder(rec.order_from, rec.order_to); break;
    }
}

template <typename T>
void World<T>::begin_operation()
{
    // A dangling compound (a gesture abandoned without end_operation) is
    // finalized so the stacks never carry an unterminated step.
    if (m_in_operation)
    {
        end_operation();
    }
    m_in_operation = true;
    m_has_open = false;
}

template <typename T>
void World<T>::end_operation()
{
    if (!m_in_operation)
    {
        return;
    }
    m_in_operation = false;
    if (m_has_open)
    {
        commit_record(m_open_operation);
        m_has_open = false;
    }
}

template <typename T>
void World<T>::undo()
{
    // Undo while a compound operation is open (e.g. an Undo shortcut fired
    // mid-drag) would unwind state from under the uncommitted gesture and
    // corrupt the history; ignore it until end_operation() closes the gesture.
    if (m_in_operation || m_undo_stack.empty())
    {
        return;
    }
    ShapeOperationRecord const rec = m_undo_stack.back();
    m_undo_stack.pop_back();
    undo_record(rec);
    m_redo_stack.push_back(rec);
}

template <typename T>
void World<T>::redo()
{
    // See undo(): redo is likewise ignored while a compound operation is open.
    if (m_in_operation || m_redo_stack.empty())
    {
        return;
    }
    ShapeOperationRecord const rec = m_redo_stack.back();
    m_redo_stack.pop_back();
    redo_record(rec);
    m_undo_stack.push_back(rec);
}

template <typename T>
std::vector<int32_t> World<T>::query_visible(T min_x, T min_y, T max_x, T max_y) const
{
    bbox_type const viewport(min_x, min_y, T(0), max_x, max_y, T(0));
    std::vector<ShapeEntry<T>> hits;
    m_rtree->search(viewport, hits);
    std::vector<int32_t> ids;
    ids.reserve(hits.size());
    for (auto const & entry : hits)
    {
        ids.push_back(entry.shape_id);
    }
    return ids;
}

template <typename T>
std::shared_ptr<typename World<T>::segment_pad_type> World<T>::collect_live_segments() const
{
    // Mark segment indices owned by DEAD shapes.
    small_vector<bool> dead(m_segments->size(), false);
    for (auto const & rec : m_shape_registry)
    {
        if (rec.type != ShapeType::DEAD)
        {
            continue;
        }
        for (uint32_t i = 0; i < rec.segment_count; ++i)
        {
            dead[rec.segment_offset + i] = true;
        }
    }
    auto result = segment_pad_type::construct(/* ndim */ 3);
    for (size_t i = 0; i < m_segments->size(); ++i)
    {
        if (!dead[i])
        {
            // includes both bare segments and segments of live shapes
            result->append(m_segments->get(i));
        }
    }
    return result;
}

template <typename T>
std::shared_ptr<typename World<T>::curve_pad_type> World<T>::collect_live_curves() const
{
    // Mark curve indices owned by DEAD shapes.
    small_vector<bool> dead(m_curves->size(), false);
    for (auto const & rec : m_shape_registry)
    {
        if (rec.type != ShapeType::DEAD)
        {
            continue;
        }
        for (uint32_t i = 0; i < rec.curve_count; ++i)
        {
            dead[rec.curve_offset + i] = true;
        }
    }
    auto result = curve_pad_type::construct(/* ndim */ 3);
    for (size_t i = 0; i < m_curves->size(); ++i)
    {
        if (!dead[i])
        {
            // includes both bare curves and curves of live shapes
            result->append(m_curves->get(i));
        }
    }
    return result;
}

template <typename T>
std::shared_ptr<typename World<T>::segment_pad_type> World<T>::collect_bare_segments() const
{
    small_vector<bool> owned(m_segments->size(), false);
    for (auto const & rec : m_shape_registry)
    {
        for (size_t i = 0; i < rec.segment_count; ++i)
        {
            owned[rec.segment_offset + i] = true;
        }
    }
    auto result = segment_pad_type::construct(/* ndim */ 3);
    for (size_t i = 0; i < m_segments->size(); ++i)
    {
        if (!owned[i])
        {
            result->append(m_segments->get(i));
        }
    }
    return result;
}

template <typename T>
std::shared_ptr<typename World<T>::curve_pad_type> World<T>::collect_bare_curves() const
{
    small_vector<bool> owned(m_curves->size(), false);
    for (auto const & rec : m_shape_registry)
    {
        for (size_t i = 0; i < rec.curve_count; ++i)
        {
            owned[rec.curve_offset + i] = true;
        }
    }
    auto result = curve_pad_type::construct(/* ndim */ 3);
    for (size_t i = 0; i < m_curves->size(); ++i)
    {
        if (!owned[i])
        {
            result->append(m_curves->get(i));
        }
    }
    return result;
}

template <typename T>
void World<T>::clear()
{
    m_points = point_pad_type::construct(/* ndim */ 3);
    m_segments = segment_pad_type::construct(/* ndim */ 3);
    m_curves = curve_pad_type::construct(/* ndim */ 3);
    m_bare_segment_indices.clear();
    m_shape_registry.clear();
    m_draw_order.clear();
    m_ring_registry.clear();
    m_nshape = 0;
    m_rtree = std::make_unique<rtree_type>();
    m_undo_stack.clear();
    m_redo_stack.clear();
    m_in_operation = false;
    m_has_open = false;
    mark_changed();
}

template <typename T>
typename World<T>::bbox_type World<T>::compute_shape_bbox(ShapeRecord const & rec) const
{
    T mn_x = std::numeric_limits<T>::max();
    T mn_y = std::numeric_limits<T>::max();
    T mx_x = std::numeric_limits<T>::lowest();
    T mx_y = std::numeric_limits<T>::lowest();
    for (uint32_t i = 0; i < rec.segment_count; ++i)
    {
        size_t const idx = rec.segment_offset + i;
        mn_x = std::min({mn_x, m_segments->x0(idx), m_segments->x1(idx)});
        mn_y = std::min({mn_y, m_segments->y0(idx), m_segments->y1(idx)});
        mx_x = std::max({mx_x, m_segments->x0(idx), m_segments->x1(idx)});
        mx_y = std::max({mx_y, m_segments->y0(idx), m_segments->y1(idx)});
    }
    // Bound curves by the convex hull of their cubic control points. For
    // 4-quadrant cubic-Bezier ellipses this is exactly the ellipse bbox.
    for (uint32_t i = 0; i < rec.curve_count; ++i)
    {
        size_t const idx = rec.curve_offset + i;
        mn_x = std::min({mn_x, m_curves->x0(idx), m_curves->x1(idx), m_curves->x2(idx), m_curves->x3(idx)});
        mn_y = std::min({mn_y, m_curves->y0(idx), m_curves->y1(idx), m_curves->y2(idx), m_curves->y3(idx)});
        mx_x = std::max({mx_x, m_curves->x0(idx), m_curves->x1(idx), m_curves->x2(idx), m_curves->x3(idx)});
        mx_y = std::max({mx_y, m_curves->y0(idx), m_curves->y1(idx), m_curves->y2(idx), m_curves->y3(idx)});
    }
    return bbox_type(mn_x, mn_y, T(0), mx_x, mx_y, T(0));
}

template <typename T>
void World<T>::check_shape_id(int32_t shape_id) const
{
    if (shape_id < 0 ||
        static_cast<size_t>(shape_id) >= m_shape_registry.size())
    {
        throw std::out_of_range(
            std::format("World: shape_id {} not found", shape_id));
    }
    if (m_shape_registry[shape_id].type == ShapeType::DEAD)
    {
        throw std::invalid_argument(
            std::format("World: shape_id {} is DEAD", shape_id));
    }
}

template <typename T>
std::string World<T>::describe_state(DescribeLevel level) const
{
    // Find the segments and curves owned by live shapes
    small_vector<bool> segment_owned(m_segments->size(), false);
    small_vector<bool> curve_owned(m_curves->size(), false);

    WorldState state;
    for (size_t sid = 0; sid < m_shape_registry.size(); ++sid)
    {
        ShapeRecord const & rec = m_shape_registry[sid];
        for (uint32_t i = 0; i < rec.segment_count; ++i)
        {
            segment_owned[rec.segment_offset + i] = true;
        }
        for (uint32_t i = 0; i < rec.curve_count; ++i)
        {
            curve_owned[rec.curve_offset + i] = true;
        }
        if (rec.type == ShapeType::DEAD)
        {
            continue;
        }
        bbox_type const bb = compute_shape_bbox(rec);
        WorldShapeState shape;
        shape.id() = static_cast<int32_t>(sid);
        shape.type() = rec.type;
        shape.bbox() = {bb.min_x(), bb.min_y(), bb.max_x(), bb.max_y()};
        for (uint32_t i = 0; i < rec.segment_count; ++i)
        {
            shape.segments().push_back(segment_coords(rec.segment_offset + i));
        }
        for (uint32_t i = 0; i < rec.curve_count; ++i)
        {
            shape.curves().push_back(curve_coords(rec.curve_offset + i));
        }
        state.shapes().push_back(std::move(shape));
    }

    for (size_t i = 0; i < m_segments->size(); ++i)
    {
        if (!segment_owned[i])
        {
            // already exclude DEAD shape segments, but include bare segments
            state.segments().push_back(segment_coords(i));
        }
    }
    for (size_t i = 0; i < m_curves->size(); ++i)
    {
        if (!curve_owned[i])
        {
            state.curves().push_back(curve_coords(i));
        }
    }
    for (size_t i = 0; i < m_points->size(); ++i)
    {
        point_type const p = m_points->get(i);
        state.points().push_back({p.x(), p.y()});
    }

    if (level == DescribeLevel::DIAGNOSTICS)
    {
        state.diagnostics() = compute_diagnostics();
    }
    return state.to_json();
}

template <typename T>
WorldDiagnostics World<T>::compute_diagnostics() const
{
    small_vector<int32_t> seg_owner(m_segments->size(), -1);
    small_vector<int32_t> curve_owner(m_curves->size(), -1);
    compute_geometry_owners(seg_owner, curve_owner);

    WorldDiagnostics diag;
    append_intersections(diag, seg_owner);

    for (size_t sid = 0; sid < m_shape_registry.size(); ++sid)
    {
        ShapeRecord const & rec = m_shape_registry[sid];
        if (rec.type != ShapeType::DEAD)
        {
            append_shape_degeneracy(diag, static_cast<int32_t>(sid), rec);
        }
    }
    append_bare_degeneracies(diag, seg_owner, curve_owner);
    return diag;
}

template <typename T>
void World<T>::compute_geometry_owners(small_vector<int32_t> & seg_owner, small_vector<int32_t> & curve_owner) const
{
    // The dead sentinel marks geometry whose shape was removed, so callers can
    // exclude it; bare geometry keeps the -1 the caller initialized it with.
    constexpr int32_t dead_owner = std::numeric_limits<int32_t>::min();
    for (size_t sid = 0; sid < m_shape_registry.size(); ++sid)
    {
        ShapeRecord const & rec = m_shape_registry[sid];
        int32_t const owner = (rec.type == ShapeType::DEAD) ? dead_owner : static_cast<int32_t>(sid);
        for (uint32_t i = 0; i < rec.segment_count; ++i)
        {
            seg_owner[rec.segment_offset + i] = owner;
        }
        for (uint32_t i = 0; i < rec.curve_count; ++i)
        {
            curve_owner[rec.curve_offset + i] = owner;
        }
    }
}

template <typename T>
void World<T>::append_intersections(WorldDiagnostics & diag, small_vector<int32_t> const & seg_owner) const
{
    constexpr int32_t dead_owner = std::numeric_limits<int32_t>::min();
    for (size_t i = 0; i < m_segments->size(); ++i)
    {
        if (seg_owner[i] == dead_owner)
        {
            continue;
        }
        for (size_t j = i + 1; j < m_segments->size(); ++j)
        {
            if (seg_owner[j] == dead_owner)
            {
                continue;
            }
            auto const hit = detail::segment_proper_intersection(
                m_segments->x0(i), m_segments->y0(i), m_segments->x1(i), m_segments->y1(i), m_segments->x0(j), m_segments->y0(j), m_segments->x1(j), m_segments->y1(j));
            if (hit)
            {
                diag.add_intersection(seg_owner[i], seg_owner[j], hit->x(), hit->y());
            }
        }
    }
}

template <typename T>
void World<T>::append_bare_degeneracies(
    WorldDiagnostics & diag, small_vector<int32_t> const & seg_owner, small_vector<int32_t> const & curve_owner) const
{
    for (size_t i = 0; i < m_segments->size(); ++i)
    {
        if (seg_owner[i] == -1 && detail::is_zero_length(m_segments->x0(i), m_segments->y0(i), m_segments->x1(i), m_segments->y1(i)))
        {
            diag.add_degeneracy(-1, "segment", "zero-length");
        }
    }
    for (size_t i = 0; i < m_curves->size(); ++i)
    {
        if (curve_owner[i] == -1 && detail::is_coincident_controls(m_curves->x0(i), m_curves->y0(i), m_curves->x1(i), m_curves->y1(i), m_curves->x2(i), m_curves->y2(i), m_curves->x3(i), m_curves->y3(i)))
        {
            diag.add_degeneracy(-1, "bezier", "coincident-controls");
        }
    }
}

template <typename T>
void World<T>::append_shape_degeneracy(WorldDiagnostics & diag, int32_t sid, ShapeRecord const & rec) const
{
    switch (rec.type)
    {
    case ShapeType::LINE:
    {
        size_t const idx = rec.segment_offset;
        if (detail::is_zero_length(m_segments->x0(idx), m_segments->y0(idx), m_segments->x1(idx), m_segments->y1(idx)))
        {
            diag.add_degeneracy(sid, "line", "zero-length");
        }
        break;
    }
    case ShapeType::TRIANGLE:
    {
        // Vertices A, B, C are the first two segments' endpoints.
        size_t const s0 = rec.segment_offset;
        size_t const s1 = rec.segment_offset + 1;
        if (detail::is_collinear(m_segments->x0(s0), m_segments->y0(s0), m_segments->x1(s0), m_segments->y1(s0), m_segments->x1(s1), m_segments->y1(s1)))
        {
            diag.add_degeneracy(sid, "triangle", "collinear");
        }
        break;
    }
    case ShapeType::RECTANGLE:
    case ShapeType::SQUARE:
    {
        bbox_type const bb = compute_shape_bbox(rec);
        if (detail::is_zero_extent(bb.min_x(), bb.min_y(), bb.max_x(), bb.max_y()))
        {
            diag.add_degeneracy(sid, shape_type_name(rec.type), "zero-area");
        }
        break;
    }
    case ShapeType::ELLIPSE:
    case ShapeType::CIRCLE:
    {
        bbox_type const bb = compute_shape_bbox(rec);
        if (detail::is_zero_extent(bb.min_x(), bb.min_y(), bb.max_x(), bb.max_y()))
        {
            diag.add_degeneracy(sid, shape_type_name(rec.type), "zero-radius");
        }
        break;
    }
    case ShapeType::BEZIER:
    {
        size_t const idx = rec.curve_offset;
        if (detail::is_coincident_controls(m_curves->x0(idx), m_curves->y0(idx), m_curves->x1(idx), m_curves->y1(idx), m_curves->x2(idx), m_curves->y2(idx), m_curves->x3(idx), m_curves->y3(idx)))
        {
            diag.add_degeneracy(sid, "bezier", "coincident-controls");
        }
        break;
    }
    default:
        break;
    }
}

using WorldFp32 = World<float>;
using WorldFp64 = World<double>;

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
