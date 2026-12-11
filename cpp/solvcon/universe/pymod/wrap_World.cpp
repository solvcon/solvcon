/*
 * Copyright (c) 2023, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/universe/pymod/universe_pymod.hpp> // Must be the first include.
#include <pybind11/operators.h>

namespace solvcon
{

namespace python
{

static char const * stroke_style_name(StrokeStyle value)
{
    switch (value)
    {
    case StrokeStyle::SOLID: return "SOLID";
    case StrokeStyle::DASH: return "DASH";
    case StrokeStyle::DOT: return "DOT";
    }
    return "SOLID";
}

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapShapeStyle
    : public WrapBase<WrapShapeStyle, ShapeStyle>
{

public:

    using base_type = WrapBase<WrapShapeStyle, ShapeStyle>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapShapeStyle(pybind11::module & mod, char const * pyname, char const * pydoc);

}; /* end class WrapShapeStyle */

WrapShapeStyle::WrapShapeStyle(pybind11::module & mod, char const * pyname, char const * pydoc)
    : base_type(mod, pyname, pydoc)
{
    namespace py = pybind11;

    (*this)
        .def(
            py::init<uint32_t, float, uint32_t, StrokeStyle>(),
            py::arg("stroke_color") = 0,
            py::arg("stroke_width") = 0.0F,
            py::arg("fill_color") = 0,
            py::arg("stroke_style") = StrokeStyle::SOLID)
        //
        ;

    (*this)
        .def_property("stroke_color", &wrapped_type::stroke_color, &wrapped_type::set_stroke_color)
        .def_property("stroke_width", &wrapped_type::stroke_width, &wrapped_type::set_stroke_width)
        .def_property("fill_color", &wrapped_type::fill_color, &wrapped_type::set_fill_color)
        .def_property("stroke_style", &wrapped_type::stroke_style, &wrapped_type::set_stroke_style)
        .def_property_readonly("has_fill", &wrapped_type::has_fill)
        .def(py::self == py::self) // NOLINT(misc-redundant-expression)
        .def(
            "__repr__",
            [](wrapped_type const & self)
            {
                return std::format("ShapeStyle(stroke_color={:#010x}, stroke_width={}, fill_color={:#010x}, stroke_style=StrokeStyle.{})",
                                   self.stroke_color(),
                                   self.stroke_width(),
                                   self.fill_color(),
                                   stroke_style_name(self.stroke_style()));
            })
        //
        ;
}

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapShapePointRefPad
    : public WrapBase<WrapShapePointRefPad, ShapePointRefPad>
{

public:

    using base_type = WrapBase<WrapShapePointRefPad, ShapePointRefPad>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapShapePointRefPad(pybind11::module & mod, char const * pyname, char const * pydoc);

}; /* end class WrapShapePointRefPad */

WrapShapePointRefPad::WrapShapePointRefPad(pybind11::module & mod, char const * pyname, char const * pydoc)
    : base_type(mod, pyname, pydoc)
{
    namespace py = pybind11;

    (*this)
        .def(py::init<>())
        .def(py::init<size_t>(), py::arg("nelem"))
        .def(
            py::init<SimpleArray<uint32_t> const &, SimpleArray<uint8_t> const &>(),
            py::arg("index"),
            py::arg("type"))
        //
        ;

    (*this)
        .def("__len__", &wrapped_type::size)
        .def(
            "append",
            py::overload_cast<uint32_t, PointType>(&wrapped_type::append),
            py::arg("index"),
            py::arg("type"))
        .def("clear", &wrapped_type::clear)
        .def(
            "get_at",
            [](wrapped_type const & self, size_t i)
            {
                ShapePointRef const ref = self.get_at(i);
                return std::make_tuple(ref.index, ref.type);
            },
            py::arg("i"))
        .def_property_readonly("index", &wrapped_type::index)
        .def_property_readonly("type", &wrapped_type::type)
        //
        ;
}

template <typename T>
class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapWorld
    : public WrapBase<WrapWorld<T>, World<T>, std::shared_ptr<World<T>>>
{

public:

    using base_type = WrapBase<WrapWorld<T>, World<T>, std::shared_ptr<World<T>>>;
    using wrapped_type = typename base_type::wrapped_type;

    using value_type = typename wrapped_type::value_type;
    using point_type = typename wrapped_type::point_type;
    using segment_type = typename wrapped_type::segment_type;
    using segment_pad_type = typename wrapped_type::segment_pad_type;
    using bezier_type = typename wrapped_type::bezier_type;
    using curve_pad_type = typename wrapped_type::curve_pad_type;
    using ring_list_type = typename wrapped_type::ring_list_type;

    friend typename base_type::root_base_type;

protected:

    WrapWorld(pybind11::module & mod, char const * pyname, char const * pydoc);

    WrapWorld & wrap_management();
    WrapWorld & wrap_point();
    WrapWorld & wrap_segment();
    WrapWorld & wrap_bezier();
    WrapWorld & wrap_shape();

private:

    /// Build a RingList from Python's nested [ring][vertex][coordinate]
    /// lists, inferring ndim from the data and rejecting inconsistent
    /// per-vertex coordinate counts.
    static ring_list_type build_ring_list(std::vector<std::vector<std::vector<value_type>>> const & rings);
}; /* end class WrapWorld */

template <typename T>
WrapWorld<T>::WrapWorld(pybind11::module & mod, const char * pyname, const char * pydoc)
    : base_type(mod, pyname, pydoc)
{
    namespace py = pybind11;

    (*this)
        .wrap_management()
        .wrap_point()
        .wrap_segment()
        .wrap_bezier()
        .wrap_shape()
        //
        ;
}

template <typename T>
WrapWorld<T> & WrapWorld<T>::wrap_management()
{
    namespace py = pybind11;

    (*this)
        .def(
            py::init(
                []()
                { return wrapped_type::construct(); }))
        //
        ;

    (*this)
        .def_property_readonly("nshape", &wrapped_type::nshape)
        .def_property_readonly(
            "state_stamp",
            &wrapped_type::state_stamp,
            "A stamp that changes whenever what the world draws does. The "
            "number means nothing on its own; a different one is a different "
            "world.")
        .def("undo", &wrapped_type::undo)
        .def("redo", &wrapped_type::redo)
        .def_property_readonly("can_undo", &wrapped_type::can_undo)
        .def_property_readonly("can_redo", &wrapped_type::can_redo)
        .def("begin_operation", &wrapped_type::begin_operation)
        .def("end_operation", &wrapped_type::end_operation)
        .def(
            "remove_shape",
            &wrapped_type::remove_shape,
            py::arg("shape_id"))
        .def(
            "shape_type_of",
            [](wrapped_type const & self, int32_t shape_id)
            {
                return shape_type_name(self.shape_type_of(shape_id));
            },
            py::arg("shape_id"))
        .def(
            "describe_state",
            [](wrapped_type const & self, std::string const & level)
            {
                return self.describe_state(describe_level_from_string(level));
            },
            py::arg("level") = "basic")
        .def("clear", &wrapped_type::clear)
        .def(
            "translate_shape",
            &wrapped_type::translate_shape,
            py::arg("shape_id"),
            py::arg("dx"),
            py::arg("dy"))
        .def(
            "duplicate_shape",
            &wrapped_type::duplicate_shape,
            py::arg("shape_id"),
            py::arg("dx") = 0.0,
            py::arg("dy") = 0.0)
        .def(
            "rotate_shape",
            &wrapped_type::rotate_shape,
            py::arg("shape_id"),
            py::arg("angle"),
            py::arg("cx"),
            py::arg("cy"))
        .def(
            "scale_shape",
            &wrapped_type::scale_shape,
            py::arg("shape_id"),
            py::arg("sx"),
            py::arg("sy"),
            py::arg("cx"),
            py::arg("cy"))
        .def(
            "move_shape_points",
            &wrapped_type::move_shape_points,
            py::arg("shape_id"),
            py::arg("refs"),
            py::arg("dx"),
            py::arg("dy"),
            "Move control points of a shape by (dx, dy). refs is a "
            "ShapePointRefPad; each entry names a segment or curve index of "
            "the shape and the PointType of the control point on it.")
        .def(
            "set_shape_style",
            &wrapped_type::set_shape_style,
            py::arg("shape_id"),
            py::arg("style"),
            "Set how a shape is drawn. Records an undo step.")
        .def(
            "shape_style",
            [](wrapped_type const & self, int32_t shape_id)
            {
                return self.shape_style(shape_id);
            },
            py::arg("shape_id"),
            "A copy of the shape's style. Changing the copy leaves the shape "
            "as it is; pass it to set_shape_style to apply it.")
        .def(
            "set_default_shape_style",
            &wrapped_type::set_default_shape_style,
            py::arg("style"),
            "Set the style each shape added from now on starts with.")
        .def("draw_order", &wrapped_type::draw_order, "Ids of the live shapes, bottom of the stack first.")
        .def("bring_to_front", &wrapped_type::bring_to_front, py::arg("shape_id"))
        .def("send_to_back", &wrapped_type::send_to_back, py::arg("shape_id"))
        .def("bring_forward", &wrapped_type::bring_forward, py::arg("shape_id"))
        .def("send_backward", &wrapped_type::send_backward, py::arg("shape_id"))
        .def(
            "default_shape_style",
            [](wrapped_type const & self)
            {
                return self.default_shape_style();
            },
            "A copy of the style new shapes start with.")
        .def(
            "shape_is_live",
            &wrapped_type::shape_is_live,
            py::arg("shape_id"))
        .def("shape_bbox", &wrapped_type::shape_bbox, py::arg("shape_id"))
        .def("shape_handle", &wrapped_type::shape_handle, py::arg("shape_id"))
        .def("shape_obb", &wrapped_type::shape_obb, py::arg("shape_id"))
        .def(
            "shape_rings",
            [](wrapped_type const & self, int32_t shape_id)
            {
                py::list result;
                for (auto const & ring : self.shape_rings(shape_id))
                {
                    py::dict d;
                    d["role"] = (ring.role == RingRole::OUTER) ? "outer" : "hole";
                    d["vertices"] = ring.vertices;
                    result.append(d);
                }
                return result;
            },
            py::arg("shape_id"))
        .def(
            "pick_shape",
            &wrapped_type::pick_shape,
            py::arg("x"),
            py::arg("y"),
            py::arg("tol"))
        .def(
            "query_visible",
            &wrapped_type::query_visible,
            py::arg("min_x"),
            py::arg("min_y"),
            py::arg("max_x"),
            py::arg("max_y"))
        //
        ;

    return *this;
}

template <typename T>
WrapWorld<T> & WrapWorld<T>::wrap_point()
{
    namespace py = pybind11;

    // Point.
    (*this)
        .def(
            "add_point",
            [](wrapped_type & self, point_type const & point)
            {
                self.add_point(point);
                return self.point_at(self.npoint() - 1);
            },
            py::arg("point"))
        .def(
            "add_point",
            [](wrapped_type & self, value_type x, value_type y, value_type z)
            {
                self.add_point(x, y, z);
                return self.point_at(self.npoint() - 1);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("z"))
        .def_property_readonly("npoint", &wrapped_type::npoint)
        .def("point", &wrapped_type::point_at)
        .def_property_readonly("points", &wrapped_type::points)
        //
        ;

    return *this;
}

template <typename T>
WrapWorld<T> & WrapWorld<T>::wrap_segment()
{
    namespace py = pybind11;

    // Segment.
    (*this)
        .def(
            "add_segment",
            [](wrapped_type & self, segment_type const & edge)
            {
                self.add_segment(edge);
                return self.segment_at(self.nsegment() - 1);
            },
            py::arg("s"))
        .def(
            "add_segment",
            [](wrapped_type & self, point_type const & p0, point_type const & p1)
            {
                self.add_segment(p0, p1);
                return self.segment_at(self.nsegment() - 1);
            },
            py::arg("p0"),
            py::arg("p1"))
        .def(
            "add_segments",
            [](wrapped_type & self, segment_pad_type const & segment_pad)
            {
                for (size_t i = 0; i < segment_pad.size(); ++i)
                {
                    self.add_segment(segment_pad.get(i));
                }
            },
            py::arg("pad"))
        .def_property_readonly("nsegment", &wrapped_type::nsegment)
        .def("segment", &wrapped_type::segment_at)
        .def_property_readonly("segments", &wrapped_type::segments)
        //
        ;

    return *this;
}

template <typename T>
WrapWorld<T> & WrapWorld<T>::wrap_bezier()
{
    namespace py = pybind11;

    // Bezier curves
    (*this)
        .def(
            "add_bezier",
            [](wrapped_type & self, bezier_type const & bezier)
            {
                self.add_bezier(bezier);
                return self.bezier_at(self.nbezier() - 1);
            },
            py::arg("b"))
        .def(
            "add_bezier",
            [](wrapped_type & self, point_type const & p0, point_type const & p1, point_type const & p2, point_type const & p3)
            {
                self.add_bezier(p0, p1, p2, p3);
                return self.bezier_at(self.nbezier() - 1);
            },
            py::arg("p0"),
            py::arg("p1"),
            py::arg("p2"),
            py::arg("p3"))
        .def(
            "add_beziers",
            [](wrapped_type & self, curve_pad_type const & curve_pad)
            {
                for (size_t i = 0; i < curve_pad.size(); ++i)
                {
                    self.add_bezier(curve_pad.get(i));
                }
            },
            py::arg("pad"))
        .def_property_readonly("nbezier", &wrapped_type::nbezier)
        .def(
            "bezier",
            [](wrapped_type & self, size_t i)
            {
                return self.bezier_at(i);
            })
        .def_property_readonly("curves", &wrapped_type::curves)
        //
        ;

    return *this;
}

template <typename T>
typename WrapWorld<T>::ring_list_type WrapWorld<T>::build_ring_list(std::vector<std::vector<std::vector<value_type>>> const & rings)
{
    uint8_t ndim = 0;
    for (auto const & ring : rings)
    {
        for (auto const & vertex : ring)
        {
            if (vertex.size() != 2 && vertex.size() != 3)
            {
                throw std::invalid_argument(
                    "World: add_polygon_rings vertices need 2 or 3 coordinates");
            }
            if (ndim == 0)
            {
                ndim = static_cast<uint8_t>(vertex.size());
            }
            else if (vertex.size() != ndim)
            {
                throw std::invalid_argument(
                    "World: add_polygon_rings needs the same number of "
                    "coordinates (2 or 3) on every vertex");
            }
        }
    }

    ring_list_type ring_list(ndim == 0 ? 2 : ndim);
    for (auto const & ring : rings)
    {
        ring_list.begin_ring();
        for (auto const & vertex : ring)
        {
            if (ndim == 3)
            {
                ring_list.add_vertex(vertex.at(0), vertex.at(1), vertex.at(2));
            }
            else
            {
                ring_list.add_vertex(vertex.at(0), vertex.at(1));
            }
        }
    }

    return ring_list;
}

template <typename T>
WrapWorld<T> & WrapWorld<T>::wrap_shape()
{
    namespace py = pybind11;

    (*this)
        .def(
            "add_triangle",
            [](wrapped_type & self, value_type x0, value_type y0, value_type x1, value_type y1, value_type x2, value_type y2)
            {
                return self.add_triangle(x0, y0, x1, y1, x2, y2);
            },
            py::arg("x0"),
            py::arg("y0"),
            py::arg("x1"),
            py::arg("y1"),
            py::arg("x2"),
            py::arg("y2"))
        .def(
            "add_line",
            [](wrapped_type & self, value_type x0, value_type y0, value_type x1, value_type y1)
            {
                return self.add_line(x0, y0, x1, y1);
            },
            py::arg("x0"),
            py::arg("y0"),
            py::arg("x1"),
            py::arg("y1"))
        .def(
            "add_rectangle",
            [](wrapped_type & self, value_type x_min, value_type y_min, value_type x_max, value_type y_max)
            {
                return self.add_rectangle(x_min, y_min, x_max, y_max);
            },
            py::arg("x_min"),
            py::arg("y_min"),
            py::arg("x_max"),
            py::arg("y_max"))
        .def(
            "add_square",
            [](wrapped_type & self, value_type x_min, value_type y_min, value_type size)
            {
                return self.add_square(x_min, y_min, size);
            },
            py::arg("x_min"),
            py::arg("y_min"),
            py::arg("size"))
        .def(
            "add_ellipse",
            [](wrapped_type & self, value_type cx, value_type cy, value_type rx, value_type ry)
            {
                return self.add_ellipse(cx, cy, rx, ry);
            },
            py::arg("cx"),
            py::arg("cy"),
            py::arg("rx"),
            py::arg("ry"))
        .def(
            "add_circle",
            [](wrapped_type & self, value_type cx, value_type cy, value_type r)
            {
                return self.add_circle(cx, cy, r);
            },
            py::arg("cx"),
            py::arg("cy"),
            py::arg("r"))
        .def(
            "add_bezier_shape",
            [](wrapped_type & self, point_type const & p0, point_type const & p1, point_type const & p2, point_type const & p3)
            {
                return self.add_bezier_shape(p0, p1, p2, p3);
            },
            py::arg("p0"),
            py::arg("p1"),
            py::arg("p2"),
            py::arg("p3"))
        .def(
            "add_bezier_shape",
            [](wrapped_type & self, bezier_type const & bezier)
            {
                return self.add_bezier_shape(bezier);
            },
            py::arg("b"))
        .def(
            "add_polyline",
            [](wrapped_type & self, std::vector<std::array<value_type, 2>> const & vertices)
            {
                return self.add_polyline(vertices);
            },
            py::arg("vertices"))
        .def(
            "add_polygon_rings",
            [](wrapped_type & self, std::vector<std::vector<std::vector<value_type>>> const & rings)
            {
                return self.add_polygon_rings(build_ring_list(rings));
            },
            py::arg("rings"))
        .def(
            "add_polygon",
            [](wrapped_type & self, std::vector<std::array<value_type, 2>> const & vertices)
            {
                return self.add_polygon(vertices);
            },
            py::arg("vertices"))
        .def(
            "add_path",
            [](wrapped_type & self, segment_pad_type const & segments, curve_pad_type const & curves)
            {
                return self.add_path(segments, curves);
            },
            py::arg("segments"),
            py::arg("curves"))
        //
        ;

    return *this;
}

void wrap_World(pybind11::module & mod)
{
    namespace py = pybind11;

    py::enum_<PointType>(mod, "PointType")
        .value("SEGMENT_P0", PointType::SEGMENT_P0)
        .value("SEGMENT_P1", PointType::SEGMENT_P1)
        .value("B3CURVE_P0", PointType::B3CURVE_P0)
        .value("B3CURVE_P1", PointType::B3CURVE_P1)
        .value("B3CURVE_P2", PointType::B3CURVE_P2)
        .value("B3CURVE_P3", PointType::B3CURVE_P3);

    py::enum_<StrokeStyle>(mod, "StrokeStyle")
        .value("SOLID", StrokeStyle::SOLID)
        .value("DASH", StrokeStyle::DASH)
        .value("DOT", StrokeStyle::DOT);

    WrapShapeStyle::commit(mod, "ShapeStyle", "How a shape is drawn: its stroke and its fill.");
    WrapShapePointRefPad::commit(mod, "ShapePointRefPad", "ShapePointRefPad");
    WrapWorld<float>::commit(mod, "WorldFp32", "WorldFp32");
    WrapWorld<double>::commit(mod, "WorldFp64", "WorldFp64");
}

} /* end namespace python */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
