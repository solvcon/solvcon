#pragma once

/*
 * Copyright (c) 2023, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Points and line segments and their containers in 2 and 3 dimensional
 * spaces.
 *
 * @ingroup group_geometry
 */

#include <solvcon/base.hpp>
#include <solvcon/buffer/buffer.hpp>

#include <cmath>
#include <limits>
#include <tuple>

// Declared, not defined: Point3d::asQPointF names the type only in a template
// default, so the core compiles without Qt and only the pilot instantiates it.
class QPointF;

namespace solvcon
{

/**
 * Axis enumeration for 3D space.
 *
 * @ingroup group_geometry
 */
enum class Axis : uint8_t
{
    X = 0,
    Y = 1,
    Z = 2
};

/**
 * Point in three-dimensional space.
 *
 * A pad of ndim 2 stores and reports z as zero, and a segment or point read
 * back from it carries that zero. 2-dimensional code is meant to ignore it, not
 * to work around it.
 *
 * @tparam T floating-point type
 *
 * @ingroup group_geometry
 */
template <typename T>
class Point3d
    : public NumberBase<int32_t, T>
{

public:

    static_assert(std::is_arithmetic_v<T>, "T in Point3d<T> must be arithmetic type");

    /**
     * Return the values of the point object.  Do not include the opening and
     * closing parentheses.  Example:
     *   p.value_string(): 0.1234, -2.421, 0
     *
     * @return String of the values separated by comma.
     */
    std::string value_string() const
    {
        return std::format("{}, {}, {}", this->x(), this->y(), this->z());
    }

    using value_type = T;

    Point3d(T x, T y)
        : Point3d(x, y, /*z*/ 0.0)
    {
    }

    Point3d(T x, T y, T z)
        : m_coord{x, y, z}
    {
    }

    Point3d() = default;
    Point3d(Point3d const &) = default;
    Point3d(Point3d &&) = default;
    Point3d & operator=(Point3d const &) = default;
    Point3d & operator=(Point3d &&) = default;
    ~Point3d() = default;

    value_type x() const { return m_coord[0]; }
    value_type & x() { return m_coord[0]; }
    void set_x(value_type v) { x() = v; }

    value_type y() const { return m_coord[1]; }
    value_type & y() { return m_coord[1]; }
    void set_y(value_type v) { y() = v; }

    value_type z() const { return m_coord[2]; }
    value_type & z() { return m_coord[2]; }
    void set_z(value_type v) { z() = v; }

    /// Return (x, y) as a Qt point, dropping z. Include <QPointF> to call it.
    template <typename Q = QPointF>
    Q asQPointF() const { return Q(x(), y()); }

    T operator[](size_t i) const { return m_coord[i]; }
    T & operator[](size_t i) { return m_coord[i]; }

    T at(size_t i) const
    {
        check_size(i, 3);
        return m_coord[i];
    }
    T & at(size_t i)
    {
        check_size(i, 3);
        return m_coord[i];
    }

    size_t size() const { return 3; }

    void fill(T v) { m_coord[0] = m_coord[1] = m_coord[2] = v; }

    bool operator==(Point3d const & rhs) const
    {
        return m_coord[0] == rhs.m_coord[0] && m_coord[1] == rhs.m_coord[1] && m_coord[2] == rhs.m_coord[2];
    }

    bool operator!=(Point3d const & rhs) const
    {
        return m_coord[0] != rhs.m_coord[0] || m_coord[1] != rhs.m_coord[1] || m_coord[2] != rhs.m_coord[2];
    }

    Point3d & operator+=(Point3d const & o)
    {
        m_coord[0] += o.m_coord[0];
        m_coord[1] += o.m_coord[1];
        m_coord[2] += o.m_coord[2];
        return *this;
    }

    Point3d & operator-=(Point3d const & o)
    {
        m_coord[0] -= o.m_coord[0];
        m_coord[1] -= o.m_coord[1];
        m_coord[2] -= o.m_coord[2];
        return *this;
    }

    Point3d & operator+=(value_type v)
    {
        m_coord[0] += v;
        m_coord[1] += v;
        m_coord[2] += v;
        return *this;
    }

    Point3d & operator-=(value_type v)
    {
        m_coord[0] -= v;
        m_coord[1] -= v;
        m_coord[2] -= v;
        return *this;
    }

    Point3d & operator*=(value_type v)
    {
        m_coord[0] *= v;
        m_coord[1] *= v;
        m_coord[2] *= v;
        return *this;
    }

    Point3d & operator/=(value_type v)
    {
        m_coord[0] /= v;
        m_coord[1] /= v;
        m_coord[2] /= v;
        return *this;
    }

    value_type calc_length2() const { return m_coord[0] * m_coord[0] + m_coord[1] * m_coord[1] + m_coord[2] * m_coord[2]; }
    value_type calc_length() const { return std::sqrt(calc_length2()); }

    /**
     * Mirror the point with respect to the X axis.
     * This negates Y and Z coordinates, keeping X unchanged.
     */
    void mirror_x()
    {
        m_coord[1] = -m_coord[1];
        m_coord[2] = -m_coord[2];
    }

    /**
     * Mirror the point with respect to the Y axis.
     * This negates X and Z coordinates, keeping Y unchanged.
     */
    void mirror_y()
    {
        m_coord[0] = -m_coord[0];
        m_coord[2] = -m_coord[2];
    }

    /**
     * Mirror the point with respect to the Z axis.
     * This negates X and Y coordinates, keeping Z unchanged.
     */
    void mirror_z()
    {
        m_coord[0] = -m_coord[0];
        m_coord[1] = -m_coord[1];
    }

    /**
     * Mirror the point with respect to the specified axis.
     *
     * @param axis The axis to mirror with respect to (X, Y, or Z)
     * @throw std::invalid_argument if an invalid axis is provided
     */
    void mirror(Axis axis)
    {
        switch (axis)
        {
        case Axis::X: mirror_x(); break;
        case Axis::Y: mirror_y(); break;
        case Axis::Z: mirror_z(); break;
        default: throw std::invalid_argument("Point3d::mirror: invalid axis"); break;
        }
    }

private:

    void check_size(size_t i, size_t s) const
    {
        if (i >= s)
        {
            throw std::out_of_range(std::format("Point3d: i {} >= size {}", i, s));
        }
    }

    T m_coord[3]; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

}; /* end class Point3d */

template <typename T>
Point3d<T> operator+(Point3d<T> const & lhs, const Point3d<T> & rhs)
{
    Point3d<T> res = lhs;
    res += rhs;
    return res;
}

template <typename T>
Point3d<T> operator-(Point3d<T> const & lhs, const Point3d<T> & rhs)
{
    Point3d<T> res = lhs;
    res -= rhs;
    return res;
}

template <typename T>
Point3d<T> operator*(Point3d<T> const & lhs, typename Point3d<T>::value_type rhs)
{
    Point3d<T> res = lhs;
    res *= rhs;
    return res;
}

template <typename T>
Point3d<T> operator/(Point3d<T> const & lhs, typename Point3d<T>::value_type rhs)
{
    Point3d<T> res = lhs;
    res /= rhs;
    return res;
}

using Point3dFp32 = Point3d<float>;
using Point3dFp64 = Point3d<double>;

/**
 * Container of points in two- or three-dimensional space.
 *
 * Coordinates are stored as separate per-axis arrays (x, y, and, for
 * three dimensions, z), so the layout is structure-of-arrays. The
 * dimensionality (2 or 3) is fixed at construction and cannot change.
 *
 * A pad of ndim 2 stores and reports z as zero, and a segment or point read
 * back from it carries that zero. 2-dimensional code is meant to ignore it, not
 * to work around it.
 *
 * @tparam T floating-point type
 *
 * @ingroup group_geometry
 */
template <typename T>
class PointPad
    : public NumberBase<int32_t, T>
    , public std::enable_shared_from_this<PointPad<T>>
{

private:

    struct ctor_passkey
    {
    }; /* end struct ctor_passkey */

public:

    using real_type = T;
    using value_type = T;
    using point_type = Point3d<T>;
    using size_type = std::size_t;

    template <typename... Args>
    static std::shared_ptr<PointPad<T>> construct(Args &&... args)
    {
        return std::make_shared<PointPad<T>>(std::forward<Args>(args)..., ctor_passkey());
    }

    PointPad(uint8_t ndim, ctor_passkey const &)
        : m_ndim(ndim)
        , m_alignment(0)
    {
        if (ndim > 3)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} > 3", static_cast<int>(ndim)));
        }
        else if (ndim < 2)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} < 2", static_cast<int>(ndim)));
        }
    }

    PointPad(uint8_t ndim, size_t nelem, ctor_passkey const &)
        : m_ndim(ndim)
        , m_alignment(0)
        , m_x(nelem, 0)
        , m_y(nelem, 0)
        , m_z(0, 0)
    {
        if (ndim == 3)
        {
            m_z.expand(nelem);
        }
        else if (ndim > 3)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} > 3", static_cast<int>(ndim)));
        }
        else if (ndim < 2)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} < 2", static_cast<int>(ndim)));
        }
    }

    PointPad(uint8_t ndim, size_t nelem, size_type alignment, ctor_passkey const &)
        : m_ndim(ndim)
        , m_alignment(validate_alignment(alignment, "PointPad::PointPad"))
        , m_x(nelem, m_alignment)
        , m_y(nelem, m_alignment)
        , m_z(0, m_alignment)
    {
        if (ndim == 3)
        {
            m_z.expand(nelem);
        }
        else if (ndim > 3)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} > 3", static_cast<int>(ndim)));
        }
        else if (ndim < 2)
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: ndim = {} < 2", static_cast<int>(ndim)));
        }
    }

    // Always clone the input arrays
    PointPad(SimpleArray<T> const & x, SimpleArray<T> const & y, ctor_passkey const &)
        : m_ndim(2)
        , m_alignment(0)
        , m_x(x, 0)
        , m_y(y, 0)
        , m_z(0, 0)
    {
        if (x.size() != y.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} are not the same", x.size(), y.size()));
        }
    }

    PointPad(SimpleArray<T> const & x, SimpleArray<T> const & y, size_type alignment, ctor_passkey const &)
        : m_ndim(2)
        , m_alignment(validate_alignment(alignment, "PointPad::PointPad"))
        , m_x(x, m_alignment)
        , m_y(y, m_alignment)
        , m_z(0, m_alignment)
    {
        if (x.size() != y.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} are not the same", x.size(), y.size()));
        }
    }

    // Always clone the input arrays
    PointPad(SimpleArray<T> const & x, SimpleArray<T> const & y, SimpleArray<T> const & z, ctor_passkey const &)
        : m_ndim(3)
        , m_alignment(0)
        , m_x(x, 0)
        , m_y(y, 0)
        , m_z(z, 0)
    {
        if (x.size() != y.size() || x.size() != z.size() || y.size() != z.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} z.size() {} are not the same",
                            x.size(),
                            y.size(),
                            z.size()));
        }
    }

    PointPad(SimpleArray<T> const & x, SimpleArray<T> const & y, SimpleArray<T> const & z, size_type alignment, ctor_passkey const &)
        : m_ndim(3)
        , m_alignment(validate_alignment(alignment, "PointPad::PointPad"))
        , m_x(x, m_alignment)
        , m_y(y, m_alignment)
        , m_z(z, m_alignment)
    {
        if (x.size() != y.size() || x.size() != z.size() || y.size() != z.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} z.size() {} are not the same",
                            x.size(),
                            y.size(),
                            z.size()));
        }
    }

    PointPad(SimpleArray<T> & x, SimpleArray<T> & y, bool clone, ctor_passkey const &)
        : m_ndim(2)
        , m_alignment(0)
        , m_x(x, clone, 0)
        , m_y(y, clone, 0)
        , m_z(0, 0)
    {
        if (x.size() != y.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} are not the same", x.size(), y.size()));
        }
    }

    PointPad(SimpleArray<T> & x, SimpleArray<T> & y, bool clone, size_type alignment, ctor_passkey const &)
        : m_ndim(2)
        , m_alignment(validate_alignment(alignment, "PointPad::PointPad"))
        , m_x(x, clone, m_alignment)
        , m_y(y, clone, m_alignment)
        , m_z(0, m_alignment)
    {
        if (x.size() != y.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} are not the same", x.size(), y.size()));
        }
    }

    PointPad(SimpleArray<T> & x, SimpleArray<T> & y, SimpleArray<T> & z, bool clone, ctor_passkey const &)
        : m_ndim(3)
        , m_alignment(0)
        , m_x(x, clone, 0)
        , m_y(y, clone, 0)
        , m_z(z, clone, 0)
    {
        if (x.size() != y.size() || x.size() != z.size() || y.size() != z.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} z.size() {} are not the same",
                            x.size(),
                            y.size(),
                            z.size()));
        }
    }

    PointPad(SimpleArray<T> & x, SimpleArray<T> & y, SimpleArray<T> & z, bool clone, size_type alignment, ctor_passkey const &)
        : m_ndim(3)
        , m_alignment(validate_alignment(alignment, "PointPad::PointPad"))
        , m_x(x, clone, m_alignment)
        , m_y(y, clone, m_alignment)
        , m_z(z, clone, m_alignment)
    {
        if (x.size() != y.size() || x.size() != z.size() || y.size() != z.size())
        {
            throw std::invalid_argument(
                std::format("PointPad::PointPad: x.size() {} y.size() {} z.size() {} are not the same",
                            x.size(),
                            y.size(),
                            z.size()));
        }
    }

    PointPad() = delete;
    PointPad(PointPad const &) = delete;
    PointPad(PointPad &&) = delete;
    PointPad & operator=(PointPad const &) = delete;
    PointPad & operator=(PointPad &&) = delete;

    ~PointPad() = default;

    void append(point_type const & point)
    {
        m_x.push_back(point.x());
        m_y.push_back(point.y());
        if (m_ndim == 3)
        {
            m_z.push_back(point.z());
        }
    }

    void append(T x, T y)
    {
        if (m_ndim != 2)
        {
            throw std::out_of_range(std::format("PointPad::append: ndim must be 2 but is {}", static_cast<int>(m_ndim)));
        }
        m_x.push_back(x);
        m_y.push_back(y);
    }

    void append(T x, T y, T z)
    {
        if (m_ndim != 3)
        {
            throw std::out_of_range(std::format("PointPad::append: ndim must be 3 but is {}", static_cast<int>(m_ndim)));
        }
        m_x.push_back(x);
        m_y.push_back(y);
        m_z.push_back(z);
    }

    void append(SimpleArray<T> const & x, SimpleArray<T> const & y);
    void append(SimpleArray<T> const & x, SimpleArray<T> const & y, SimpleArray<T> const & z);

    /// Remove the last point. @throw std::out_of_range if the pad is empty.
    void pop_back()
    {
        if (size() == 0)
        {
            throw std::out_of_range("PointPad::pop_back: pad is empty");
        }
        m_x.pop_back();
        m_y.pop_back();
        if (m_ndim == 3)
        {
            m_z.pop_back();
        }
    }

    // Do not implement setter of m_ndim. It should not be changed after construction.
    uint8_t ndim() const { return m_ndim; }

    size_type alignment() const { return m_alignment; }

    size_t size() const { return m_x.size(); }

    SimpleArray<T> pack_array() const
    {
        using shape_type = typename SimpleArray<T>::shape_type;
        SimpleArray<T> ret(
            shape_type{static_cast<ssize_t>(m_x.size()), m_ndim},
            m_alignment,
            with_alignment_t{});
        if (m_ndim == 3)
        {
            for (size_t i = 0; i < m_x.size(); ++i)
            {
                ret(i, 0) = m_x[i];
                ret(i, 1) = m_y[i];
                ret(i, 2) = m_z[i];
            }
        }
        else
        {
            for (size_t i = 0; i < m_x.size(); ++i)
            {
                ret(i, 0) = m_x[i];
                ret(i, 1) = m_y[i];
            }
        }
        return ret;
    }

    void expand(size_t length)
    {
        m_x.expand(length);
        m_y.expand(length);
        if (m_ndim == 3)
        {
            m_z.expand(length);
        }
    }

    real_type x_at(size_t i) const { return m_x.at(i); }
    real_type y_at(size_t i) const { return m_y.at(i); }
    real_type z_at(size_t i) const { return m_z.at(i); }
    real_type & x_at(size_t i) { return m_x.at(i); }
    real_type & y_at(size_t i) { return m_y.at(i); }
    real_type & z_at(size_t i) { return m_z.at(i); }

    real_type x(size_t i) const { return m_x[i]; }
    real_type y(size_t i) const { return m_y[i]; }
    real_type z(size_t i) const { return m_z[i]; }
    real_type & x(size_t i) { return m_x[i]; }
    real_type & y(size_t i) { return m_y[i]; }
    real_type & z(size_t i) { return m_z[i]; }

    SimpleArray<value_type> x() { return m_x.as_array(); }
    SimpleArray<value_type> y() { return m_y.as_array(); }
    SimpleArray<value_type> z() { return m_z.as_array(); }

    point_type get_at(size_t i) const
    {
        if (m_ndim == 3)
        {
            return point_type(m_x.at(i), m_y.at(i), m_z.at(i));
        }
        else
        {
            return point_type(m_x.at(i), m_y.at(i), 0.0);
        }
    }
    void set_at(size_t i, point_type const & v)
    {
        m_x.at(i) = v.x();
        m_y.at(i) = v.y();
        if (m_ndim == 3)
        {
            m_z.at(i) = v.z();
        }
    }
    void set_at(size_t i, value_type x, value_type y)
    {
        m_x.at(i) = x;
        m_y.at(i) = y;
    }
    void set_at(size_t i, value_type x, value_type y, value_type z)
    {
        m_x.at(i) = x;
        m_y.at(i) = y;
        if (m_ndim == 3)
        {
            m_z.at(i) = z;
        }
    }

    point_type get(size_t i) const
    {
        if (m_ndim == 3)
        {
            return point_type(m_x[i], m_y[i], m_z[i]);
        }
        else
        {
            return point_type(m_x[i], m_y[i], 0.0);
        }
    }
    void set(size_t i, point_type const & v)
    {
        m_x[i] = v.x();
        m_y[i] = v.y();
        if (m_ndim == 3)
        {
            m_z[i] = v.z();
        }
    }
    void set(size_t i, value_type x, value_type y)
    {
        m_x[i] = x;
        m_y[i] = y;
    }
    void set(size_t i, value_type x, value_type y, value_type z)
    {
        m_x[i] = x;
        m_y[i] = y;
        if (m_ndim == 3)
        {
            m_z[i] = z;
        }
    }

    void mirror_x()
    {
        for (size_t i = 0; i < m_y.size(); ++i)
        {
            m_y[i] = -m_y[i];
        }
        if (m_ndim == 3)
        {
            for (size_t i = 0; i < m_z.size(); ++i)
            {
                m_z[i] = -m_z[i];
            }
        }
    }

    void mirror_y()
    {
        for (size_t i = 0; i < m_x.size(); ++i)
        {
            m_x[i] = -m_x[i];
        }
        if (m_ndim == 3)
        {
            for (size_t i = 0; i < m_z.size(); ++i)
            {
                m_z[i] = -m_z[i];
            }
        }
    }

    void mirror_z()
    {
        if (m_ndim != 3)
        {
            throw std::out_of_range(std::format("PointPad::mirror_z: ndim must be 3 but is {}", static_cast<int>(m_ndim)));
        }
        for (size_t i = 0; i < m_x.size(); ++i)
        {
            m_x[i] = -m_x[i];
        }
        for (size_t i = 0; i < m_y.size(); ++i)
        {
            m_y[i] = -m_y[i];
        }
    }

    void mirror(Axis axis)
    {
        switch (axis)
        {
        case Axis::X: mirror_x(); break;
        case Axis::Y: mirror_y(); break;
        case Axis::Z: mirror_z(); break;
        default: throw std::invalid_argument("PointPad::mirror: invalid axis"); break;
        }
    }

    /**
     * Squared circumradius and circumcenter (x, y, z) of the triangle through
     * the points ia, ib, and ic. The center lies in the plane of the
     * triangle. For a 2D pad, z is zero. The computation is relative to the
     * first point to keep precision for points far from the origin.
     */
    std::tuple<value_type, value_type, value_type, value_type> circumcircle(size_t ia, size_t ib, size_t ic) const
    {
        size_t const n = m_x.size();
        if (ia >= n || ib >= n || ic >= n)
        {
            throw std::out_of_range(std::format("PointPad::circumcircle: index ({}, {}, {}) out of range of {}", ia, ib, ic, n));
        }
        value_type const bx = m_x[ib] - m_x[ia];
        value_type const by = m_y[ib] - m_y[ia];
        value_type const cx = m_x[ic] - m_x[ia];
        value_type const cy = m_y[ic] - m_y[ia];
        if (m_ndim == 3)
        {
            value_type const bz = m_z[ib] - m_z[ia];
            value_type const cz = m_z[ic] - m_z[ia];
            // The normal of the triangle plane.
            value_type const nx = by * cz - bz * cy;
            value_type const ny = bz * cx - bx * cz;
            value_type const nz = bx * cy - by * cx;
            value_type const nn = nx * nx + ny * ny + nz * nz;
            if (nn == 0)
            {
                throw std::invalid_argument("PointPad::circumcircle: the points are collinear or duplicated");
            }
            value_type const b2 = bx * bx + by * by + bz * bz;
            value_type const c2 = cx * cx + cy * cy + cz * cz;
            // u = (c2 * (n x b) + b2 * (c x n)) / (2 * nn)
            value_type const ux = (c2 * (ny * bz - nz * by) + b2 * (cy * nz - cz * ny)) / (2 * nn);
            value_type const uy = (c2 * (nz * bx - nx * bz) + b2 * (cz * nx - cx * nz)) / (2 * nn);
            value_type const uz = (c2 * (nx * by - ny * bx) + b2 * (cx * ny - cy * nx)) / (2 * nn);
            return {ux * ux + uy * uy + uz * uz, m_x[ia] + ux, m_y[ia] + uy, m_z[ia] + uz};
        }
        value_type const dd = 2 * (bx * cy - by * cx);
        if (dd == 0)
        {
            throw std::invalid_argument("PointPad::circumcircle: the points are collinear or duplicated");
        }
        value_type const b2 = bx * bx + by * by;
        value_type const c2 = cx * cx + cy * cy;
        value_type const ux = (cy * b2 - by * c2) / dd;
        value_type const uy = (bx * c2 - cx * b2) / dd;
        return {ux * ux + uy * uy, m_x[ia] + ux, m_y[ia] + uy, value_type(0)};
    }

private:

    static size_type validate_batch(SimpleArray<T> const & a, SimpleArray<T> const & b);

    uint8_t m_ndim;
    size_type m_alignment;
    SimpleCollector<value_type> m_x;
    SimpleCollector<value_type> m_y;
    // For 2D point pads, m_z should remain unused and empty.
    SimpleCollector<value_type> m_z;

}; /* end class PointPad */

/// Check that the two arrays are 1D with the same length, and return the length.
template <typename T>
typename PointPad<T>::size_type PointPad<T>::validate_batch(SimpleArray<T> const & a, SimpleArray<T> const & b)
{
    if (a.ndim() != 1 || b.ndim() != 1)
    {
        throw std::invalid_argument(std::format("PointPad::append: arrays must be 1D but are {}D and {}D", a.ndim(), b.ndim()));
    }
    if (a.size() != b.size())
    {
        throw std::invalid_argument(std::format("PointPad::append: array sizes {} and {} are not the same", a.size(), b.size()));
    }
    return a.size();
}

/**
 * Append all the points of the 1D arrays x and y to a 2D pad. The arrays may
 * be strided views, such as a column of a 2D array.
 */
template <typename T>
void PointPad<T>::append(SimpleArray<T> const & x, SimpleArray<T> const & y)
{
    if (m_ndim != 2)
    {
        throw std::out_of_range(std::format("PointPad::append: ndim must be 2 but is {}", static_cast<int>(m_ndim)));
    }
    size_type const n = validate_batch(x, y);
    m_x.reserve(m_x.size() + n);
    m_y.reserve(m_y.size() + n);
    for (size_type i = 0; i < n; ++i)
    {
        m_x.push_back(x(i));
        m_y.push_back(y(i));
    }
}

/// Append all the points of the 1D arrays x, y and z to a 3D pad.
template <typename T>
void PointPad<T>::append(SimpleArray<T> const & x, SimpleArray<T> const & y, SimpleArray<T> const & z)
{
    if (m_ndim != 3)
    {
        throw std::out_of_range(std::format("PointPad::append: ndim must be 3 but is {}", static_cast<int>(m_ndim)));
    }
    size_type const n = validate_batch(x, y);
    validate_batch(x, z);
    m_x.reserve(m_x.size() + n);
    m_y.reserve(m_y.size() + n);
    m_z.reserve(m_z.size() + n);
    for (size_type i = 0; i < n; ++i)
    {
        m_x.push_back(x(i));
        m_y.push_back(y(i));
        m_z.push_back(z(i));
    }
}

using PointPadFp32 = PointPad<float>;
using PointPadFp64 = PointPad<double>;

/**
 * A polygon's rings (one outer boundary plus zero or more holes), stored as
 * one flat PointPad-backed vertex buffer with a per-ring [offset, size)
 * index. Avoids the per-ring heap allocation of a vector of vectors. Every
 * ring in one RingList shares the same ndim, decided at construction.
 *
 * @ingroup group_geometry
 */
template <typename T>
class RingList
{

public:

    using point_type = Point3d<T>;
    using point_pad_type = PointPad<T>;

    explicit RingList(uint8_t ndim)
        : m_points(point_pad_type::construct(ndim))
    {
    }

    RingList() = delete;
    RingList(RingList const &) = delete;
    RingList(RingList &&) = default;
    RingList & operator=(RingList const &) = delete;
    RingList & operator=(RingList &&) = default;
    ~RingList() = default;

    /// Start a new ring; must be followed by add_vertex() calls.
    void begin_ring()
    {
        m_ring_offset.push_back(m_points->size());
        m_ring_size.push_back(0);
    }

    void add_vertex(T x, T y)
    {
        check_ring_open("add_vertex");
        m_points->append(x, y);
        ++m_ring_size.back();
    }

    void add_vertex(T x, T y, T z)
    {
        check_ring_open("add_vertex");
        m_points->append(x, y, z);
        ++m_ring_size.back();
    }

    uint8_t ndim() const { return m_points->ndim(); }

    size_t nring() const { return m_ring_offset.size(); }

    size_t ring_size(size_t r) const
    {
        if (r >= m_ring_size.size())
        {
            throw std::out_of_range(
                std::format("RingList::ring_size: ring {} >= nring {}", r, m_ring_size.size()));
        }
        return m_ring_size[r];
    }

    point_type vertex(size_t r, size_t i) const
    {
        if (r >= m_ring_offset.size())
        {
            throw std::out_of_range(
                std::format("RingList::vertex: ring {} >= nring {}", r, m_ring_offset.size()));
        }
        if (i >= m_ring_size[r])
        {
            throw std::out_of_range(
                std::format("RingList::vertex: index {} >= ring_size {}", i, m_ring_size[r]));
        }
        return m_points->get(m_ring_offset[r] + i);
    }

    /// Result of signed_area(): the area itself, and a scale to compare it
    /// against when judging whether it is degenerate (near zero relative
    /// to the ring's own coordinate magnitude, not to an absolute bound).
    struct SignedArea
    {
        T value; ///< Shoelace signed area: positive CCW, negative CW.
        T scale; ///< Sum of |shoelace term| magnitudes.
    }; /* end struct SignedArea */

    /**
     * Signed area of ring `r` via the shoelace formula, using only x and y
     * (matches PolygonPad::compute_signed_area()). Positive means
     * counter-clockwise, negative clockwise; meaningful for a 3D ring only
     * when it is planar and aligned with the XY plane.
     */
    SignedArea signed_area(size_t r) const
    {
        size_t const n = ring_size(r);
        T area = 0;
        T scale = 0;
        point_type prev = vertex(r, 0);
        for (size_t i = 1; i <= n; ++i)
        {
            point_type const next = vertex(r, i % n);
            T const term = prev.x() * next.y() - next.x() * prev.y();
            area += term;
            scale += std::abs(term);
            prev = next;
        }
        return {area / 2, scale / 2};
    }

private:

    void check_ring_open(char const * caller) const
    {
        if (m_ring_offset.empty())
        {
            throw std::out_of_range(
                std::format("RingList::{}: no ring started; call begin_ring() first", caller));
        }
    }

    std::shared_ptr<point_pad_type> m_points;
    SimpleCollector<size_t> m_ring_offset;
    SimpleCollector<size_t> m_ring_size;

}; /* end class RingList */

using RingListFp32 = RingList<float>;
using RingListFp64 = RingList<double>;

namespace detail
{

template <typename T>
struct Segment3dNamed
{
    T x0, x1, y0, y1, z0, z1;
}; /* end struct Segment3dNamed */

template <typename T>
union Segment3dData
{
    T v[6]; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    Segment3dNamed<T> f;
}; /* end union Segment3dData */

} /* end namespace detail */

/**
 * Segment in three-dimensional space.
 *
 * A pad of ndim 2 stores and reports z as zero, and a segment or point read
 * back from it carries that zero. 2-dimensional code is meant to ignore it, not
 * to work around it.
 *
 * @tparam T floating-point type
 *
 * @ingroup group_geometry
 */
template <typename T>
class Segment3d
    : public NumberBase<int32_t, T>
{

public:

    static_assert(std::is_arithmetic_v<T>, "T in Segment3d<T> must be arithmetic type");

    using point_type = Point3d<T>;
    using value_type = typename point_type::value_type;

    Segment3d(point_type const & p0, point_type const & p1)
        : m_data{{p0.x(), p1.x(), p0.y(), p1.y(), p0.z(), p1.z()}}
    {
    }

    Segment3d(T x0, T y0, T x1, T y1)
        : m_data{{x0, x1, y0, y1, /*z0*/ 0.0, /*z1*/ 0.0}}
    {
    }

    Segment3d(T x0, T y0, T z0, T x1, T y1, T z1)
        : m_data{{x0, x1, y0, y1, z0, z1}}
    {
    }

    Segment3d() = default;
    Segment3d(Segment3d const &) = default;
    Segment3d & operator=(Segment3d const &) = default;
    Segment3d(Segment3d &&) = default;
    Segment3d & operator=(Segment3d &&) = default;
    ~Segment3d() = default;

    point_type p0() const { return point_type(m_data.f.x0, m_data.f.y0, m_data.f.z0); }
    void set_p0(point_type const & p)
    {
        m_data.f.x0 = p.x();
        m_data.f.y0 = p.y();
        m_data.f.z0 = p.z();
    }
    point_type p1() const { return point_type(m_data.f.x1, m_data.f.y1, m_data.f.z1); }
    void set_p1(point_type const & p)
    {
        m_data.f.x1 = p.x();
        m_data.f.y1 = p.y();
        m_data.f.z1 = p.z();
    }

    value_type x0() const { return m_data.f.x0; }
    value_type & x0() { return m_data.f.x0; }
    void set_x0(value_type v) { m_data.f.x0 = v; }

    value_type y0() const { return m_data.f.y0; }
    value_type & y0() { return m_data.f.y0; }
    void set_y0(value_type v) { m_data.f.y0 = v; }

    value_type z0() const { return m_data.f.z0; }
    value_type & z0() { return m_data.f.z0; }
    void set_z0(value_type v) { m_data.f.z0 = v; }

    value_type x1() const { return m_data.f.x1; }
    value_type & x1() { return m_data.f.x1; }
    void set_x1(value_type v) { m_data.f.x1 = v; }

    value_type y1() const { return m_data.f.y1; }
    value_type & y1() { return m_data.f.y1; }
    void set_y1(value_type v) { m_data.f.y1 = v; }

    value_type z1() const { return m_data.f.z1; }
    value_type & z1() { return m_data.f.z1; }
    void set_z1(value_type v) { m_data.f.z1 = v; }

    point_type operator[](size_t i) const { return point_type(m_data.v[i], m_data.v[i + 2], m_data.v[i + 4]); }

    bool operator==(Segment3d const & other) const
    {
        return m_data.v[0] == other.m_data.v[0] &&
               m_data.v[1] == other.m_data.v[1] &&
               m_data.v[2] == other.m_data.v[2] &&
               m_data.v[3] == other.m_data.v[3] &&
               m_data.v[4] == other.m_data.v[4] &&
               m_data.v[5] == other.m_data.v[5];
    }

    bool operator!=(Segment3d const & other) const
    {
        return m_data.v[0] != other.m_data.v[0] ||
               m_data.v[1] != other.m_data.v[1] ||
               m_data.v[2] != other.m_data.v[2] ||
               m_data.v[3] != other.m_data.v[3] ||
               m_data.v[4] != other.m_data.v[4] ||
               m_data.v[5] != other.m_data.v[5];
    }

    point_type at(size_t i) const
    {
        check_size(i, 2);
        return (*this)[i];
    }

    size_t size() const { return 2; }

    value_type calc_length2() const;
    value_type calc_length() const { return std::sqrt(calc_length2()); }

    /**
     * The unit vector from p0 to p1 for every non-zero segment, and the
     * zero vector for a zero-length segment, without a branch that would
     * diverge under SIMD or SIMT execution. Scaling by the largest
     * coordinate difference first keeps the result a unit vector at any
     * coordinate magnitude, from the subnormal range up to where the
     * squared length would overflow.
     */
    point_type direction() const;

    /**
     * The unit normal perpendicular to both the segment and the reference
     * axis: the direction crossed with the reference, normalized, so the
     * normal, the direction, and the reference form a right-handed frame
     * and the normal points outward on a counterclockwise polygon. With
     * the default z reference a plane segment gets the direction turned a
     * quarter turn clockwise. A segment parallel to the reference axis has
     * no such normal and throws.
     */
    point_type normal_by_axis(Axis axis = Axis::Z) const;

    /**
     * The signed perpendicular distance from the line to the point,
     * positive on the side the axis-referenced normal points to, the right
     * of the direction. Normalizing the direction instead of dividing a
     * slope keeps every segment with a length finite, vertical and
     * horizontal alike.
     */
    value_type offset_by_axis(point_type const & p, Axis axis = Axis::Z) const
    {
        point_type const nml = normal_by_axis(axis);
        return (p.x() - m_data.f.x0) * nml.x() + (p.y() - m_data.f.y0) * nml.y() + (p.z() - m_data.f.z0) * nml.z();
    }

    /**
     * The point on the segment's line where the named axis reaches the
     * value. Throws when the direction has no component along that axis,
     * since the line then reaches the value nowhere or everywhere.
     */
    point_type point_along_axis(value_type value, Axis axis = Axis::Z) const;

    void mirror_x()
    {
        m_data.f.y0 = -m_data.f.y0;
        m_data.f.y1 = -m_data.f.y1;
        m_data.f.z0 = -m_data.f.z0;
        m_data.f.z1 = -m_data.f.z1;
    }

    void mirror_y()
    {
        m_data.f.x0 = -m_data.f.x0;
        m_data.f.x1 = -m_data.f.x1;
        m_data.f.z0 = -m_data.f.z0;
        m_data.f.z1 = -m_data.f.z1;
    }

    void mirror_z()
    {
        m_data.f.x0 = -m_data.f.x0;
        m_data.f.x1 = -m_data.f.x1;
        m_data.f.y0 = -m_data.f.y0;
        m_data.f.y1 = -m_data.f.y1;
    }

    void mirror(Axis axis)
    {
        switch (axis)
        {
        case Axis::X: mirror_x(); break;
        case Axis::Y: mirror_y(); break;
        case Axis::Z: mirror_z(); break;
        default: throw std::invalid_argument("Segment3d::mirror: invalid axis"); break;
        }
    }

private:

    void check_size(size_t i, size_t s) const
    {
        if (i >= s)
        {
            throw std::out_of_range(std::format("Segment3d: i {} >= size {}", i, s));
        }
    }

    detail::Segment3dData<T> m_data;

}; /* end class Segment3d */

template <typename T>
typename Segment3d<T>::value_type Segment3d<T>::calc_length2() const
{
    value_type const dx = m_data.f.x1 - m_data.f.x0;
    value_type const dy = m_data.f.y1 - m_data.f.y0;
    value_type const dz = m_data.f.z1 - m_data.f.z0;
    return dx * dx + dy * dy + dz * dz;
}

template <typename T>
typename Segment3d<T>::point_type Segment3d<T>::direction() const
{
    value_type const tiny = std::numeric_limits<value_type>::min();
    value_type const dx = m_data.f.x1 - m_data.f.x0;
    value_type const dy = m_data.f.y1 - m_data.f.y0;
    value_type const dz = m_data.f.z1 - m_data.f.z0;
    // Scaling by the largest difference bounds the squared sum away from
    // overflow and underflow at any coordinate magnitude; the smallest
    // normal keeps the divisor non-zero and perturbs no physical length.
    value_type const amax = std::max(std::abs(dx), std::max(std::abs(dy), std::abs(dz)));
    value_type const scale = 1 / (amax + tiny);
    value_type const ux = dx * scale;
    value_type const uy = dy * scale;
    value_type const uz = dz * scale;
    // The scaled length sits far above the regularizer for every non-zero
    // segment, so the factor is 1 / len there and exactly 0 at zero length.
    value_type const len = std::sqrt(ux * ux + uy * uy + uz * uz);
    value_type const fac = len / (len * len + tiny);
    return point_type(ux * fac, uy * fac, uz * fac);
}

template <typename T>
typename Segment3d<T>::point_type Segment3d<T>::normal_by_axis(Axis axis) const
{
    point_type const dir = direction();
    value_type nx;
    value_type ny;
    value_type nz;
    switch (axis)
    {
    case Axis::X:
        nx = 0;
        ny = dir.z();
        nz = -dir.y();
        break;
    case Axis::Y:
        nx = -dir.z();
        ny = 0;
        nz = dir.x();
        break;
    case Axis::Z:
        nx = dir.y();
        ny = -dir.x();
        nz = 0;
        break;
    default: throw std::invalid_argument("Segment3d::normal_by_axis: invalid axis");
    }

    value_type const len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len == 0)
    {
        throw std::invalid_argument("Segment3d::normal_by_axis: segment is parallel to the reference axis");
    }
    return point_type(nx / len, ny / len, nz / len);
}

template <typename T>
typename Segment3d<T>::point_type Segment3d<T>::point_along_axis(value_type value, Axis axis) const
{
    // The raw differences walk the same line as the unit direction with
    // two fewer roundings, so an exactly representable crossing stays
    // exact, and a component keeps its sign bit even where normalizing
    // would flush it to zero.
    value_type const dx = m_data.f.x1 - m_data.f.x0;
    value_type const dy = m_data.f.y1 - m_data.f.y0;
    value_type const dz = m_data.f.z1 - m_data.f.z0;
    value_type origin;
    value_type along;
    switch (axis)
    {
    case Axis::X:
        origin = m_data.f.x0;
        along = dx;
        break;
    case Axis::Y:
        origin = m_data.f.y0;
        along = dy;
        break;
    case Axis::Z:
        origin = m_data.f.z0;
        along = dz;
        break;
    default: throw std::invalid_argument("Segment3d::point_along_axis: invalid axis");
    }
    if (along == 0)
    {
        throw std::invalid_argument("Segment3d::point_along_axis: the direction has no component along the axis");
    }
    value_type const t = (value - origin) / along;
    return point_type(m_data.f.x0 + t * dx, m_data.f.y0 + t * dy, m_data.f.z0 + t * dz);
}

using Segment3dFp32 = Segment3d<float>;
using Segment3dFp64 = Segment3d<double>;

/**
 * Container of line segments in two- or three-dimensional space.
 *
 * Each segment is stored as a pair of endpoints, held in two PointPad
 * objects (one for each endpoint). The dimensionality (2 or 3) comes
 * from the underlying point pads.
 *
 * A pad of ndim 2 stores and reports z as zero, and a segment or point read
 * back from it carries that zero. 2-dimensional code is meant to ignore it, not
 * to work around it.
 *
 * @tparam T floating-point type
 *
 * @ingroup group_geometry
 */
template <typename T>
class SegmentPad
    : public NumberBase<int32_t, T>
    , public std::enable_shared_from_this<SegmentPad<T>>
{

private:

    struct ctor_passkey
    {
    }; /* end struct ctor_passkey */

public:

    using real_type = T;
    using value_type = T;
    using point_type = Point3d<T>;
    using segment_type = Segment3d<T>;
    using point_pad_type = PointPad<T>;

    template <typename... Args>
    static std::shared_ptr<SegmentPad<T>> construct(Args &&... args)
    {
        return std::make_shared<SegmentPad<T>>(std::forward<Args>(args)..., ctor_passkey());
    }

    SegmentPad(uint8_t ndim, ctor_passkey const &)
        : m_p0(point_pad_type::construct(ndim))
        , m_p1(point_pad_type::construct(ndim))
    {
    }

    SegmentPad(uint8_t ndim, size_t nelem, ctor_passkey const &)
        : m_p0(point_pad_type::construct(ndim, nelem))
        , m_p1(point_pad_type::construct(ndim, nelem))
    {
    }

    SegmentPad(
        SimpleArray<T> const & x0,
        SimpleArray<T> const & y0,
        SimpleArray<T> const & x1,
        SimpleArray<T> const & y1,
        ctor_passkey const &)
        : m_p0(point_pad_type::construct(x0, y0))
        , m_p1(point_pad_type::construct(x1, y1))
    {
        check_constructor_point_size(*m_p0, *m_p1);
    }

    SegmentPad(
        SimpleArray<T> const & x0,
        SimpleArray<T> const & y0,
        SimpleArray<T> const & z0,
        SimpleArray<T> const & x1,
        SimpleArray<T> const & y1,
        SimpleArray<T> const & z1,
        ctor_passkey const &)
        : m_p0(point_pad_type::construct(x0, y0, z0))
        , m_p1(point_pad_type::construct(x1, y1, z1))
    {
        check_constructor_point_size(*m_p0, *m_p1);
    }

    SegmentPad(
        SimpleArray<T> & x0,
        SimpleArray<T> & y0,
        SimpleArray<T> & x1,
        SimpleArray<T> & y1,
        bool clone,
        ctor_passkey const &)
        : m_p0(point_pad_type::construct(x0, y0, clone))
        , m_p1(point_pad_type::construct(x1, y1, clone))
    {
        check_constructor_point_size(*m_p0, *m_p1);
    }

    SegmentPad(
        SimpleArray<T> & x0,
        SimpleArray<T> & y0,
        SimpleArray<T> & z0,
        SimpleArray<T> & x1,
        SimpleArray<T> & y1,
        SimpleArray<T> & z1,
        bool clone,
        ctor_passkey const &)
        : m_p0(point_pad_type::construct(x0, y0, z0, clone))
        , m_p1(point_pad_type::construct(x1, y1, z1, clone))
    {
        check_constructor_point_size(*m_p0, *m_p1);
    }

    std::shared_ptr<SegmentPad<T>> clone()
    {
        if (ndim() == 2)
        {
            return SegmentPad<T>::construct(x0(), y0(), x1(), y1());
        }
        else
        {
            return SegmentPad<T>::construct(x0(), y0(), z0(), x1(), y1(), z1());
        }
    }

    SegmentPad() = delete;
    SegmentPad(SegmentPad const &) = delete;
    SegmentPad(SegmentPad &&) = delete;
    SegmentPad & operator=(SegmentPad const &) = delete;
    SegmentPad & operator=(SegmentPad &&) = delete;

    ~SegmentPad() = default;

    void append(segment_type const & s)
    {
        if (ndim() == 2)
        {
            m_p0->append(s.x0(), s.y0());
            m_p1->append(s.x1(), s.y1());
        }
        else
        {
            m_p0->append(s.x0(), s.y0(), s.z0());
            m_p1->append(s.x1(), s.y1(), s.z1());
        }
    }

    void append(point_type const & p0, point_type const & p1)
    {
        if (ndim() == 2)
        {
            m_p0->append(p0.x(), p0.y());
            m_p1->append(p1.x(), p1.y());
        }
        else
        {
            m_p0->append(p0.x(), p0.y(), p0.z());
            m_p1->append(p1.x(), p1.y(), p1.z());
        }
    }

    void append(T x0, T y0, T x1, T y1)
    {
        m_p0->append(x0, y0);
        m_p1->append(x1, y1);
    }

    void append(T x0, T y0, T z0, T x1, T y1, T z1)
    {
        m_p0->append(x0, y0, z0);
        m_p1->append(x1, y1, z1);
    }

    void extend_with(SegmentPad<T> const & other)
    {
        size_t const nseg = other.size(); // Fix the number since other may be *this
        for (size_t i = 0; i < nseg; ++i)
        {
            append(other.get(i));
        }
    }

    uint8_t ndim() const { return m_p0->ndim(); }

    size_t size() const { return m_p0->size(); }

    SimpleArray<T> pack_array() const
    {
        using shape_type = typename SimpleArray<T>::shape_type;
        SimpleArray<T> ret(shape_type{static_cast<ssize_t>(m_p0->size()), ndim() * 2});
        if (ndim() == 3)
        {
            for (size_t i = 0; i < m_p0->size(); ++i)
            {
                ret(i, 0) = m_p0->x(i);
                ret(i, 1) = m_p0->y(i);
                ret(i, 2) = m_p0->z(i);
                ret(i, 3) = m_p1->x(i);
                ret(i, 4) = m_p1->y(i);
                ret(i, 5) = m_p1->z(i);
            }
        }
        else
        {
            for (size_t i = 0; i < m_p0->size(); ++i)
            {
                ret(i, 0) = m_p0->x(i);
                ret(i, 1) = m_p0->y(i);
                ret(i, 2) = m_p1->x(i);
                ret(i, 3) = m_p1->y(i);
            }
        }
        return ret;
    }

    void expand(size_t length)
    {
        m_p0->expand(length);
        m_p1->expand(length);
    }

    real_type x0_at(size_t i) const { return m_p0->x_at(i); }
    real_type y0_at(size_t i) const { return m_p0->y_at(i); }
    real_type z0_at(size_t i) const { return m_p0->z_at(i); }
    real_type x1_at(size_t i) const { return m_p1->x_at(i); }
    real_type y1_at(size_t i) const { return m_p1->y_at(i); }
    real_type z1_at(size_t i) const { return m_p1->z_at(i); }
    real_type & x0_at(size_t i) { return m_p0->x_at(i); }
    real_type & y0_at(size_t i) { return m_p0->y_at(i); }
    real_type & z0_at(size_t i) { return m_p0->z_at(i); }
    real_type & x1_at(size_t i) { return m_p1->x_at(i); }
    real_type & y1_at(size_t i) { return m_p1->y_at(i); }
    real_type & z1_at(size_t i) { return m_p1->z_at(i); }

    real_type x0(size_t i) const { return m_p0->x(i); }
    real_type y0(size_t i) const { return m_p0->y(i); }
    real_type z0(size_t i) const { return m_p0->z(i); }
    real_type x1(size_t i) const { return m_p1->x(i); }
    real_type y1(size_t i) const { return m_p1->y(i); }
    real_type z1(size_t i) const { return m_p1->z(i); }
    real_type & x0(size_t i) { return m_p0->x(i); }
    real_type & y0(size_t i) { return m_p0->y(i); }
    real_type & z0(size_t i) { return m_p0->z(i); }
    real_type & x1(size_t i) { return m_p1->x(i); }
    real_type & y1(size_t i) { return m_p1->y(i); }
    real_type & z1(size_t i) { return m_p1->z(i); }

    point_type p0_at(size_t i) const { return m_p0->get_at(i); }
    point_type p1_at(size_t i) const { return m_p1->get_at(i); }
    void set_p0_at(size_t i, point_type const & p) { m_p0->set_at(i, p); }
    void set_p1_at(size_t i, point_type const & p) { m_p1->set_at(i, p); }

    point_type p0(size_t i) const { return m_p0->get(i); }
    point_type p1(size_t i) const { return m_p1->get(i); }
    void set_p0(size_t i, point_type const & p) { m_p0->set(i, p); }
    void set_p1(size_t i, point_type const & p) { m_p1->set(i, p); }

    SimpleArray<value_type> x0() { return m_p0->x(); }
    SimpleArray<value_type> y0() { return m_p0->y(); }
    SimpleArray<value_type> z0() { return m_p0->z(); }
    SimpleArray<value_type> x1() { return m_p1->x(); }
    SimpleArray<value_type> y1() { return m_p1->y(); }
    SimpleArray<value_type> z1() { return m_p1->z(); }

    // Should not implement the const versions of p0, p1 because the returned
    // shared pointers make the contents mutable.
    std::shared_ptr<point_pad_type> p0() { return m_p0; }
    std::shared_ptr<point_pad_type> p1() { return m_p1; }

    segment_type get_at(size_t i) const
    {
        if (ndim() == 3)
        {
            return segment_type(point_type(x0_at(i), y0_at(i), z0_at(i)), point_type(x1_at(i), y1_at(i), z1_at(i)));
        }
        else
        {
            return segment_type(point_type(x0_at(i), y0_at(i), 0.0), point_type(x1_at(i), y1_at(i), 0.0));
        }
    }
    void set_at(size_t i, segment_type const & s)
    {
        x0_at(i) = s.x0();
        y0_at(i) = s.y0();
        x1_at(i) = s.x1();
        y1_at(i) = s.y1();
        if (ndim() == 3)
        {
            z0_at(i) = s.z0();
            z1_at(i) = s.z1();
        }
    }
    void set_at(size_t i, point_type const & p0, point_type const & p1)
    {
        x0_at(i) = p0.x();
        y0_at(i) = p0.y();
        x1_at(i) = p1.x();
        y1_at(i) = p1.y();
        if (ndim() == 3)
        {
            z0_at(i) = p0.z();
            z1_at(i) = p1.z();
        }
    }
    void set_at(size_t i, value_type x0, value_type y0, value_type x1, value_type y1)
    {
        x0_at(i) = x0;
        y0_at(i) = y0;
        x1_at(i) = x1;
        y1_at(i) = y1;
    }
    void set_at(size_t i, value_type x0, value_type y0, value_type z0, value_type x1, value_type y1, value_type z1)
    {
        x0_at(i) = x0;
        y0_at(i) = y0;
        x1_at(i) = x1;
        y1_at(i) = y1;
        if (ndim() == 3)
        {
            z0_at(i) = z0;
            z1_at(i) = z1;
        }
    }

    segment_type get(size_t i) const
    {
        if (ndim() == 3)
        {
            return segment_type(point_type(x0(i), y0(i), z0(i)), point_type(x1(i), y1(i), z1(i)));
        }
        else
        {
            return segment_type(point_type(x0(i), y0(i), 0.0), point_type(x1(i), y1(i), 0.0));
        }
    }
    void set(size_t i, segment_type const & s)
    {
        x0(i) = s.x0();
        y0(i) = s.y0();
        x1(i) = s.x1();
        y1(i) = s.y1();
        if (ndim() == 3)
        {
            z0(i) = s.z0();
            z1(i) = s.z1();
        }
    }
    void set(size_t i, point_type const & p0, point_type const & p1)
    {
        x0(i) = p0.x();
        y0(i) = p0.y();
        x1(i) = p1.x();
        y1(i) = p1.y();
        if (ndim() == 3)
        {
            z0(i) = p0.z();
            z1(i) = p1.z();
        }
    }
    void set(size_t i, value_type x0, value_type y0, value_type x1, value_type y1)
    {
        x0(i) = x0;
        y0(i) = y0;
        x1(i) = x1;
        y1(i) = y1;
    }
    void set(size_t i, value_type x0, value_type y0, value_type z0, value_type x1, value_type y1, value_type z1)
    {
        x0(i) = x0;
        y0(i) = y0;
        x1(i) = x1;
        y1(i) = y1;
        if (ndim() == 3)
        {
            z0(i) = z0;
            z1(i) = z1;
        }
    }

    /**
     * Mirror the segment pad with respect to the X axis.
     * This negates Y and Z coordinates, keeping X unchanged.
     * Handles both 2D and 3D segments.
     */
    void mirror_x()
    {
        size_t const nseg = size();
        for (size_t i = 0; i < nseg; ++i)
        {
            y0(i) = -y0(i);
            y1(i) = -y1(i);
            if (ndim() == 3)
            {
                z0(i) = -z0(i);
                z1(i) = -z1(i);
            }
        }
    }

    /**
     * Mirror the segment pad with respect to the Y axis.
     * This negates X and Z coordinates, keeping Y unchanged.
     * Handles both 2D and 3D segments.
     */
    void mirror_y()
    {
        size_t const nseg = size();
        for (size_t i = 0; i < nseg; ++i)
        {
            x0(i) = -x0(i);
            x1(i) = -x1(i);
            if (ndim() == 3)
            {
                z0(i) = -z0(i);
                z1(i) = -z1(i);
            }
        }
    }

    /**
     * Mirror the segment pad with respect to the Z axis.
     * This negates X and Y coordinates, keeping Z unchanged.
     * Only works for 3D segments.
     *
     * @throw std::out_of_range if ndim is not 3
     */
    void mirror_z()
    {
        if (ndim() != 3)
        {
            throw std::out_of_range(
                std::format("SegmentPad::mirror_z: cannot mirror Z axis for ndim {}", static_cast<int>(ndim())));
        }
        size_t const nseg = size();
        for (size_t i = 0; i < nseg; ++i)
        {
            x0(i) = -x0(i);
            x1(i) = -x1(i);
            y0(i) = -y0(i);
            y1(i) = -y1(i);
        }
    }

    void mirror(Axis axis)
    {
        switch (axis)
        {
        case Axis::X: mirror_x(); break;
        case Axis::Y: mirror_y(); break;
        case Axis::Z: mirror_z(); break;
        default: throw std::invalid_argument("SegmentPad::mirror: invalid axis"); break;
        }
    }

    /**
     * The signed perpendicular distances from the line of the indexed
     * segment to every point (xs[i], ys[i], 0), positive on the side the
     * axis-referenced normal points to. The loop stays here so the caller
     * can keep its mask arithmetic in numpy.
     */
    SimpleArray<T> offset_by_axis(size_t index, SimpleArray<T> const & xs, SimpleArray<T> const & ys, Axis axis = Axis::Z) const;

private:

    void check_constructor_point_size(point_pad_type const & p0, point_pad_type const & p1)
    {
        if (m_p0->size() != m_p1->size())
        {
            throw std::invalid_argument(
                std::format("SegmentPad::SegmentPad: p0.size() {} p1.size() {} are not the same",
                            p0.size(),
                            p1.size()));
        }
    }

    std::shared_ptr<point_pad_type> m_p0;
    std::shared_ptr<point_pad_type> m_p1;

}; /* end class SegmentPad */

template <typename T>
SimpleArray<T> SegmentPad<T>::offset_by_axis(size_t index, SimpleArray<T> const & xs, SimpleArray<T> const & ys, Axis axis) const
{
    if (index >= size())
    {
        throw std::out_of_range(
            std::format("SegmentPad::offset_by_axis: index {} is out of bounds with size {}", index, size()));
    }
    if (xs.ndim() != 1 || ys.ndim() != 1 || xs.shape(0) != ys.shape(0))
    {
        throw std::invalid_argument(
            std::format("SegmentPad::offset_by_axis: xs and ys must be 1-dimensional and equally long, "
                        "but their ndims are {} and {} and shapes {} and {}",
                        xs.ndim(),
                        ys.ndim(),
                        xs.shape(0),
                        ys.shape(0)));
    }

    segment_type const seg = get_at(index);
    point_type const nml = seg.normal_by_axis(axis);
    value_type const x0 = seg.x0();
    value_type const y0 = seg.y0();
    // The query points sit at z = 0, the plane of a two-dimensional pad.
    value_type const zterm = (0 - seg.z0()) * nml.z();
    ssize_t const npoint = xs.shape(0);
    SimpleArray<T> result(small_vector<ssize_t>{npoint});
    for (ssize_t i = 0; i < npoint; ++i)
    {
        result(i) = (xs(i) - x0) * nml.x() + (ys(i) - y0) * nml.y() + zterm;
    }
    return result;
}

using SegmentPadFp32 = SegmentPad<float>;
using SegmentPadFp64 = SegmentPad<double>;

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
