#pragma once

/*
 * Copyright (c) 2019, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Typed multi-dimensional array over a shared memory buffer.
 *
 * @ingroup group_core
 */

#include <solvcon/buffer/ConcreteBuffer.hpp>
#include <solvcon/buffer/loop.hpp>
#include <solvcon/buffer/matmul.hpp>
#include <solvcon/buffer/signed_stride_layout.hpp>
#include <solvcon/math/math.hpp>
#include <solvcon/simd/simd.hpp>

// TODO: Solve circular include between <solvcon/toggle/toggle.hpp> and SimpleArray class.
// Since it will happen circulate include when using <solvcon/toggle/toggle.hpp>,
// I use <solvcon/profiling/RadixTree.hpp> instead.
#include <solvcon/profiling/RadixTree.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <format>
#include <functional>
#include <limits>
#include <mdspan>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#ifdef _MSC_VER
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif

namespace solvcon
{

template <typename T>
class SimpleArray; // forward declaration

template <typename T>
concept IntegralType = std::is_integral_v<T>;

template <typename T>
concept ArithmeticType = std::is_arithmetic_v<T>;

template <typename T>
concept SimpleArrayType = requires(T t) {
    { t.data() } -> std::convertible_to<typename T::value_type *>;
    { t.size() } -> std::convertible_to<size_t>;
};

template <typename T, typename U>
concept IsSameRemoveConstType = std::is_same_v<std::remove_const_t<T>, U>;

template <typename It>
concept InputIterator = requires(It it) {
    { *it };
    { ++it } -> std::same_as<It &>;
    { it++ } -> std::same_as<It>;
};

namespace detail
{

template <size_t D, typename S>
ssize_t buffer_offset_impl(S const &)
{
    return 0;
}

template <size_t D, typename S, typename Arg, typename... Args>
ssize_t buffer_offset_impl(S const & strides, Arg arg, Args... args)
{
    return static_cast<ssize_t>(arg) * strides[D] + buffer_offset_impl<D + 1>(strides, args...);
}

} /* end namespace detail */

template <typename S, typename... Args>
ssize_t buffer_offset(S const & strides, Args... args)
{
    return detail::buffer_offset_impl<0>(strides, args...);
}

inline ssize_t buffer_offset(small_vector<ssize_t> const & stride, small_vector<ssize_t> const & idx)
{
    if (stride.size() != idx.size())
    {
        throw std::out_of_range(std::format("stride size {} != index size {}", stride.size(), idx.size()));
    }
    ssize_t offset = 0;
    for (size_t it = 0; it < stride.size(); ++it)
    {
        offset += stride[it] * idx[it];
    }
    return offset;
}

/// Which end of a run of equal values a search lands on.
enum class SearchSide : uint8_t
{
    Left = 0, ///< The first position where the value may be inserted.
    Right = 1, ///< The position after the last equal element.
}; /* end enum class SearchSide */

inline SearchSide search_side_from_string(std::string const & side, char const * op)
{
    if (side == "left")
    {
        return SearchSide::Left;
    }
    if (side == "right")
    {
        return SearchSide::Right;
    }
    throw std::invalid_argument(
        std::format(R"(SimpleArray::{}(): side must be "left" or "right" but got "{}")", op, side));
}

namespace detail
{

using shape_type = small_vector<ssize_t>;

/**
 * @brief Enumerate SimpleArray indices with nghost included.
 *
 * The first dimension starts at -nghost, while the other dimensions start
 * at 0. For example, an array with shape [4, 3, 2] and nghost = 1 is
 * enumerated from [-1, 0, 0] to [2, 2, 1].
 */
class IndexRange
{
public:

    IndexRange(IndexRange const &) = default;
    IndexRange(IndexRange &&) noexcept = default;
    IndexRange & operator=(IndexRange const &) = default;
    IndexRange & operator=(IndexRange &&) noexcept = default;
    ~IndexRange() = default;

    template <typename Array>
    explicit IndexRange(Array const & array)
        : m_lower(array.ndim(), 0)
        , m_upper(array.ndim(), 0)
    {
        for (ssize_t dim = 0; dim < array.ndim(); ++dim)
        {
            m_lower[dim] = lower_bound(array, dim);
            m_upper[dim] = upper_bound(array, dim);
        }
    }

    template <typename Array>
    IndexRange(Array const & array, shape_type const & axes)
        : m_lower(axes.size(), 0)
        , m_upper(axes.size(), 0)
    {
        for (size_t k = 0; k < axes.size(); ++k)
        {
            ssize_t const dim = axes[k];
            m_lower[k] = lower_bound(array, dim);
            m_upper[k] = upper_bound(array, dim);
        }
    }

    shape_type first() const { return m_lower; }

    bool next(shape_type & idx) const
    {
        for (size_t i = idx.size(); i > 0; --i)
        {
            if (++idx[i - 1] < m_upper[i - 1])
            {
                return true;
            }
            idx[i - 1] = m_lower[i - 1];
        }
        return false;
    }

    template <typename Array>
    static ssize_t index_from_offset(Array const & array, ssize_t dim, ssize_t offset)
    {
        return lower_bound(array, dim) + offset;
    }

private:

    shape_type m_lower;
    shape_type m_upper;

    template <typename Array>
    static ssize_t lower_bound(Array const & array, ssize_t dim)
    {
        if (dim == 0)
        {
            return -static_cast<ssize_t>(array.nghost());
        }
        return 0;
    }

    template <typename Array>
    static ssize_t upper_bound(Array const & array, ssize_t dim)
    {
        return lower_bound(array, dim) + array.shape(dim);
    }
}; /* end class IndexRange */

std::string format_shape(shape_type const & shape);
std::string format_flat_index(shape_type const & shape, ssize_t offset);

/**
 * Copy source values into an already allocated destination of the same shape.
 * Include ghost cells. Source and destination storage must not overlap.
 */
template <typename T>
void copy_logical_into(SimpleArray<T> const & source, SimpleArray<T> & destination);

/**
 * Reject an array that is not one-dimensional. `op` names the calling
 * operation and `what` the role the array plays in it, both for the message.
 * A caller outside `SimpleArray` overrides `scope` to name its own namespace
 * and `E` to raise the exception its interface promises.
 */
template <typename E = std::runtime_error, typename A>
void validate_1d(A const & array, char const * op, std::string_view what = "array", char const * scope = "SimpleArray")
{
    if (array.ndim() != 1)
    {
        throw E(std::format("{}::{}(): currently only support 1D array but the {} is {} dimension", scope, op, what, array.ndim()));
    }
}

template <typename T>
struct SimpleArrayInternalTypes
{
    using value_type = T;
    using shape_type = detail::shape_type;
    using buffer_type = ConcreteBuffer;
}; /* end struct SimpleArrayInternalTypes */

template <typename A, typename T>
class SimpleArrayMixinModifiers
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:

    using value_type = typename internal_types::value_type;

    A & fill(value_type const & value);
    A conjugate() const;

}; /* end class SimpleArrayMixinModifiers */

template <typename A, typename T>
A & SimpleArrayMixinModifiers<A, T>::fill(value_type const & value)
{
    auto * athis = static_cast<A *>(this);
    size_t const size = athis->size();
    if (size == 0 || athis->logical_data() == nullptr)
    {
        return *athis;
    }
    if (athis->is_c_contiguous() || athis->is_f_contiguous())
    {
        std::fill_n(athis->logical_data(), size, value);
        return *athis;
    }

    LoopDomain const domain(athis->shape());
    MappedOffsetCursor::mapping_type const mappings{OperandMapping(athis->stride())};
    for (MappedOffsetCursor cursor(domain, mappings); cursor; cursor.advance())
    {
        athis->logical_data()[cursor.offset(size_t{0})] = value;
    }
    return *athis;
}

template <typename A, typename T>
A SimpleArrayMixinModifiers<A, T>::conjugate() const
{
    auto const * athis = static_cast<A const *>(this);
    if (athis->logical_data() == nullptr)
    {
        return A(athis->shape());
    }

    A result(athis->shape(), A::calc_stride(athis->shape()), ConcreteBuffer::construct(athis->nbytes()));
    detail::copy_logical_into(*athis, result);
    if constexpr (is_complex_v<value_type>)
    {
        for (value_type & value : result.as_span())
        {
            value = value.conj();
        }
    }
    return result;
}

// SimpleArray<bool> reaches these mixins like any other value type, and the
// operations that have no boolean meaning have to say so one by one.
template <typename U>
inline constexpr bool is_bool_v = std::is_same_v<bool, std::remove_const_t<U>>;

template <typename U>
inline constexpr bool is_array_real_v = is_real_v<std::remove_cv_t<U>>;

template <typename U>
constexpr U min_identity() { return std::numeric_limits<U>::max(); }

template <>
constexpr Float16 min_identity<Float16>() { return Float16::from_bits(0x7c00U); }

template <typename U>
constexpr U max_identity() { return std::numeric_limits<U>::lowest(); }

template <>
constexpr Float16 max_identity<Float16>() { return Float16::from_bits(0xfc00U); }

template <typename U>
struct select_real_t
{
    using type = U;
}; /* end struct select_real_t */

template <typename U>
struct select_real_t<Complex<U>>
{
    using type = U;
}; /* end struct select_real_t */

template <typename A, typename T>
class SimpleArrayMixinSum
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:

    using value_type = typename internal_types::value_type;
    using shape_type = typename internal_types::shape_type;

    value_type sum() const
    {
        auto athis = static_cast<A const *>(this);
        const size_t n = athis->size();
        if (n == 0)
        {
            return zero();
        }
        // Either C- or F-contiguous arrays occupy a single dense block in
        // memory, so a linear buffer sweep visits every element exactly
        // once, in C order or F order respectively.
        if (athis->is_c_contiguous() || athis->is_f_contiguous())
        {
            return sum_contiguous(athis->data(), n);
        }
        return sum_strided(athis->logical_data(), athis->shape(), athis->stride());
    }

private:

    static constexpr value_type zero()
    {
        if constexpr (is_complex_v<value_type>)
        {
            return value_type{};
        }
        else
        {
            return value_type{0};
        }
    }

    static void accumulate(value_type & acc, value_type v)
    {
        if constexpr (std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            acc |= v;
        }
        else
        {
            acc += v;
        }
    }

    static value_type sum_contiguous(value_type const * data, size_t n)
    {
        value_type acc = zero();
        for (size_t i = 0; i < n; ++i)
        {
            accumulate(acc, data[i]);
        }
        return acc;
    }

    // Walk a strided array by its innermost dimension: compute the row base
    // offset once per outer iteration, then accumulate along the last axis.
    // This avoids the per-element multi-dimensional index arithmetic that
    // at(sidx) performs.
    static value_type sum_strided(value_type const * data,
                                  shape_type const & shape,
                                  shape_type const & stride)
    {
        const size_t ndim = shape.size();
        ssize_t const last_dim = shape[ndim - 1];
        const ssize_t last_stride = stride[ndim - 1];

        value_type acc = zero();
        shape_type prefix(ndim - 1, 0);
        do
        {
            ssize_t offset = 0;
            for (size_t i = 0; i + 1 < ndim; ++i)
            {
                offset += prefix[i] * stride[i];
            }
            value_type const * row = data + offset;
            for (ssize_t j = 0; j < last_dim; ++j)
            {
                accumulate(acc, row[j * last_stride]);
            }
        } while (next_prefix(prefix, shape));
        return acc;
    }

    static bool next_prefix(shape_type & idx,
                            shape_type const & shape)
    {
        for (size_t i = idx.size(); i > 0; --i)
        {
            if (++idx[i - 1] < shape[i - 1])
            {
                return true;
            }
            idx[i - 1] = 0;
        }
        return false;
    }

}; /* end class SimpleArrayMixinSum */

template <typename A, typename T>
class SimpleArrayMixinCalculators
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:

    using value_type = typename internal_types::value_type;
    using shape_type = typename internal_types::shape_type;
    using real_type = typename detail::select_real_t<value_type>::type;

    template <typename RedFn, typename... RedArgs>
    auto reduce(const shape_type & axis, RedFn red_fn, RedArgs &&... red_args) const
    {
        using element_type = std::invoke_result_t<
            RedFn,
            const A *,
            small_vector<value_type> &,
            RedArgs...>;

        using ret_type = typename A::template rebind<element_type>;

        auto athis = static_cast<const A *>(this);
        const ssize_t ndim = athis->ndim();

        small_vector<bool> reduce_mask(ndim, false);
        for (ssize_t const ax : axis)
        {
            if (ax >= ndim || ax < 0)
            {
                throw std::out_of_range("reduce: axis out of range");
            }
            reduce_mask[ax] = true;
        }

        ssize_t const red_count = reduce_mask.count(true);
        if (red_count == 0 || red_count == ndim)
        {
            throw std::runtime_error("reduce: no axis to reduce or all axes are reduced");
        }

        shape_type out_shape(ndim - red_count);
        for (ssize_t i = 0, l = 0; i < ndim; ++i)
        {
            if (!reduce_mask[i])
            {
                out_shape[l++] = athis->shape(i);
            }
        }
        ret_type result(out_shape);

        shape_type red_axes(red_count);
        for (ssize_t i = 0, l = 0; i < ndim; ++i)
        {
            if (reduce_mask[i])
            {
                red_axes[l++] = i;
            }
        }
        auto const red_range = IndexRange(*athis, red_axes);

        shape_type full_idx(ndim, 0);
        auto const out_range = IndexRange(result);
        shape_type out_idx = out_range.first();

        do
        {
            for (ssize_t i = 0, out_dim = 0; i < ndim; ++i)
            {
                if (!reduce_mask[i])
                {
                    full_idx[i] = IndexRange::index_from_offset(*athis, i, out_idx[out_dim++]);
                }
            }

            small_vector<value_type> slice;
            shape_type red_idx = red_range.first();

            do
            {
                for (size_t k = 0; k < red_axes.size(); ++k)
                {
                    full_idx[red_axes[k]] = red_idx[k];
                }
                slice.push_back(athis->at(full_idx));

            } while (red_range.next(red_idx));

            // FIXME: NOLINTNEXTLINE(bugprone-use-after-move)
            element_type const mv = std::invoke(red_fn, this, slice, std::forward<RedArgs>(red_args)...);
            result.at(out_idx) = mv;
        } while (out_range.next(out_idx));

        return result;
    }

    value_type median_op(small_vector<value_type> & sv) const;

    value_type median_freq(small_vector<value_type> & sv) const;

    A median(const shape_type & axis) const
    {
        return reduce(axis, &SimpleArrayMixinCalculators::median_op);
    }

    value_type median() const
    {
        SOLVCON_PROFILE_SCOPE("SimpleArray::median()");
        auto athis = static_cast<A const *>(this);
        const size_t n = athis->size();
        small_vector<T> acopy(n);
        auto const range = IndexRange(*athis);
        shape_type sidx = range.first();
        size_t i = 0;
        do
        {
            acopy[i] = athis->at(sidx);
            ++i;
        } while (range.next(sidx));
        return median_op(acopy);
    }

    value_type average_op(small_vector<value_type> & sv, small_vector<value_type> & weight) const
    {
        const size_t n = sv.size();
        if (n != weight.size())
        {
            throw std::runtime_error("SimpleArray::average_op(): weight size does not match array size");
        }
        value_type sum = 0;
        value_type total_weight = 0;
        for (size_t i = 0; i < n; ++i)
        {
            sum += sv[i] * weight[i];
            total_weight += weight[i];
        }
        if (total_weight == static_cast<value_type>(0))
        {
            throw std::runtime_error("SimpleArray::average_op(): total weight is zero");
        }
        return sum / total_weight;
    }

    A average(const shape_type & axis, A const & weight) const
    {
        small_vector<value_type> weight_sv(weight.size());
        auto const range = IndexRange(weight);
        shape_type sidx = range.first();
        size_t i = 0;
        do
        {
            weight_sv[i] = weight.at(sidx);
            ++i;
        } while (range.next(sidx));
        return reduce(axis, &SimpleArrayMixinCalculators::average_op, weight_sv);
    }

    value_type average(A const & weight) const
    {
        auto athis = static_cast<A const *>(this);
        const shape_type & weight_shape = weight.shape();
        const shape_type & athis_shape = athis->shape();
        for (size_t i = 0; i < athis_shape.size(); ++i)
        {
            if (weight_shape[i] != athis_shape[i])
            {
                throw std::runtime_error("SimpleArray::average(): weight shape does not match array shape");
            }
        }
        value_type sum = 0;
        value_type total_weight = 0;
        auto const range = IndexRange(*athis);
        shape_type sidx = range.first();
        do
        {
            sum += athis->at(sidx) * weight.at(sidx);
            total_weight += weight.at(sidx);
        } while (range.next(sidx));
        if (total_weight == static_cast<value_type>(0))
        {
            throw std::runtime_error("SimpleArray::average(): total weight is zero");
        }
        return sum / total_weight;
    }

    value_type mean_op(small_vector<value_type> & sv) const
    {
        const size_t n = sv.size();
        value_type sum = 0;
        for (const auto & v : sv)
        {
            sum += v;
        }
        return sum / convert_count(n);
    }

    A mean(const shape_type & axis) const
    {
        return reduce(axis, &SimpleArrayMixinCalculators::mean_op);
    }

    value_type mean() const
    {
        auto athis = static_cast<A const *>(this);
        const size_t n = athis->size();
        if (n == 0)
        {
            throw std::runtime_error("SimpleArray::mean(): empty array");
        }
        return athis->sum() / convert_count(n);
    }

    real_type var_op(small_vector<value_type> & sv, size_t ddof) const
    {
        const size_t n = sv.size();
        if (n <= ddof)
        {
            throw std::runtime_error("SimpleArray::var_op(): ddof must be less than the number of elements");
        }
        value_type const mu = mean_op(sv);
        real_type acc = 0;
        // The complex and real branches differ; clang-tidy cannot tell the
        // type-dependent expressions apart in the uninstantiated template.
        // NOLINTBEGIN(bugprone-branch-clone)
        if constexpr (is_complex_v<value_type>)
        {
            for (const auto & v : sv)
            {
                acc += (v - mu).norm();
            }
        }
        else
        {
            for (const auto & v : sv)
            {
                acc += (v - mu) * (v - mu);
            }
        }
        // NOLINTEND(bugprone-branch-clone)
        return acc / static_cast<real_type>(n - ddof);
    }

    auto var(const shape_type & axis, size_t ddof) const
    {
        return reduce(axis, &SimpleArrayMixinCalculators::var_op, ddof);
    }

    real_type var(size_t ddof) const
    {
        auto athis = static_cast<A const *>(this);
        const size_t n = athis->size();
        if (n <= ddof)
        {
            throw std::runtime_error("SimpleArray::var(): ddof must be less than the number of elements");
        }

        auto const range = IndexRange(*athis);
        shape_type sidx = range.first();
        value_type const mu = athis->mean();
        real_type acc = 0;
        // Accumulate squared deviations for floating-point and complex
        // values: subtracting n * mu^2 from the sum of squares cancels the
        // variance away when the mean is large relative to the spread.
        if constexpr (is_complex_v<value_type>)
        {
            do
            {
                acc += (athis->at(sidx) - mu).norm();
            } while (range.next(sidx));
        }
        else if constexpr (std::is_floating_point_v<std::remove_cv_t<value_type>> ||
                           std::is_same_v<std::remove_cv_t<value_type>, Float16>)
        {
            do
            {
                value_type const dev = athis->at(sidx) - mu;
                acc += dev * dev;
            } while (range.next(sidx));
        }
        else
        {
            do
            {
                value_type const value = athis->at(sidx);
                acc += value * value;
            } while (range.next(sidx));
            // Cast the result, not the count: the compound assignment
            // already performed this conversion, and narrowing `n` first
            // would move the product into a signed type that overflows
            // instead of the defined size_t wrap.
            acc = static_cast<real_type>(acc - n * mu * mu);
        }
        return acc / static_cast<real_type>(n - ddof);
    }

    real_type std_op(small_vector<value_type> & sv, size_t ddof) const
    {
        return static_cast<real_type>(solvcon::sqrt(var_op(sv, ddof)));
    }

    auto std(const shape_type & axis, size_t ddof) const
    {
        return reduce(axis, &SimpleArrayMixinCalculators::std_op, ddof);
    }

    real_type std(size_t ddof) const
    {
        auto athis = static_cast<A const *>(this);
        return static_cast<real_type>(solvcon::sqrt(athis->var(ddof)));
    }

    value_type min() const
    {
        auto initial = min_identity<value_type>();
        auto athis = static_cast<A const *>(this);
        for (size_t i = 0; i < athis->size(); ++i)
        {
            if (athis->data(i) < initial)
            {
                initial = athis->data(i);
            }
        }
        return initial;
    }

    value_type max() const
    {
        auto initial = max_identity<value_type>();
        auto athis = static_cast<A const *>(this);
        for (size_t i = 0; i < athis->size(); ++i)
        {
            if (athis->data(i) > initial)
            {
                initial = athis->data(i);
            }
        }
        return initial;
    }

    A abs() const
    {
        auto athis = static_cast<A const *>(this);
        A ret(*athis);
        if constexpr (std::is_signed_v<std::remove_cv_t<value_type>> ||
                      std::is_same_v<std::remove_cv_t<value_type>, Float16>)
        {
            IndexRange const range(*athis);
            auto idx = range.first();
            do
            {
                ret.at(idx) = static_cast<value_type>(
                    solvcon::abs(athis->at(idx)));
            } while (range.next(idx));
        }
        return ret;
    }

    /// Subtract every element of a one-dimensional receiver from the element after it.
    A diff() const;

    /// Accumulate a one-dimensional receiver into its running total.
    A cumsum() const;

    A add(A const & other) const
    {
        validate_same_shape(other, "add");
        return A(*static_cast<A const *>(this)).iadd(other);
    }

    A add(value_type scalar) const
    {
        return A(*static_cast<A const *>(this)).iadd(scalar);
    }

    A sub(A const & other) const
    {
        validate_same_shape(other, "sub");
        if constexpr (is_bool_v<value_type>)
        {
            reject_bool_operation("isub");
        }
        else
        {
            return A(*static_cast<A const *>(this)).isub(other);
        }
    }

    A sub(value_type scalar) const
    {
        if constexpr (is_bool_v<value_type>)
        {
            reject_bool_operation("isub");
        }
        else
        {
            return A(*static_cast<A const *>(this)).isub(scalar);
        }
    }

    A mul(A const & other) const
    {
        validate_same_shape(other, "mul");
        return A(*static_cast<A const *>(this)).imul(other);
    }

    A mul(value_type scalar) const
    {
        return A(*static_cast<A const *>(this)).imul(scalar);
    }

    A div(A const & other) const
    {
        validate_same_shape(other, "div");
        if constexpr (is_bool_v<value_type>)
        {
            reject_bool_operation("idiv");
        }
        else
        {
            return A(*static_cast<A const *>(this)).idiv(other);
        }
    }

    A div(value_type scalar) const
    {
        if constexpr (is_bool_v<value_type>)
        {
            reject_bool_operation("idiv");
        }
        else
        {
            return A(*static_cast<A const *>(this)).idiv(scalar);
        }
    }

private:

    // Subtraction and division have no meaning on bool. Throwing from inside
    // the `if constexpr` branch, instead of falling through to a shared
    // `return`, keeps the bool instantiation free of a statement no execution
    // can reach. The out-of-place `sub()` and `div()` pass the name of the
    // in-place operation they delegate to, so the thrown message stays the one
    // callers already see.
    [[noreturn]] static void reject_bool_operation(char const * op)
    {
        throw std::runtime_error(
            std::format("SimpleArray<bool>::{}(): boolean value doesn't support this operation", op));
    }

    // An element count is a size_t, and a Complex value_type converts from its
    // real_type rather than from a size_t, so the conversion needs two steps.
    static value_type convert_count(size_t count)
    {
        return static_cast<value_type>(static_cast<real_type>(count));
    }

    static value_type wrapping_sub(value_type lhs, value_type rhs) { return wrapping_op(lhs, rhs, std::minus<>{}); }
    static value_type wrapping_add(value_type lhs, value_type rhs) { return wrapping_op(lhs, rhs, std::plus<>{}); }

    template <typename Op>
    static value_type wrapping_op(value_type lhs, value_type rhs, Op op);

    void validate_same_shape(A const & other, char const * op) const;

    // Element-wise comparison kernel shared by eq/ne/lt/le/gt/ge. The array
    // overload requires matching shapes; both produce a bool per element.
    template <typename Cmp>
    SimpleArray<bool> compare_with(A const & other, Cmp cmp, char const * op) const;
    template <typename Cmp>
    SimpleArray<bool> compare_with(value_type scalar, Cmp cmp) const;

public:

    SimpleArray<bool> eq(A const & other) const;
    SimpleArray<bool> eq(value_type scalar) const;

    SimpleArray<bool> ne(A const & other) const;
    SimpleArray<bool> ne(value_type scalar) const;

    SimpleArray<bool> lt(A const & other) const;
    SimpleArray<bool> lt(value_type scalar) const;

    SimpleArray<bool> le(A const & other) const;
    SimpleArray<bool> le(value_type scalar) const;

    SimpleArray<bool> gt(A const & other) const;
    SimpleArray<bool> gt(value_type scalar) const;

    SimpleArray<bool> ge(A const & other) const;
    SimpleArray<bool> ge(value_type scalar) const;

    A & iadd(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "iadd");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();
            const value_type * other_ptr = other.begin();

            while (ptr < end)
            {
                *ptr += *other_ptr;
                ++ptr;
                ++other_ptr;
            }
        }
        else
        {
            size_t const size = athis->size();
            for (size_t i = 0; i < size; ++i)
            {
                athis->data(i) = athis->data(i) || other.data(i);
            }
        }

        return *athis;
    }

    A & iadd(value_type scalar)
    {
        auto athis = static_cast<A *>(this);
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();

            while (ptr < end)
            {
                *ptr += scalar;
                ++ptr;
            }
        }
        else
        {
            if (scalar)
            {
                std::fill(athis->begin(), athis->end(), true);
            }
        }
        return *athis;
    }

    A & isub(A const & other)
    {
        validate_same_shape(other, "isub");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            auto athis = static_cast<A *>(this);
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();
            const value_type * other_ptr = other.begin();

            while (ptr < end)
            {
                *ptr -= *other_ptr;
                ++ptr;
                ++other_ptr;
            }
            return *athis;
        }
        else
        {
            reject_bool_operation("isub");
        }
    }

    A & isub(value_type scalar)
    {
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            auto athis = static_cast<A *>(this);
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();

            while (ptr < end)
            {
                *ptr -= scalar;
                ++ptr;
            }
            return *athis;
        }
        else
        {
            reject_bool_operation("isub");
        }
    }

    A & imul(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "imul");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();
            const value_type * other_ptr = other.begin();

            while (ptr < end)
            {
                *ptr *= *other_ptr;
                ++ptr;
                ++other_ptr;
            }
        }
        else
        {
            size_t const size = athis->size();
            for (size_t i = 0; i < size; ++i)
            {
                athis->data(i) = athis->data(i) && other.data(i);
            }
        }
        return *athis;
    }

    A & imul(value_type scalar)
    {
        auto athis = static_cast<A *>(this);
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();

            while (ptr < end)
            {
                *ptr *= scalar;
                ++ptr;
            }
        }
        else
        {
            if (!scalar)
            {
                size_t const size = athis->size();
                for (size_t i = 0; i < size; ++i)
                {
                    athis->data(i) = false;
                }
            }
        }
        return *athis;
    }

    A & idiv(A const & other)
    {
        validate_same_shape(other, "idiv");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            auto athis = static_cast<A *>(this);
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();
            const value_type * other_ptr = other.begin();

            while (ptr < end)
            {
                *ptr /= *other_ptr;
                ++ptr;
                ++other_ptr;
            }
            return *athis;
        }
        else
        {
            reject_bool_operation("idiv");
        }
    }

    A & idiv(value_type scalar)
    {
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            auto athis = static_cast<A *>(this);
            const value_type * const end = athis->end();
            value_type * ptr = athis->begin();

            while (ptr < end)
            {
                *ptr /= scalar;
                ++ptr;
            }
            return *athis;
        }
        else
        {
            reject_bool_operation("idiv");
        }
    }

    A add_simd(A const & other) const
    {
        A const * athis = static_cast<A const *>(this);
        validate_same_shape(other, "add_simd");
        A ret(athis->shape());

        simd::add<T>(ret.begin(), ret.end(), athis->begin(), other.begin());

        return ret;
    }

    A sub_simd(A const & other) const
    {
        A const * athis = static_cast<A const *>(this);
        validate_same_shape(other, "sub_simd");
        A ret(athis->shape());

        simd::sub<T>(ret.begin(), ret.end(), athis->begin(), other.begin());

        return ret;
    }

    A mul_simd(A const & other) const
    {
        A const * athis = static_cast<A const *>(this);
        validate_same_shape(other, "mul_simd");
        A ret(athis->shape());

        simd::mul<T>(ret.begin(), ret.end(), athis->begin(), other.begin());

        return ret;
    }

    A div_simd(A const & other) const
    {
        A const * athis = static_cast<A const *>(this);
        validate_same_shape(other, "div_simd");
        A ret(athis->shape());

        simd::div<T>(ret.begin(), ret.end(), athis->begin(), other.begin());

        return ret;
    }

    A & iadd_simd(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "iadd_simd");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            simd::add<T>(athis->begin(), athis->end(), athis->begin(), other.begin());
            return *athis;
        }
        else
        {
            return athis->iadd(other);
        }
    }

    A & isub_simd(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "isub_simd");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            simd::sub<T>(athis->begin(), athis->end(), athis->begin(), other.begin());
            return *athis;
        }
        else
        {
            return athis->isub(other);
        }
    }

    A & imul_simd(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "imul_simd");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            simd::mul<T>(athis->begin(), athis->end(), athis->begin(), other.begin());
            return *athis;
        }
        else
        {
            return athis->imul(other);
        }
    }

    A & idiv_simd(A const & other)
    {
        auto athis = static_cast<A *>(this);
        validate_same_shape(other, "idiv_simd");
        if constexpr (!std::is_same_v<bool, std::remove_const_t<value_type>>)
        {
            simd::div<T>(athis->begin(), athis->end(), athis->begin(), other.begin());
            return *athis;
        }
        else
        {
            return athis->idiv(other);
        }
    }

    A matmul(A const & other) const;
    A matmul(A const & other, MatmulKernel kernel) const;
    A & imatmul(A const & other);

private:
    static void find_two_bins(const uint32_t * freq, size_t n, int & bin1, int & bin2);
}; /* end class SimpleArrayMixinCalculators */

/**
 * Signed overflow is undefined, so integer arithmetic goes through the unsigned
 * counterpart, whose overflow wraps. Both conversions are modular, not magnitude:
 * -1 converts to 2^N - 1, subtracting there carries the borrow the same way, and a
 * result that fits the element type converts back unchanged. Only a boundary
 * crossing wraps. The conversion back is defined since C++20; before that it was
 * implementation-defined.
 */
template <typename A, typename T>
template <typename Op>
typename detail::SimpleArrayMixinCalculators<A, T>::value_type
detail::SimpleArrayMixinCalculators<A, T>::wrapping_op(value_type lhs, value_type rhs, Op op)
{
    if constexpr (std::is_integral_v<value_type> && !is_bool_v<value_type>)
    {
        using unsigned_type = std::make_unsigned_t<value_type>;
        return static_cast<value_type>(op(static_cast<unsigned_type>(lhs), static_cast<unsigned_type>(rhs)));
    }
    else
    {
        return static_cast<value_type>(op(lhs, rhs));
    }
}

template <typename A, typename T>
A detail::SimpleArrayMixinCalculators<A, T>::diff() const
{
    if constexpr (is_bool_v<value_type>)
    {
        reject_bool_operation("diff");
    }
    else
    {
        auto const * athis = static_cast<A const *>(this);
        detail::validate_1d(*athis, "diff");

        ssize_t const nelem = athis->shape(0);
        shape_type const out_shape{std::max<ssize_t>(nelem - 1, 0)};
        A ret(out_shape);

        value_type const * const src = athis->logical_data();
        ssize_t const step = athis->stride(0);
        value_type * const dst = ret.begin();
        for (ssize_t i = 1; i < nelem; ++i)
        {
            dst[i - 1] = wrapping_sub(src[i * step], src[(i - 1) * step]);
        }

        return ret;
    }
}

template <typename A, typename T>
A detail::SimpleArrayMixinCalculators<A, T>::cumsum() const
{
    auto const * athis = static_cast<A const *>(this);
    detail::validate_1d(*athis, "cumsum");

    ssize_t const nelem = athis->shape(0);
    shape_type const out_shape{nelem};
    A ret(out_shape);

    value_type const * const src = athis->logical_data();
    ssize_t const step = athis->stride(0);
    value_type * const dst = ret.begin();
    value_type acc{};
    for (ssize_t i = 0; i < nelem; ++i)
    {
        if constexpr (is_bool_v<value_type>)
        {
            acc = acc | src[i * step];
        }
        else
        {
            acc = wrapping_add(acc, src[i * step]);
        }
        dst[i] = acc;
    }

    return ret;
}

template <typename A, typename T>
typename detail::SimpleArrayMixinCalculators<A, T>::value_type
detail::SimpleArrayMixinCalculators<A, T>::median_op(small_vector<value_type> & sv) const
{
    SOLVCON_PROFILE_SCOPE("SimpleArray::median_op()");
    const size_t n = sv.size();

    if constexpr (std::is_same_v<value_type, int8_t> ||
                  std::is_same_v<value_type, uint8_t> ||
                  std::is_same_v<value_type, bool>)
    {
        return median_freq(sv);
    }
    else
    {
        value_type const v1 = sv.select_kth(n / 2);
        if (n % 2 != 0)
        {
            return v1;
        }
        value_type const v2 = simd::max(sv.begin(), sv.begin() + n / 2);
        value_type const result = static_cast<value_type>(v1 + v2) / static_cast<value_type>(2.0);
        return result;
    }
}

/**
 * Calculate median using frequency counting for small data types.
 * This algorithm is optimized for uint8_t, int8_t, and bool types where
 * the range of possible values is small (<=256). Instead of sorting,
 * it counts the frequency of each value and finds the median position.
 *
 * Algorithm:
 * 1. Count frequency of each possible value (0-255 for uint8, -128-127 for int8, 0-1 for bool)
 * 2. Find the two bins that contain the median elements using cumulative frequency
 * 3. Calculate median based on the positions found
 *
 * Time complexity: O(n)
 * Space complexity: O(k) for the frequency array (k = 256 for 8-bit types)
 */
template <typename A, typename T>
typename detail::SimpleArrayMixinCalculators<A, T>::value_type
detail::SimpleArrayMixinCalculators<A, T>::median_freq(small_vector<value_type> & sv) const
{
    SOLVCON_PROFILE_SCOPE("SimpleArray::median_freq()");

    const size_t n = sv.size();
    if (n == 0)
    {
        throw std::runtime_error("median_freq(): empty container");
    }

    uint32_t freq[256] = {}; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

    // Each branch indexes freq differently per element type; clang-tidy
    // cannot tell the type-dependent bodies apart in the template.
    // NOLINTBEGIN(bugprone-branch-clone)
    if constexpr (std::is_same_v<value_type, uint8_t>)
    {
        for (uint8_t const v : sv) { ++freq[v]; }
    }
    else if constexpr (std::is_same_v<value_type, int8_t>)
    {
        for (int8_t const v : sv) { ++freq[static_cast<unsigned>(static_cast<int>(v) + 128)]; }
    }
    else
    {
        for (bool const v : sv) { ++freq[v ? 1 : 0]; }
    }
    // NOLINTEND(bugprone-branch-clone)

    int b1, b2;
    find_two_bins(freq, n, b1, b2);

    if constexpr (std::is_same_v<value_type, uint8_t>)
    {
        const int m = (b1 + b2) / 2;
        return static_cast<value_type>(m);
    }
    else if constexpr (std::is_same_v<value_type, int8_t>)
    {
        const int v1 = b1 - 128;
        const int v2 = b2 - 128;
        return static_cast<value_type>((v1 + v2) / 2);
    }
    else
    {
        const uint32_t ones = freq[1];
        return static_cast<value_type>(ones * 2 >= n);
    }
}

/**
 * Perform matrix multiplication for SimpleArrays.
 * Leading batch axes follow NumPy broadcasting rules.
 */
template <typename A, typename T>
A SimpleArrayMixinCalculators<A, T>::matmul(A const & other) const
{
    auto const * athis = static_cast<A const *>(this);
    MatmulPlan plan = MatmulPlan::make(*athis, other);
    A output(plan.output_shape());
    MatmulExecutor<A> executor(std::move(plan), output, *athis, other);
    executor.execute();
    return output;
}

template <typename A, typename T>
A SimpleArrayMixinCalculators<A, T>::matmul(A const & other, MatmulKernel kernel) const
{
    auto const * athis = static_cast<A const *>(this);
    MatmulPlan plan = MatmulPlan::make(*athis, other);
    A output(plan.output_shape());
    MatmulExecutor<A> executor(std::move(plan), output, *athis, other);
    executor.execute(kernel);
    return output;
}

/**
 * Perform in-place matrix multiplication for SimpleArrays.
 * The result replaces the content of the current array.
 */
template <typename A, typename T>
A & SimpleArrayMixinCalculators<A, T>::imatmul(A const & other)
{
    auto athis = static_cast<A *>(this);
    A result = athis->matmul(other);
    *athis = std::move(result);

    return *athis;
}

/**
 * Find the two bins that correspond to the median values for frequency-based median calculation.
 * This function is used for small data types (uint8_t, int8_t, bool) where frequency counting
 * is more efficient than sorting.
 */
template <typename A, typename T>
void SimpleArrayMixinCalculators<A, T>::find_two_bins(const uint32_t * freq, size_t n, int & bin1, int & bin2)
{
    const size_t k1 = (n - 1) / 2;
    const size_t k2 = n / 2;

    uint32_t cumulative = 0;
    bin1 = -1;
    bin2 = -1;

    for (int i = 0; i < 256; ++i)
    {
        cumulative += freq[i];
        if (bin1 < 0 && cumulative > k1)
        {
            bin1 = i;
        }
        if (bin2 < 0 && cumulative > k2)
        {
            bin2 = i;
        }
        if (bin1 >= 0 && bin2 >= 0)
        {
            break;
        }
    }
}

/**
 * Order one value the way numpy sorts and searches it: a NaN goes after every
 * number and counts equal to another NaN, which the built-in comparison cannot
 * express because it answers false in both directions for a NaN. A complex
 * value carrying a NaN in either component goes past all the others as one
 * group, whatever its other component holds, and orders within that group
 * lexicographically like any other pair.
 */
template <typename V>
bool nan_aware_less(V const & lhs, V const & rhs)
{
    if constexpr (is_complex_v<V>)
    {
        bool const lhs_nan = std::isnan(lhs.real()) || std::isnan(lhs.imag());
        bool const rhs_nan = std::isnan(rhs.real()) || std::isnan(rhs.imag());
        if (lhs_nan != rhs_nan)
        {
            return rhs_nan;
        }
        if (!lhs_nan)
        {
            return lhs < rhs;
        }

        if (nan_aware_less(lhs.real(), rhs.real()))
        {
            return true;
        }
        if (nan_aware_less(rhs.real(), lhs.real()))
        {
            return false;
        }
        return nan_aware_less(lhs.imag(), rhs.imag());
    }
    else if constexpr (is_array_real_v<V>)
    {
        if (solvcon::isnan(rhs))
        {
            return !solvcon::isnan(lhs);
        }
        if (solvcon::isnan(lhs))
        {
            return false;
        }
        return lhs < rhs;
    }
    else
    {
        return lhs < rhs;
    }
}

struct NanAwareLess
{
    template <typename V>
    bool operator()(V const & lhs, V const & rhs) const { return nan_aware_less(lhs, rhs); }
}; /* end struct NanAwareLess */

template <typename V>
size_t search_bound(V const * first, V const * last, V const & value, SearchSide side)
{
    V const * const pos = (side == SearchSide::Left)
                              ? std::lower_bound(first, last, value, NanAwareLess{})
                              : std::upper_bound(first, last, value, NanAwareLess{});
    return static_cast<size_t>(pos - first);
}

/**
 * Answer the bound for a value that cannot precede the one answered at lo,
 * doubling the probe forward from there so the cost follows the distance
 * travelled rather than the size of the array.
 */
template <typename V>
size_t gallop_bound(V const * first, V const * last, V const & value, SearchSide side, size_t lo)
{
    auto const before_bound = [&value, side](V const & probe)
    { return (side == SearchSide::Left) ? nan_aware_less(probe, value) : !nan_aware_less(value, probe); };

    auto const size = static_cast<size_t>(last - first);
    size_t step = 1;
    size_t hi = lo;
    while (hi < size && before_bound(first[hi]))
    {
        lo = hi + 1;
        hi += step;
        step *= 2;
    }

    return lo + search_bound(first + lo, first + std::min(hi, size), value, side);
}

// TODO: every member here walks begin() to end(), ignoring stride(), so a
// strided view is sorted or searched as the wrong span. Reject a
// non-contiguous receiver the way argmin() does, across the whole mixin.
template <typename A, typename T>
class SimpleArrayMixinSort
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:

    using value_type = typename internal_types::value_type;

    void sort();
    SimpleArray<uint64_t> argsort();

    /**
     * Find the position at which a value keeps a sorted receiver sorted.
     *
     * The receiver must already be sorted under the order that sort() uses.
     * An unsorted receiver gives an unspecified position and does not raise.
     *
     * @param value The value to place.
     * @param side Left gives the first such position, Right the position
     *      after the last equal element.
     * @return The position, counted from begin().
     */
    size_t searchsorted(value_type const & value, SearchSide side = SearchSide::Left) const;

    /**
     * Find the position for every value of an operand array.
     *
     * The receiver must already be sorted under the order that sort() uses.
     * An unsorted receiver gives unspecified positions and does not raise.
     *
     * Each value is placed independently, so the operand needs no order. A
     * rising run only searches faster, by stepping forward from the previous
     * result.
     *
     * @param values The values to place, in one dimension and of this class.
     * @param side As for the scalar overload.
     * @return One position per value, in the operand's shape.
     */
    SimpleArray<uint64_t> searchsorted(A const & values, SearchSide side = SearchSide::Left) const;

    template <IntegralType I>
    A take_along_axis(SimpleArray<I> const & indices);
    template <IntegralType I>
    A take_along_axis_simd(SimpleArray<I> const & indices);

}; /* end class SimpleArrayMixinSort */

template <typename A, typename T>
void SimpleArrayMixinSort<A, T>::sort()
{
    auto athis = static_cast<A *>(this);
    detail::validate_1d(*athis, "sort");

    if constexpr (is_complex_v<value_type>)
    {
        // Complex numbers are sorted lexicographically by real and then imaginary parts.
        std::sort(athis->begin(), athis->end(), NanAwareLess{});
    }
    else if constexpr (is_array_real_v<value_type>)
    {
        // Partition the array into two parts: non-NaN values and NaN values.
        auto * const mid = std::partition(athis->begin(), athis->end(), [](value_type const & v)
                                          { return !solvcon::isnan(v); });
        std::sort(athis->begin(), mid);
    }
    else
    {
        // For integral types, we can use the default sort.
        std::sort(athis->begin(), athis->end());
    }
}

template <typename T, IntegralType I>
void indexed_copy(T * dest, T const * data, I const * begin, I const * const end); // NOLINT(readability-avoid-const-params-in-decls)

/// Find the first out-of-range value in C-contiguous indices.
template <IntegralType T>
T const * check_index_range(SimpleArray<T> const & indices, ssize_t max_idx);

template <typename A, typename T>
class SimpleArrayMixinSearch
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;
    using shape_type = typename internal_types::shape_type;

    ssize_t normalize_axis(ssize_t axis, char const * op) const;
    shape_type reduced_shape(ssize_t axis) const;
    static ssize_t unchecked_logical_offset(A const & array,
                                            shape_type const & idx);
    static ssize_t unchecked_buffer_index(A const & array,
                                          shape_type const & idx);

public:

    using value_type = typename internal_types::value_type;

    size_t argmin() const;
    size_t argmax() const;

    SimpleArray<uint64_t> argmin(ssize_t axis) const;
    SimpleArray<uint64_t> argmax(ssize_t axis) const;

    SimpleArray<uint64_t> argwhere() const;

    template <typename U>
    SimpleArray<U> where(SimpleArray<U> const & x, SimpleArray<U> const & y) const;

}; /* end class SimpleArrayMixinSearch */

template <typename A, typename T>
class SimpleArrayMixinMatrix
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:

    using value_type = typename internal_types::value_type;
    using shape_type = typename internal_types::shape_type;

    static A eye(ssize_t n)
    {
        validate_positive("eye", n);
        shape_type const shape{n, n};
        A result(shape, static_cast<value_type>(0));

        for (ssize_t i = 0; i < n; ++i)
        {
            result(i, i) = static_cast<value_type>(1);
        }

        return result;
    }

    static A scaled_eye(ssize_t n, value_type scale)
    {
        validate_positive("scaled_eye", n);
        shape_type const shape{n, n};
        A result(shape, static_cast<value_type>(0));

        for (ssize_t i = 0; i < n; ++i)
        {
            result(i, i) = scale;
        }

        return result;
    }

    A hermitian() const;

    A symmetrize() const
    {
        auto athis = static_cast<A const *>(this);
        validate_square("symmetrize");
        A result = *athis;
        if constexpr (is_complex_v<value_type>)
        {
            for (ssize_t i = 0; i < athis->shape(0); ++i)
            {
                for (ssize_t j = 0; j < athis->shape(1); ++j)
                {
                    result(i, j) = (result(i, j) + (*athis)(j, i).conj()) / static_cast<value_type>(2.0);
                }
            }
        }
        else
        {
            for (ssize_t i = 0; i < athis->shape(0); ++i)
            {
                for (ssize_t j = 0; j < athis->shape(1); ++j)
                {
                    result(i, j) = (result(i, j) + (*athis)(j, i)) / static_cast<value_type>(2.0);
                }
            }
        }
        return result;
    }

    value_type trace() const
    {
        auto athis = static_cast<A const *>(this);
        validate_square("trace");
        auto result = static_cast<value_type>(0);
        for (ssize_t i = 0; i < athis->shape(0); ++i)
        {
            result += (*athis)(i, i);
        }
        return result;
    }

    A pow(ssize_t n) const;

private:

    static void validate_positive(const char * operation_name, ssize_t n)
    {
        if (n <= 0)
        {
            throw std::invalid_argument(
                std::format("SimpleArray::{}(): size must be greater than 0, but got {}",
                            operation_name,
                            n));
        }
    }

    void validate_2d(const char * operation_name) const
    {
        auto athis = static_cast<A const *>(this);
        if (athis->ndim() != 2)
        {
            throw std::runtime_error(
                std::format("SimpleArray::{}(): operation requires 2D SimpleArray, "
                            "but got {}D SimpleArray",
                            operation_name,
                            athis->ndim()));
        }
    }

    void validate_square(const char * operation_name) const
    {
        auto athis = static_cast<A const *>(this);
        validate_2d(operation_name);
        if (athis->shape(0) != athis->shape(1))
        {
            throw std::runtime_error(
                std::format("SimpleArray::{}(): operation requires square SimpleArray, "
                            "but got {}x{} shape",
                            operation_name,
                            athis->shape(0),
                            athis->shape(1)));
        }
    }

}; /* end class SimpleArrayMixinMatrix */

template <typename A, typename T>
A SimpleArrayMixinMatrix<A, T>::hermitian() const
{
    auto const * athis = static_cast<A const *>(this);
    validate_2d("hermitian");
    A result = athis->conjugate();
    result.transpose();
    return result;
}

/**
 * Compute the matrix power A^n for a square SimpleArray and a non-negative
 * integer exponent. The exponentiation-by-squaring algorithm keeps the
 * number of matrix multiplications at O(log n). A^0 is the identity matrix.
 * Negative exponents are not supported because they require matrix
 * inversion.
 */
template <typename A, typename T>
A SimpleArrayMixinMatrix<A, T>::pow(ssize_t n) const
{
    auto const * athis = static_cast<A const *>(this);
    validate_square("pow");
    if (n < 0)
    {
        throw std::invalid_argument(
            std::format("SimpleArray::pow(): exponent must be non-negative, "
                        "but got {}",
                        n));
    }

    auto const dim = static_cast<ssize_t>(athis->shape(0));
    A result = eye(dim);
    if (n == 0)
    {
        return result;
    }

    // Exponentiation by squaring.  n is non-negative here, so scanning its
    // bits is well-defined.
    A base = *athis;
    while (n > 0)
    {
        if ((n & 1) != 0)
        {
            result.imatmul(base);
        }
        n >>= 1;
        if (n > 0)
        {
            base.imatmul(base);
        }
    }
    return result;
}

} /* end namespace detail */

// Tag type for explicit alignment constructor
struct with_alignment_t
{
}; /* end struct with_alignment_t */

/**
 * Simple array type for contiguous memory storage. Size does not change. The
 * copy semantics performs data copy. The move semantics invalidates the
 * existing memory buffer.
 *
 * @ingroup group_core
 */
template <typename T>
class SimpleArray
    : public detail::SimpleArrayMixinModifiers<SimpleArray<T>, T>
    , public detail::SimpleArrayMixinSum<SimpleArray<T>, T>
    , public detail::SimpleArrayMixinCalculators<SimpleArray<T>, T>
    , public detail::SimpleArrayMixinSort<SimpleArray<T>, T>
    , public detail::SimpleArrayMixinSearch<SimpleArray<T>, T>
    , public detail::SimpleArrayMixinMatrix<SimpleArray<T>, T>
{

private:

    using internal_types = detail::SimpleArrayInternalTypes<T>;

public:
    template <typename U>
    using rebind = SimpleArray<U>;
    using value_type = typename internal_types::value_type;
    using shape_type = typename internal_types::shape_type;
    using buffer_type = typename internal_types::buffer_type;

    enum class ArrayOrder : std::uint8_t
    {
        Unspecified = 0,
        CType = 1U << 0,
        FType = 1U << 1,
    };

    friend constexpr ArrayOrder operator|(ArrayOrder lhs, ArrayOrder rhs) noexcept
    {
        return static_cast<ArrayOrder>(std::to_underlying(lhs) | std::to_underlying(rhs));
    }

    friend constexpr ArrayOrder & operator|=(ArrayOrder & lhs, ArrayOrder rhs) noexcept
    {
        lhs = lhs | rhs;
        return lhs;
    }

    static constexpr size_t ITEMSIZE = sizeof(value_type);

    static constexpr size_t itemsize() { return ITEMSIZE; }

    /// Constructor with length and optional alignment
    /// @param length the length of the array in items
    /// @param alignment the memory alignment in bytes (default: 0, no special alignment, and valid values are 16, 32, and 64)
    explicit SimpleArray(ssize_t length, size_t alignment = 0)
        : SimpleArray(shape_type{length}, alignment, with_alignment_t{})
    {
    }

    template <InputIterator InputIt>
    SimpleArray(InputIt first, InputIt last, size_t alignment = 0)
        : SimpleArray(last - first, alignment)
    {
        std::copy(first, last, data());
    }

    // NOLINTNEXTLINE(modernize-pass-by-value)
    explicit SimpleArray(shape_type const & shape)
        : m_shape(shape)
        , m_stride(calc_stride(m_shape))
    {
        if (!m_shape.empty())
        {
            m_buffer = buffer_type::construct(static_cast<size_t>(storage_size(m_shape, m_stride)) * ITEMSIZE, 0);
            update_data_pointers();
        }
    }

    // NOLINTNEXTLINE(modernize-pass-by-value)
    SimpleArray(shape_type const & shape, size_t alignment, with_alignment_t const & /* unnamed argument for tagging */)
        : m_shape(shape)
        , m_stride(calc_stride(m_shape))
    {
        if (!m_shape.empty())
        {
            m_buffer = buffer_type::construct(static_cast<size_t>(storage_size(m_shape, m_stride)) * ITEMSIZE, alignment);
            update_data_pointers();
        }
    }

    SimpleArray(shape_type const & shape, value_type const & value, size_t alignment)
        : SimpleArray(shape, alignment, with_alignment_t{})
    {
        std::fill(begin(), end(), value);
    }

    SimpleArray(shape_type const & shape, value_type const & value)
        : SimpleArray(shape)
    {
        std::fill(begin(), end(), value);
    }

    explicit SimpleArray(std::vector<ssize_t> const & shape)
        : SimpleArray(shape_type(shape))
    {
    }

    SimpleArray(std::vector<ssize_t> const & shape, size_t alignment, with_alignment_t const & tag)
        : SimpleArray(shape_type(shape), alignment, tag)
    {
    }

    SimpleArray(std::vector<ssize_t> const & shape, value_type const & value, size_t alignment)
        : SimpleArray(shape_type(shape), value, alignment)
    {
    }

    SimpleArray(std::vector<ssize_t> const & shape, value_type const & value)
        : SimpleArray(shape_type(shape), value)
    {
    }

    explicit SimpleArray(std::shared_ptr<buffer_type> const & buffer)
    {
        if (buffer)
        {
            const size_t nitem = buffer->nbytes() / ITEMSIZE;
            if (buffer->nbytes() != nitem * ITEMSIZE)
            {
                throw std::runtime_error("SimpleArray: input buffer size must be divisible");
            }
            m_shape = shape_type{static_cast<ssize_t>(nitem)};
            m_stride = shape_type{1};
            m_buffer = buffer;
            update_data_pointers();
        }
        else
        {
            throw std::runtime_error("SimpleArray: buffer cannot be null");
        }
    }

    explicit SimpleArray(shape_type const & shape, std::shared_ptr<buffer_type> const & buffer)
        : SimpleArray(shape, buffer, 0)
    {
    }

    explicit SimpleArray(shape_type const & shape,
                         std::shared_ptr<buffer_type> const & buffer,
                         size_t data_offset)
        : SimpleArray(buffer)
    {
        if (buffer)
        {
            m_shape = shape;
            m_stride = calc_stride(m_shape);
            const size_t nbytes = static_cast<size_t>(storage_size(m_shape, m_stride)) * ITEMSIZE;
            if (data_offset % ITEMSIZE != 0)
            {
                throw std::runtime_error("SimpleArray: data offset must be divisible by item size");
            }
            if (data_offset > buffer->nbytes())
            {
                throw std::runtime_error(
                    std::format("SimpleArray: data offset {} exceeds buffer byte count {}",
                                data_offset,
                                buffer->nbytes()));
            }
            size_t const available_nbytes = buffer->nbytes() - data_offset;
            if (nbytes != available_nbytes)
            {
                throw std::runtime_error(
                    std::format("SimpleArray: shape byte count {} differs from available buffer byte count {} at data offset {}",
                                nbytes,
                                available_nbytes,
                                data_offset));
            }
            update_data_pointers(data_offset);
        }
    }

    explicit SimpleArray(shape_type const & shape,
                         shape_type const & stride,
                         std::shared_ptr<buffer_type> const & buffer,
                         ArrayOrder array_order)
        : SimpleArray(shape, stride, buffer, 0, array_order)
    {
    }

    explicit SimpleArray(shape_type const & shape,
                         shape_type const & stride,
                         std::shared_ptr<buffer_type> const & buffer,
                         size_t data_offset,
                         ArrayOrder array_order)
        : SimpleArray(shape, stride, buffer, data_offset)
    {
        if (has_order(array_order, ArrayOrder::CType))
        {
            check_c_contiguous(shape, stride);
        }
        if (has_order(array_order, ArrayOrder::FType))
        {
            check_f_contiguous(shape, stride);
        }
    }

    explicit SimpleArray(shape_type const & shape,
                         shape_type const & stride,
                         std::shared_ptr<buffer_type> const & buffer)
        : SimpleArray(shape, stride, buffer, 0)
    {
    }

    explicit SimpleArray(shape_type const & shape,
                         shape_type const & stride,
                         std::shared_ptr<buffer_type> const & buffer,
                         size_t data_offset)
        : SimpleArray(buffer)
    {
        if (buffer)
        {
            validate_layout(shape, stride, buffer->nbytes(), data_offset);
            m_shape = shape;
            m_stride = stride;
            update_data_pointers(data_offset);
        }
    }

    SimpleArray(std::initializer_list<T> init)
        : SimpleArray(init.size())
    {
        std::copy_n(init.begin(), init.size(), data());
    }

    SimpleArray()
        : SimpleArray(0)
    {
    }

    SimpleArray(SimpleArray const & other)
        : m_buffer(other.m_buffer ? other.m_buffer->clone() : nullptr)
        , m_shape(other.m_shape)
        , m_stride(other.m_stride)
        , m_nghost(other.m_nghost)
    {
        update_data_pointers(other.logical_data_offset());
    }

    SimpleArray(SimpleArray && other) noexcept
        : m_buffer(std::move(other.m_buffer))
        , m_shape(std::move(other.m_shape))
        , m_stride(std::move(other.m_stride))
        , m_logical_data(other.m_logical_data)
        , m_nghost(other.m_nghost)
        , m_body(other.m_body)
    {
    }

    SimpleArray & operator=(SimpleArray const & other)
    {
        if (this != &other)
        {
            if (m_buffer && other.m_buffer)
            {
                *m_buffer = *(other.m_buffer); // Size is checked inside.
                m_shape = other.m_shape;
                m_stride = other.m_stride;
                m_nghost = other.m_nghost;
                update_data_pointers(other.logical_data_offset());
            }
            else
            {
                SimpleArray(other).swap(*this);
            }
        }
        return *this;
    }

    SimpleArray & operator=(SimpleArray && other) noexcept
    {
        if (this != &other)
        {
            m_buffer = std::move(other.m_buffer);
            m_shape = std::move(other.m_shape);
            m_stride = std::move(other.m_stride);
            m_logical_data = other.m_logical_data;
            m_nghost = other.m_nghost;
            m_body = other.m_body;
        }
        return *this;
    }

    ~SimpleArray() = default;

    template <typename... Args>
    SimpleArray & remake(Args &&... args)
    {
        SimpleArray(std::forward<Args>(args)...).swap(*this);
        return *this;
    }

    static shape_type calc_stride(shape_type const & shape)
    {
        validate_shape(shape);
        shape_type stride(shape.size());
        if (!shape.empty())
        {
            stride[shape.size() - 1] = 1;
            for (size_t it = shape.size() - 1; it > 0; --it)
            {
                stride[it - 1] = stride[it] * shape[it];
            }
        }
        return stride;
    }

    static T * calc_body(T * data, shape_type const & stride, ssize_t nghost)
    {
        if (nullptr == data || stride.empty() || 0 == nghost)
        {
            // Do nothing.
        }
        else
        {
            shape_type idx(stride.size(), 0);
            idx[0] = nghost;
            data += buffer_offset(stride, idx);
        }
        return data;
    }

    explicit operator bool() const noexcept { return bool(m_buffer) && bool(*m_buffer); }

    size_t nbytes() const noexcept { return size() * ITEMSIZE; }
    /**
     * In the following numpy documentaions,
     * `size()` are calculated based on the number of the elements.
     * https://numpy.org/doc/2.2/reference/generated/numpy.ndarray.size.html
     * SimpleArray matchs the behavior of numpy.ndarray.
     */
    size_t size() const noexcept
    {
        ssize_t size = 1;
        for (size_t it = 0; it < m_shape.size(); ++it)
        {
            size *= m_shape[it];
        }
        return static_cast<size_t>(size);
    }

    /// Return the underlying buffer alignment in bytes. If no buffer or no alignment, return 0.
    size_t alignment() const noexcept { return m_buffer ? m_buffer->alignment() : 0; }

    using iterator = T *;
    using const_iterator = T const *;

    iterator begin() noexcept { return data(); }
    iterator end() noexcept { return data() + size(); }
    const_iterator begin() const noexcept { return data(); }
    const_iterator end() const noexcept { return data() + size(); }
    const_iterator cbegin() const noexcept { return begin(); }
    const_iterator cend() const noexcept { return end(); }

    value_type const & operator[](size_t it) const noexcept { return data(it); }
    value_type & operator[](size_t it) noexcept { return data(it); }

    value_type const & at(ssize_t it) const
    {
        shape_type const idx{normalize_index(it)};
        ssize_t const offset = buffer_offset(m_stride, idx);
        return *(logical_data() + offset);
    }
    value_type & at(ssize_t it)
    {
        shape_type const idx{normalize_index(it)};
        ssize_t const offset = buffer_offset(m_stride, idx);
        return *(logical_data() + offset);
    }

    value_type const & at(std::vector<ssize_t> const & idx) const { return at(shape_type(idx)); }
    value_type & at(std::vector<ssize_t> const & idx) { return at(shape_type(idx)); }

    value_type const & at(shape_type const & sidx) const
    {
        shape_type const idx = normalize_index(sidx);
        ssize_t const offset = buffer_offset(m_stride, idx);
        return *(logical_data() + offset);
    }
    value_type & at(shape_type const & sidx)
    {
        shape_type const idx = normalize_index(sidx);
        ssize_t const offset = buffer_offset(m_stride, idx);
        return *(logical_data() + offset);
    }

    ssize_t ndim() const noexcept { return static_cast<ssize_t>(m_shape.size()); }
    shape_type const & shape() const { return m_shape; }
    ssize_t shape(ssize_t it) const noexcept { return m_shape[it]; }
    ssize_t & shape(ssize_t it) noexcept { return m_shape[it]; }
    shape_type const & stride() const { return m_stride; }
    ssize_t stride(ssize_t it) const noexcept { return m_stride[it]; }
    ssize_t & stride(ssize_t it) noexcept { return m_stride[it]; }

    ssize_t nghost() const { return m_nghost; }
    ssize_t nbody() const { return m_shape.empty() ? 0 : m_shape[0] - m_nghost; }
    bool has_ghost() const { return m_nghost != 0; }
    void set_nghost(ssize_t nghost)
    {
        if (nghost < 0)
        {
            throw std::out_of_range(
                std::format("SimpleArray: cannot set negative nghost {}", nghost));
        }
        if (0 != nghost)
        {
            if (0 == ndim())
            {
                throw std::out_of_range(
                    std::format("SimpleArray: cannot set nghost {} > 0 to an empty array", nghost));
            }
            if (nghost > shape(0))
            {
                throw std::out_of_range(
                    std::format("SimpleArray: cannot set nghost {} > shape(0) {}",
                                nghost,
                                shape(0)));
            }
        }
        m_nghost = nghost;
        if (bool(*this))
        {
            m_body = calc_body(logical_data(), m_stride, m_nghost);
        }
    }

    /**
     * Reshape to a new shape, preserving the logical element order.
     *
     * Returns a zero-copy view when the source is C-contiguous and its
     * buffer holds exactly the logical elements; otherwise copies them in
     * C order into a new dense buffer, matching numpy's reshape(order='C').
     * Rejects an array with ghost cells, whose ghost/body split has no
     * well-defined element mapping.
     *
     * @param shape The new shape; its element count must match the source.
     * @return A view when zero-copy is possible, otherwise a copy.
     */
    template <typename U>
    SimpleArray<U> reshape(shape_type const & shape) const
    {
        if (has_ghost())
        {
            throw std::runtime_error(
                std::format("SimpleArray: cannot reshape an array with {} ghost cells", m_nghost));
        }
        validate_shape(shape);

        // numpy reshape keeps the type; we allow a cross-type reshape but only to a type of the same item size,
        // so the element count is what must match either way.
        if constexpr (!std::is_same_v<U, value_type>)
        {
            if (sizeof(U) != ITEMSIZE)
            {
                throw std::runtime_error(
                    std::format("SimpleArray: cannot reshape to a different item size {} vs {}", sizeof(U), ITEMSIZE));
            }
        }
        check_reshape_size(shape);

        // Reuse the buffer only when its logical region holds exactly the
        // logical element and is C-contiguous; otherwise the buffer order
        // differs from the logical order, so copy in C order instead.
        const size_t offset = logical_data_offset();
        const bool exact_buffer = m_buffer && m_buffer->nbytes() - offset == size() * ITEMSIZE;
        if (is_c_contiguous() && exact_buffer)
        {
            return SimpleArray<U>(shape, m_buffer, offset);
        }
        SimpleArray row_major(m_shape, calc_stride(m_shape), buffer_type::construct(nbytes()));
        detail::copy_logical_into(*this, row_major);
        return SimpleArray<U>(shape, row_major.m_buffer);
    }

    SimpleArray reshape(shape_type const & shape) const
    {
        return reshape<value_type>(shape);
    }

    SimpleArray reshape() const
    {
        return reshape(m_shape);
    }

    void swap(SimpleArray & other) noexcept
    {
        if (this != &other)
        {
            std::swap(m_buffer, other.m_buffer);
            std::swap(m_shape, other.m_shape);
            std::swap(m_stride, other.m_stride);
            std::swap(m_logical_data, other.m_logical_data);
            std::swap(m_nghost, other.m_nghost);
            std::swap(m_body, other.m_body);
        }
    }

    void transpose(bool copy = false);

    void transpose(shape_type const & axis, bool copy = false);

    SimpleArray transpose_copy() const;

    SimpleArray to_row_major() const;

    SimpleArray to_column_major() const;

    template <typename... Args>
    value_type const & operator()(Args... args) const { return *vptr(args...); }
    template <typename... Args>
    value_type & operator()(Args... args) { return *vptr(args...); }

    template <typename... Args>
    value_type const * vptr(Args... args) const { return m_body + buffer_offset(m_stride, args...); }
    template <typename... Args>
    value_type * vptr(Args... args) { return m_body + buffer_offset(m_stride, args...); }

    std::span<value_type> as_span()
    {
        return std::span<value_type>(data(), buffer().nbytes() / ITEMSIZE);
    }
    std::span<value_type const> as_span() const
    {
        return std::span<value_type const>(data(), buffer().nbytes() / ITEMSIZE);
    }

    template <size_t N>
    std::mdspan<value_type, std::dextents<ssize_t, N>, detail::SignedStrideLayout> as_mdspan();

    template <size_t N>
    std::mdspan<value_type const, std::dextents<ssize_t, N>, detail::SignedStrideLayout> as_mdspan() const;

    /* Backdoor */
    value_type const & data(size_t it) const { return data()[it]; }
    value_type & data(size_t it) { return data()[it]; }
    value_type const * data() const { return buffer().template data<value_type>(); }
    value_type * data() { return buffer().template data<value_type>(); }

    value_type const * logical_data() const { return m_logical_data; }
    value_type * logical_data() { return m_logical_data; }

    buffer_type const & buffer() const { return *m_buffer; }
    buffer_type & buffer() { return *m_buffer; }

    value_type const * body() const { return m_body; }
    value_type * body() { return m_body; }

    bool is_c_contiguous() const { return is_c_contiguous(m_shape, m_stride); }
    bool is_f_contiguous() const { return is_f_contiguous(m_shape, m_stride); }

private:
    size_t logical_data_offset() const;
    void update_data_pointers(size_t data_offset = 0);

    template <size_t N, size_t... I>
    detail::SignedStrideLayout::mapping<std::dextents<ssize_t, N>> make_mdspan_mapping_impl(
        std::index_sequence<I...>) const
    {
        return detail::SignedStrideLayout::mapping<std::dextents<ssize_t, N>>(
            std::dextents<ssize_t, N>(shape(I)...),
            std::array<ssize_t, N>{stride(I)...});
    }

    template <size_t N>
    detail::SignedStrideLayout::mapping<std::dextents<ssize_t, N>> make_mdspan_mapping() const
    {
        return make_mdspan_mapping_impl<N>(std::make_index_sequence<N>{});
    }

    static bool is_c_contiguous(shape_type const & shape,
                                shape_type const & stride)
    {
        if (std::ranges::contains(shape, 0))
        {
            return true;
        }
        ssize_t expected = 1;
        for (ssize_t i = static_cast<ssize_t>(shape.size()) - 1; i >= 0; --i)
        {
            if (stride[i] != expected && shape[i] > 1)
            {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }

    static bool is_f_contiguous(shape_type const & shape,
                                shape_type const & stride)
    {
        if (std::ranges::contains(shape, 0))
        {
            return true;
        }
        ssize_t expected = 1;
        for (size_t i = 0; i < shape.size(); ++i)
        {
            if (stride[i] != expected && shape[i] > 1)
            {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }

    static constexpr bool has_order(ArrayOrder orders, ArrayOrder order) noexcept
    {
        return (std::to_underlying(orders) & std::to_underlying(order)) != 0;
    }

    static void check_c_contiguous(shape_type const & shape,
                                   shape_type const & stride)
    {
        if (!is_c_contiguous(shape, stride))
        {
            throw std::runtime_error("SimpleArray: C contiguous stride must match shape and end with 1");
        }
    }

    static void check_f_contiguous(shape_type const & shape,
                                   shape_type const & stride)
    {
        if (!is_f_contiguous(shape, stride))
        {
            throw std::runtime_error("SimpleArray: F contiguous stride must match shape and start with 1");
        }
    }

    ssize_t normalize_index(ssize_t it) const
    {
        if (ndim() != 1)
        {
            throw std::out_of_range(
                std::format("SimpleArray::normalize_index(): "
                            "cannot use scalar index for {}-dimensional array",
                            ndim()));
        }
        auto const dim_length = static_cast<ssize_t>(shape(0));
        auto const ghost_offset = static_cast<ssize_t>(m_nghost);
        ssize_t const shifted_index = it + ghost_offset;

        // This overload handles scalar indexing, not slicing. Python sequence
        // indexing substitutes "len(s) + i" for a negative i and raises
        // "IndexError" when i is outside the sequence range. Therefore the
        // normalized index must satisfy 0 <= len(s) + i < len(s), so the valid
        // scalar interval is [-len(s), len(s)).
        // https://docs.python.org/3/library/stdtypes.html#common-sequence-operations
        if (shifted_index < -dim_length)
        {
            throw std::out_of_range(
                std::format("SimpleArray: index {} < -nghost - shape[0]: {}",
                            it,
                            -dim_length - ghost_offset));
        }
        if (shifted_index >= dim_length)
        {
            throw std::out_of_range(
                std::format("SimpleArray: index {} >= {} (shape[0]: {} - nghost: {})",
                            it,
                            dim_length - ghost_offset,
                            shape(0),
                            m_nghost));
        }
        return to_nonnegative_index(shifted_index, dim_length);
    }

    shape_type normalize_index(shape_type const & idx) const
    {
        auto index2string = [&idx]() -> std::string
        {
            if (idx.empty())
            {
                return "[]";
            }
            std::string result = "[";
            for (size_t it = 0; it < idx.size(); ++it)
            {
                if (it > 0)
                {
                    result += ", ";
                }
                result += std::to_string(idx[it]);
            }
            result += "]";
            return result;
        };

        // Test for the "index shape".
        if (idx.empty())
        {
            throw std::out_of_range("SimpleArray::normalize_index(): empty index");
        }
        if (idx.size() != m_shape.size())
        {
            throw std::out_of_range(
                std::format("SimpleArray: dimension of input indices {} != array dimension {}",
                            index2string(),
                            m_shape.size()));
        }

        shape_type normalized(idx.size());
        for (size_t dim = 0; dim < m_shape.size(); ++dim)
        {
            ssize_t const dim_length = m_shape[dim];
            ssize_t ghost_offset = 0;
            if (dim == 0)
            {
                ghost_offset = static_cast<ssize_t>(m_nghost);
            }
            ssize_t const shifted_index = idx[dim] + ghost_offset;
            if (shifted_index < -dim_length)
            {
                if (dim == 0)
                {
                    throw std::out_of_range(
                        std::format("SimpleArray: dim 0 in {} < -nghost - shape[0]: {}",
                                    index2string(),
                                    -dim_length - ghost_offset));
                }
                throw std::out_of_range(std::format("SimpleArray: dim {} in {} < 0",
                                                    dim,
                                                    index2string()));
            }
            if (shifted_index >= dim_length)
            {
                if (dim == 0)
                {
                    throw std::out_of_range(
                        std::format("SimpleArray: dim 0 in {} >= nbody: {} (shape[0]: {} - nghost: {})",
                                    index2string(),
                                    dim_length - ghost_offset,
                                    m_shape[0],
                                    nghost()));
                }
                throw std::out_of_range(
                    std::format("SimpleArray: dim {} in {} >= shape[{}]: {}",
                                dim,
                                index2string(),
                                dim,
                                m_shape[dim]));
            }
            normalized[dim] = to_nonnegative_index(shifted_index, dim_length);
        }
        return normalized;
    }

    static ssize_t to_nonnegative_index(ssize_t index, ssize_t length)
    {
        if (index < 0)
        {
            index += length;
        }
        return index;
    }

    static void validate_shape(shape_type const & shape)
    {
        for (ssize_t const dim : shape)
        {
            if (dim < 0)
            {
                throw std::out_of_range(
                    std::format("SimpleArray: shape dimension must be non-negative, but got {}", dim));
            }
        }
    }

    static void validate_layout(shape_type const & shape,
                                shape_type const & stride,
                                size_t buffer_nbytes,
                                size_t data_offset);

    static ssize_t storage_size(shape_type const & shape, shape_type const & stride)
    {
        if (shape.empty())
        {
            return 0;
        }
        return shape[0] * stride[0];
    }

    /// Reject a target shape whose element count differs from the source.
    void check_reshape_size(shape_type const & shape) const
    {
        ssize_t target = 1;
        for (ssize_t const dim : shape)
        {
            target *= dim;
        }
        if (static_cast<size_t>(target) != size())
        {
            throw std::runtime_error(
                std::format("SimpleArray: cannot reshape size {} into size {}", size(), target));
        }
    }

    /// Contiguous data buffer for the array.
    std::shared_ptr<buffer_type> m_buffer;
    /// Each element in this vector is the number of element in the
    /// corresponding dimension.
    shape_type m_shape;
    /// Each element in this vector is the number of elements (not number of
    /// bytes) to skip for advancing an index in the corresponding dimension.
    shape_type m_stride;

    /// Pointer to the array's logical origin within the buffer.
    value_type * m_logical_data = nullptr;
    ssize_t m_nghost = 0;
    value_type * m_body = nullptr;
}; /* end class SimpleArray */

template <typename T>
template <size_t N>
std::mdspan<typename SimpleArray<T>::value_type, std::dextents<ssize_t, N>, detail::SignedStrideLayout>
SimpleArray<T>::as_mdspan()
{
    if (ndim() != N)
    {
        throw std::out_of_range(
            std::format("SimpleArray::as_mdspan: rank {} does not match ndim() {}", N, ndim()));
    }
    auto const mapping = make_mdspan_mapping<N>();
    value_type * data_handle = logical_data();
    if (data_handle)
    {
        data_handle -= mapping.origin_offset();
    }
    return std::mdspan<value_type, std::dextents<ssize_t, N>, detail::SignedStrideLayout>(data_handle, mapping);
}

template <typename T>
template <size_t N>
std::mdspan<typename SimpleArray<T>::value_type const, std::dextents<ssize_t, N>, detail::SignedStrideLayout>
SimpleArray<T>::as_mdspan() const
{
    if (ndim() != N)
    {
        throw std::out_of_range(
            std::format("SimpleArray::as_mdspan: rank {} does not match ndim() {}", N, ndim()));
    }
    auto const mapping = make_mdspan_mapping<N>();
    value_type const * data_handle = logical_data();
    if (data_handle)
    {
        data_handle -= mapping.origin_offset();
    }
    return std::mdspan<value_type const, std::dextents<ssize_t, N>, detail::SignedStrideLayout>(data_handle, mapping);
}

template <typename T>
size_t SimpleArray<T>::logical_data_offset() const
{
    if (!m_logical_data)
    {
        return 0;
    }
    value_type const * data_ptr = m_buffer->template data<value_type>();
    return static_cast<size_t>(m_logical_data - data_ptr) * ITEMSIZE;
}

template <typename T>
void SimpleArray<T>::update_data_pointers(size_t data_offset)
{
    value_type * data_ptr = m_buffer ? m_buffer->template data<value_type>() : nullptr;
    m_logical_data = data_ptr ? data_ptr + data_offset / ITEMSIZE : nullptr;
    m_body = calc_body(m_logical_data, m_stride, m_nghost);
}

template <typename T>
void SimpleArray<T>::validate_layout(shape_type const & shape,
                                     shape_type const & stride,
                                     size_t buffer_nbytes,
                                     size_t data_offset)
{
    validate_shape(shape);
    if (shape.size() != stride.size())
    {
        throw std::runtime_error("SimpleArray: shape and stride size mismatch");
    }
    if (data_offset % ITEMSIZE != 0)
    {
        throw std::runtime_error("SimpleArray: data offset must be divisible by item size");
    }
    if (data_offset > buffer_nbytes)
    {
        throw std::runtime_error("SimpleArray: data offset exceeds buffer size");
    }

    ssize_t min_offset = 0;
    ssize_t max_offset = 0;
    for (size_t it = 0; it < shape.size(); ++it)
    {
        if (shape[it] == 0)
        {
            return;
        }
        ssize_t const axis_offset = (shape[it] - 1) * stride[it];
        if (axis_offset < 0)
        {
            min_offset += axis_offset;
        }
        else
        {
            max_offset += axis_offset;
        }
    }

    auto const data_item_offset = static_cast<ssize_t>(data_offset / ITEMSIZE);
    auto const buffer_nitem = static_cast<ssize_t>(buffer_nbytes / ITEMSIZE);
    if (data_item_offset + min_offset < 0 || data_item_offset + max_offset >= buffer_nitem)
    {
        throw std::runtime_error("SimpleArray: shape and stride exceed buffer storage");
    }
}

template <typename A, typename T>
void detail::SimpleArrayMixinCalculators<A, T>::validate_same_shape(
    A const & other, char const * op) const
{
    auto const * athis = static_cast<A const *>(this);
    if (athis->shape() != other.shape())
    {
        throw std::invalid_argument(std::format(
            "SimpleArray::{}(): shape mismatch: this={} other={}",
            op,
            format_shape(athis->shape()),
            format_shape(other.shape())));
    }
}

template <typename A, typename T>
template <typename Cmp>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::compare_with(
    A const & other, Cmp cmp, char const * op) const
{
    auto const * athis = static_cast<A const *>(this);
    validate_same_shape(other, op);
    SimpleArray<bool> ret(athis->shape());
    const value_type * ptr = athis->begin();
    const value_type * const end = athis->end();
    const value_type * other_ptr = other.begin();
    bool * ret_ptr = ret.begin();
    while (ptr < end)
    {
        *ret_ptr = cmp(*ptr, *other_ptr);
        ++ptr;
        ++other_ptr;
        ++ret_ptr;
    }
    return ret;
}

template <typename A, typename T>
template <typename Cmp>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::compare_with(
    value_type scalar, Cmp cmp) const
{
    auto const * athis = static_cast<A const *>(this);
    SimpleArray<bool> ret(athis->shape());
    const value_type * ptr = athis->begin();
    const value_type * const end = athis->end();
    bool * ret_ptr = ret.begin();
    while (ptr < end)
    {
        *ret_ptr = cmp(*ptr, scalar);
        ++ptr;
        ++ret_ptr;
    }
    return ret;
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::eq(A const & other) const
{
    return compare_with(other, std::equal_to<>{}, "eq");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::eq(value_type scalar) const
{
    return compare_with(scalar, std::equal_to<>{});
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::ne(A const & other) const
{
    return compare_with(other, std::not_equal_to<>{}, "ne");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::ne(value_type scalar) const
{
    return compare_with(scalar, std::not_equal_to<>{});
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::lt(A const & other) const
{
    return compare_with(other, std::less<>{}, "lt");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::lt(value_type scalar) const
{
    return compare_with(scalar, std::less<>{});
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::le(A const & other) const
{
    return compare_with(other, std::less_equal<>{}, "le");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::le(value_type scalar) const
{
    return compare_with(scalar, std::less_equal<>{});
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::gt(A const & other) const
{
    return compare_with(other, std::greater<>{}, "gt");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::gt(value_type scalar) const
{
    return compare_with(scalar, std::greater<>{});
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::ge(A const & other) const
{
    return compare_with(other, std::greater_equal<>{}, "ge");
}

template <typename A, typename T>
SimpleArray<bool> detail::SimpleArrayMixinCalculators<A, T>::ge(value_type scalar) const
{
    return compare_with(scalar, std::greater_equal<>{});
}

/**
 * @brief Type-erased element-copy kernels over a pair of ConcreteBuffers.
 *
 * @details
 *      Non-template helper bundling the family of physical copy kernels that
 *      detail::copy_logical_into routes to.  Construction binds source
 *      and destination ConcreteBuffers together with the layout metadata
 *      (shape, element-unit strides, itemsize); each member function selects a
 *      specific kernel.  Picking the kernel that suits the stride and
 *      contiguity is the caller's job.
 */
class SimpleArrayCopier
{

public:

    using shape_type = detail::shape_type;
    using buffer_type = ConcreteBuffer;

    SimpleArrayCopier(
        buffer_type const & src_buffer,
        ssize_t src_body_offset,
        shape_type const & src_stride,
        buffer_type & dst_buffer,
        ssize_t dst_body_offset,
        shape_type const & dst_stride,
        shape_type const & shape,
        size_t itemsize);

    SimpleArrayCopier() = delete;
    SimpleArrayCopier(SimpleArrayCopier const &) = delete;
    SimpleArrayCopier(SimpleArrayCopier &&) = delete;
    SimpleArrayCopier & operator=(SimpleArrayCopier const &) = delete;
    SimpleArrayCopier & operator=(SimpleArrayCopier &&) = delete;
    ~SimpleArrayCopier() = default;

    void memcpy() const;
    void tiled_2d() const;
    void tiled_nd() const;
    void naive() const;

private:

    int8_t const * m_src;
    int8_t * m_dst;
    shape_type const & m_shape;
    shape_type const & m_src_stride;
    shape_type const & m_dst_stride;
    size_t m_itemsize;

}; /* end class SimpleArrayCopier */

/**
 * @brief Transpose by reversing all axes in place.
 *
 * @param copy
 *      When false (default), perform a view-only flip.  When true, replace the
 *      buffer with a freshly allocated C-contiguous one holding the physically
 *      transposed contents.
 */
template <typename T>
void SimpleArray<T>::transpose(bool copy)
{
    if (!copy)
    {
        std::reverse(m_shape.begin(), m_shape.end());
        std::reverse(m_stride.begin(), m_stride.end());
        return;
    }
    SimpleArray tc = transpose_copy();
    swap(tc);
}

/**
 * @brief Transpose with axes permuted by the given index vector in place.
 *
 * @param axis
 *      Permutation: the i-th new axis is sourced from the `axis[i]`-th old
 *      axis.  Must be a valid permutation of `[0, ndim)`.
 * @param copy
 *      When false (default), perform a view-only permutation of the metadata.
 *      When true, physically permute contents into a freshly allocated
 *      C-contiguous buffer.
 */
template <typename T>
void SimpleArray<T>::transpose(shape_type const & axis, bool copy)
{
    // Build the permuted shape and stride by gathering each axis from the
    // source.  It is needed by both view-only and with-copy transpose.
    if (axis.size() != m_shape.size())
    {
        throw std::runtime_error("SimpleArray::transpose: axis size mismatch");
    }
    small_vector<bool> seen(m_shape.size(), false);
    shape_type new_shape(m_shape.size());
    shape_type new_stride(m_stride.size());
    for (ssize_t it = 0; it < ndim(); ++it)
    {
        if (axis[it] < 0 || axis[it] >= ndim())
        {
            throw std::runtime_error("SimpleArray::transpose: axis out of range");
        }
        if (seen[axis[it]])
        {
            throw std::runtime_error("SimpleArray::transpose: axis already set");
        }
        seen[axis[it]] = true;
        new_shape[it] = m_shape[axis[it]];
        new_stride[it] = m_stride[axis[it]];
    }
    if (!copy)
    {
        // View-only flip: install the permuted metadata in place.
        m_shape = new_shape;
        m_stride = new_stride;
        return;
    }
    // Deep-copy path: 1. stage a strided view with the permuted shape/stride.
    SimpleArray const view(new_shape, new_stride, m_buffer, logical_data_offset());
    SimpleArray out(new_shape, calc_stride(new_shape), buffer_type::construct(nbytes()));
    // 2. Use the same helper to keep the iteration logic the same as the other
    // deep-copy variants.
    detail::copy_logical_into(view, out);
    swap(out);
}

/**
 * @brief Transpose with a fresh C-contiguous array returned.
 *
 * @details
 *      The column-major byte layout against the original shape is structurally
 *      identical to the C-contiguous byte layout of a transposed array.
 *
 * @return Freshly allocated C-contiguous SimpleArray with reversed axes.
 */
template <typename T>
SimpleArray<T> SimpleArray<T>::transpose_copy() const
{
    // 0-D and 1-D arrays have no axes to reverse; a plain clone suffices.
    if (m_shape.size() <= 1)
    {
        return SimpleArray(*this);
    }
    // Use to_column_major() to copy the array and then flip the shape and
    // stride back.
    SimpleArray out = to_column_major();
    std::reverse(out.m_shape.begin(), out.m_shape.end());
    std::reverse(out.m_stride.begin(), out.m_stride.end());
    return out;
}

/**
 * @brief
 *      Return a fresh C-contiguous (row-major) array with the same logical
 *      shape and values as `*this`.
 *
 * @details
 *      Clones the buffer when the source is already C-contiguous; otherwise
 *      allocates a fresh buffer and copies element-wise.
 *
 * @return Freshly allocated C-contiguous SimpleArray.
 */
template <typename T>
SimpleArray<T> SimpleArray<T>::to_row_major() const
{
    if (is_c_contiguous())
    {
        return SimpleArray(*this);
    }
    SimpleArray out(m_shape);
    detail::copy_logical_into(*this, out);
    return out;
}

/**
 * @brief
 *      Return a fresh F-contiguous (column-major) array with the same logical
 *      shape and values as `*this`.
 *
 * @details
 *      Clones the buffer when the source is already F-contiguous; otherwise
 *      allocates a fresh buffer with F-contiguous strides and copies
 *      element-wise.
 *
 * @return Freshly allocated F-contiguous SimpleArray.
 */
template <typename T>
SimpleArray<T> SimpleArray<T>::to_column_major() const
{
    // Empty shape or already-F-contiguous source: a buffer clone is enough.
    if (m_shape.empty())
    {
        return SimpleArray(*this);
    }
    if (is_f_contiguous())
    {
        return SimpleArray(*this);
    }
    // Compute column-major strides: the fastest-varying axis is the leading
    // one (stride[0] == 1).
    shape_type fstride(m_shape.size());
    fstride[0] = 1;
    for (size_t i = 1; i < m_shape.size(); ++i)
    {
        fstride[i] = fstride[i - 1] * m_shape[i - 1];
    }
    // Calculate buffer size.
    ssize_t nelem = 1;
    for (ssize_t const s : m_shape)
    {
        nelem *= s;
    }
    // Create a fresh array, copy, and return.
    auto buf = buffer_type::construct(static_cast<size_t>(nelem) * ITEMSIZE, 0);
    SimpleArray out(m_shape, fstride, buf);
    detail::copy_logical_into(*this, out);
    return out;
}

template <typename T>
void detail::copy_logical_into(SimpleArray<T> const & source, SimpleArray<T> & destination)
{
    if (source.size() == 0 || source.logical_data() == nullptr)
    {
        return;
    }
    constexpr auto ITEMSIZE = static_cast<ssize_t>(SimpleArray<T>::ITEMSIZE);
    auto const src_offset = (source.logical_data() - source.data()) * ITEMSIZE;
    auto const dst_offset = (destination.logical_data() - destination.data()) * ITEMSIZE;
    SimpleArrayCopier const copier(
        source.buffer(),
        src_offset,
        source.stride(),
        destination.buffer(),
        dst_offset,
        destination.stride(),
        source.shape(),
        ITEMSIZE);
    if (source.stride() == destination.stride() && (source.is_c_contiguous() || source.is_f_contiguous()))
    {
        copier.memcpy();
        return;
    }
    if (source.ndim() == 2)
    {
        copier.tiled_2d();
        return;
    }
    copier.tiled_nd();
}

template <typename A, typename T>
SimpleArray<uint64_t> detail::SimpleArrayMixinSort<A, T>::argsort()
{
    auto athis = static_cast<A *>(this);
    detail::validate_1d(*athis, "argsort");

    SimpleArray<uint64_t> ret(athis->shape());

    { // Return array initialization
        uint64_t cnt = 0;
        std::for_each(ret.begin(), ret.end(), [&cnt](uint64_t & v)
                      { v = cnt++; });
    }

    // Index from begin(), the range that sort() and take_along_axis() work on.
    // body() skips the ghost part while the indices in ret do not, so a ghosted
    // array would run past the buffer.
    value_type const * buf = athis->begin();
    // Break ties by position to keep the order of equal values deterministic.
    auto cmp = [buf](uint64_t a, uint64_t b)
    {
        if (nan_aware_less(buf[a], buf[b]))
        {
            return true;
        }
        if (nan_aware_less(buf[b], buf[a]))
        {
            return false;
        }
        return a < b;
    };
    std::sort(ret.begin(), ret.end(), cmp);
    return ret;
}

template <typename A, typename T>
size_t detail::SimpleArrayMixinSort<A, T>::searchsorted(value_type const & value, SearchSide side) const
{
    auto const * athis = static_cast<A const *>(this);
    detail::validate_1d(*athis, "searchsorted");
    return search_bound(athis->begin(), athis->end(), value, side);
}

template <typename A, typename T>
SimpleArray<uint64_t> detail::SimpleArrayMixinSort<A, T>::searchsorted(A const & values, SearchSide side) const
{
    auto const * athis = static_cast<A const *>(this);
    detail::validate_1d(*athis, "searchsorted");
    detail::validate_1d(values, "searchsorted", "value array");

    value_type const * const first = athis->begin();
    value_type const * const last = athis->end();
    SimpleArray<uint64_t> ret(values.shape());
    value_type const * src = values.begin();
    uint64_t * dst = ret.begin();

    // Values keep rising until the first drop, and both bounds rise with
    // them, so each search can gallop forward from the previous result.
    for (size_t lo = 0; src < values.end(); ++src, ++dst)
    {
        if (src != values.begin() && nan_aware_less(*src, src[-1]))
        {
            break;
        }
        lo = gallop_bound(first, last, *src, side, lo);
        *dst = static_cast<uint64_t>(lo);
    }

    // The rising run has ended, so each remaining value takes a full binary
    // search over the whole receiver.
    for (; src < values.end(); ++src, ++dst)
    {
        *dst = static_cast<uint64_t>(search_bound(first, last, *src, side));
    }
    return ret;
}

template <typename A, typename T>
template <IntegralType I>
A detail::SimpleArrayMixinSort<A, T>::take_along_axis(SimpleArray<I> const & indices)
{
    auto athis = static_cast<A *>(this);
    detail::validate_1d(*athis, "take_along_axis");
    if (indices.size() == 0 || indices.logical_data() == nullptr)
    {
        return A(indices.shape());
    }
    I const * first = indices.logical_data();
    std::optional<SimpleArray<I>> row_major;
    if (!indices.is_c_contiguous())
    {
        row_major.emplace(indices.to_row_major());
        first = row_major->logical_data();
    }

    I const * const last = first + indices.size();
    ssize_t const max_idx = athis->shape()[0];
    for (I const * src = first; src != last; ++src)
    {
        if (std::cmp_less(*src, 0) || std::cmp_greater_equal(*src, max_idx))
        {
            throw std::out_of_range(
                std::format("SimpleArray::take_along_axis(): "
                            "indices{} is {}, which is out of range of the array size {}",
                            format_flat_index(indices.shape(), src - first),
                            *src,
                            max_idx));
        }
    }

    // The shape-only constructor leaves rank-zero arrays without storage.
    A ret = indices.shape().empty()
                ? A(indices.shape(), indices.stride(), ConcreteBuffer::construct(sizeof(T)))
                : A(indices.shape());
    T const * data = athis->begin();
    T * dst = ret.begin();
    for (I const * src = first; src != last; ++src, ++dst)
    {
        T const * valp = data + static_cast<ssize_t>(*src);
        *dst = *valp;
    }
    return ret;
}

template <typename A, typename T>
ssize_t detail::SimpleArrayMixinSearch<A, T>::normalize_axis(ssize_t axis, char const * op) const
{
    auto const * athis = static_cast<A const *>(this);
    ssize_t const ndim = athis->ndim();

    if (axis < 0)
    {
        axis += ndim;
    }
    if (axis < 0 || axis >= ndim)
    {
        throw std::invalid_argument(std::format(
            "SimpleArray::{}(): axis {} is out of bounds for array of dimension {}",
            op,
            axis,
            ndim));
    }
    if (athis->shape(axis) == 0)
    {
        throw std::invalid_argument(std::format(
            "SimpleArray::{}(): axis {} has size 0, cannot compute",
            op,
            axis));
    }

    return axis;
}

template <typename A, typename T>
typename detail::SimpleArrayMixinSearch<A, T>::shape_type
detail::SimpleArrayMixinSearch<A, T>::reduced_shape(ssize_t axis) const
{
    auto const * athis = static_cast<A const *>(this);

    shape_type result_shape;
    for (ssize_t dim = 0; dim < athis->ndim(); ++dim)
    {
        if (dim != axis)
        {
            result_shape.push_back(athis->shape(dim));
        }
    }

    return result_shape;
}

template <typename A, typename T>
ssize_t detail::SimpleArrayMixinSearch<A, T>::unchecked_logical_offset(A const & array, shape_type const & idx)
{
    ssize_t offset = 0;
    for (ssize_t dim = 0; dim < array.ndim(); ++dim)
    {
        ssize_t const lower = IndexRange::index_from_offset(array, dim, 0);
        offset += (idx[dim] - lower) * array.stride(dim);
    }
    return offset;
}

template <typename A, typename T>
ssize_t detail::SimpleArrayMixinSearch<A, T>::unchecked_buffer_index(A const & array, shape_type const & idx)
{
    auto const origin = static_cast<ssize_t>(array.logical_data() - array.data());
    return origin + unchecked_logical_offset(array, idx);
}

template <typename A, typename T>
size_t detail::SimpleArrayMixinSearch<A, T>::argmin() const
{
    auto athis = static_cast<A const *>(this);

    if (athis->size() == 0)
    {
        throw std::invalid_argument("SimpleArray::argmin(): "
                                    "attempt to get argmin of an empty sequence");
    }

    if (athis->is_c_contiguous())
    {
        value_type const * ptr = athis->logical_data();
        value_type min_value = ptr[0];
        size_t min_index = 0;
        size_t const size = athis->size();

        for (size_t i = 1; i < size; ++i)
        {
            value_type const current_value = ptr[i];

            if constexpr (is_array_real_v<value_type>)
            {
                if (solvcon::isnan(current_value))
                {
                    return i;
                }
            }
            if (current_value < min_value)
            {
                min_value = current_value;
                min_index = i;
            }
        }
        return min_index;
    }

    auto const range = IndexRange(*athis);
    shape_type idx = range.first();

    value_type const * ptr = athis->logical_data();
    value_type min_value = *(ptr + unchecked_logical_offset(*athis, idx));
    size_t min_index = 0;
    size_t flat_index = 0;

    do
    {
        value_type const current_value = *(ptr + unchecked_logical_offset(*athis, idx));

        if constexpr (is_array_real_v<value_type>)
        {
            if (solvcon::isnan(current_value))
            {
                return flat_index;
            }
        }
        if (current_value < min_value)
        {
            min_value = current_value;
            min_index = flat_index;
        }
        ++flat_index;
    } while (range.next(idx));

    return min_index;
}

template <typename A, typename T>
size_t detail::SimpleArrayMixinSearch<A, T>::argmax() const
{
    auto athis = static_cast<A const *>(this);

    if (athis->size() == 0)
    {
        throw std::invalid_argument("SimpleArray::argmax(): "
                                    "attempt to get argmax of an empty sequence");
    }

    if (athis->is_c_contiguous())
    {
        value_type const * ptr = athis->logical_data();
        value_type max_value = ptr[0];
        size_t max_index = 0;
        size_t const size = athis->size();

        for (size_t i = 1; i < size; ++i)
        {
            value_type const current_value = ptr[i];

            if constexpr (is_array_real_v<value_type>)
            {
                if (solvcon::isnan(current_value))
                {
                    return i;
                }
            }
            if (current_value > max_value)
            {
                max_value = current_value;
                max_index = i;
            }
        }
        return max_index;
    }

    auto const range = IndexRange(*athis);
    shape_type idx = range.first();

    value_type const * ptr = athis->logical_data();
    value_type max_value = *(ptr + unchecked_logical_offset(*athis, idx));
    size_t max_index = 0;
    size_t flat_index = 0;

    do
    {
        value_type const current_value = *(ptr + unchecked_logical_offset(*athis, idx));

        if constexpr (is_array_real_v<value_type>)
        {
            if (solvcon::isnan(current_value))
            {
                return flat_index;
            }
        }
        if (current_value > max_value)
        {
            max_value = current_value;
            max_index = flat_index;
        }
        ++flat_index;
    } while (range.next(idx));

    return max_index;
}

template <typename A, typename T>
SimpleArray<uint64_t> detail::SimpleArrayMixinSearch<A, T>::argmin(ssize_t axis) const
{
    auto athis = static_cast<A const *>(this);

    axis = normalize_axis(axis, "argmin");
    if (athis->ndim() == 1)
    {
        throw std::invalid_argument(
            "SimpleArray::argmin(axis): use argmin() for a 1D array");
    }
    SimpleArray<uint64_t> result(reduced_shape(axis));

    if (result.size() == 0)
    {
        return result;
    }

    auto const out_range = IndexRange(result);
    shape_type out_idx = out_range.first();
    ssize_t const axis_stride = athis->stride(axis);
    size_t output_index = 0;

    do
    {
        shape_type in_idx(athis->ndim(), 0);

        for (ssize_t dim = 0, out_dim = 0; dim < athis->ndim(); ++dim)
        {
            if (dim == axis)
            {
                continue;
            }

            in_idx[dim] = IndexRange::index_from_offset(*athis, dim, out_idx[out_dim++]);
        }

        in_idx[axis] = IndexRange::index_from_offset(*athis, axis, 0);
        ssize_t const input_index = unchecked_buffer_index(*athis, in_idx);
        value_type min_value = (*athis)[static_cast<size_t>(input_index)];
        uint64_t min_index = 0;

        for (ssize_t i = 1; i < athis->shape(axis); ++i)
        {
            ssize_t const current_index = input_index + i * axis_stride;
            value_type const current_value = (*athis)[static_cast<size_t>(current_index)];
            if constexpr (is_array_real_v<value_type>)
            {
                if (solvcon::isnan(current_value))
                {
                    min_index = static_cast<uint64_t>(i);
                    break;
                }
            }
            if (current_value < min_value)
            {
                min_value = current_value;
                min_index = static_cast<uint64_t>(i);
            }
        }
        result[output_index++] = min_index;
    } while (out_range.next(out_idx));

    return result;
}

template <typename A, typename T>
SimpleArray<uint64_t> detail::SimpleArrayMixinSearch<A, T>::argmax(ssize_t axis) const
{
    auto athis = static_cast<A const *>(this);

    axis = normalize_axis(axis, "argmax");

    if (athis->ndim() == 1)
    {
        throw std::invalid_argument(
            "SimpleArray::argmax(axis): use argmax() for a 1D array");
    }

    SimpleArray<uint64_t> result(reduced_shape(axis));

    if (result.size() == 0)
    {
        return result;
    }

    auto const out_range = IndexRange(result);
    shape_type out_idx = out_range.first();
    ssize_t const axis_stride = athis->stride(axis);
    size_t output_index = 0;

    do
    {
        shape_type in_idx(athis->ndim(), 0);

        for (ssize_t dim = 0, out_dim = 0; dim < athis->ndim(); ++dim)
        {
            if (dim == axis)
            {
                continue;
            }

            in_idx[dim] = IndexRange::index_from_offset(*athis, dim, out_idx[out_dim++]);
        }

        in_idx[axis] = IndexRange::index_from_offset(*athis, axis, 0);
        ssize_t const input_index = unchecked_buffer_index(*athis, in_idx);
        value_type max_value = (*athis)[static_cast<size_t>(input_index)];
        uint64_t max_index = 0;

        for (ssize_t i = 1; i < athis->shape(axis); ++i)
        {
            ssize_t const current_index = input_index + i * axis_stride;
            value_type const current_value = (*athis)[static_cast<size_t>(current_index)];
            if constexpr (is_array_real_v<value_type>)
            {
                if (solvcon::isnan(current_value))
                {
                    max_index = static_cast<uint64_t>(i);
                    break;
                }
            }
            if (current_value > max_value)
            {
                max_value = current_value;
                max_index = static_cast<uint64_t>(i);
            }
        }
        result[output_index++] = max_index;
    } while (out_range.next(out_idx));

    return result;
}
template <typename A, typename T>
SimpleArray<uint64_t> detail::SimpleArrayMixinSearch<A, T>::argwhere() const
{
    auto athis = static_cast<A const *>(this);

    ssize_t count = 0;
    for (size_t i = 0; i < athis->size(); ++i)
    {
        if (athis->data(i) != value_type(0))
        {
            ++count;
        }
    }

    ssize_t const ndim = athis->ndim();
    shape_type const res_shape{count, ndim};
    SimpleArray<uint64_t> result(res_shape);

    ssize_t idx = 0;
    for (size_t i = 0; i < athis->size(); ++i)
    {
        if (athis->data(i) == value_type(0))
        {
            continue;
        }

        auto offset = static_cast<ssize_t>(i);
        for (ssize_t dim = 0; dim < ndim; ++dim)
        {
            ssize_t const stride = athis->stride(dim);
            result(idx, dim) = static_cast<uint64_t>(offset / stride);
            offset %= stride;
        }
        ++idx;
    }

    return result;
}

template <typename A, typename T>
template <typename U>
SimpleArray<U> detail::SimpleArrayMixinSearch<A, T>::where(SimpleArray<U> const & x, SimpleArray<U> const & y) const
{
    auto athis = static_cast<A const *>(this);

    static_assert(std::is_same_v<T, bool>, "SimpleArray::where() requires a boolean array");

    if (athis->shape() != x.shape() || athis->shape() != y.shape())
    {
        throw std::invalid_argument(std::format(
            "SimpleArray::where(): shape mismatch: condition={} x={} y={}",
            format_shape(athis->shape()),
            format_shape(x.shape()),
            format_shape(y.shape())));
    }

    if (athis->nghost() != x.nghost() || athis->nghost() != y.nghost())
    {
        throw std::invalid_argument(std::format(
            "SimpleArray::where(): nghost mismatch: condition={} x={} y={}",
            athis->nghost(),
            x.nghost(),
            y.nghost()));
    }

    SimpleArray<U> result(athis->shape());
    result.set_nghost(athis->nghost());

    if (athis->shape().empty() || athis->size() == 0)
    {
        return result;
    }

    // Use logical indices here. Non-contiguous arrays need IndexRange and at()
    // so each access follows the array's stride and ghost offset.
    auto const range = IndexRange(*athis);
    shape_type idx = range.first();

    do
    {
        result.at(idx) = athis->at(idx) ? x.at(idx) : y.at(idx);
    } while (range.next(idx));

    return result;
}

// The declaration lives in namespace detail and is excluded from the API
// reference (EXCLUDE_SYMBOLS=detail); @cond stops Doxygen from trying to match
// this out-of-line definition against that excluded declaration.
/// @cond
template <IntegralType T>
T const * detail::check_index_range(SimpleArray<T> const & indices, ssize_t max_idx)
{
    if (indices.size() == 0 || indices.logical_data() == nullptr)
    {
        return nullptr;
    }
    T const * src = indices.logical_data();
    T const * const end = src + indices.size();
    while (src < end)
    {
        if (std::cmp_less(*src, 0) || std::cmp_greater_equal(*src, max_idx))
        {
            return src;
        }
        ++src;
    }
    return nullptr;
}
/// @endcond

template <typename T, IntegralType I>
void detail::indexed_copy(T * dest, T const * data, I const * index0, I const * const index1)
{
    T * dst = dest;
    I const * src = index0;
    while (src < index1)
    {
        T const * valp = data + static_cast<ssize_t>(*src);
        *dst = *valp;
        ++dst;
        ++src;
    }
}

template <typename A, typename T>
template <IntegralType I>
A detail::SimpleArrayMixinSort<A, T>::take_along_axis_simd(SimpleArray<I> const & indices)
{
    auto athis = static_cast<A *>(this);
    detail::validate_1d(*athis, "take_along_axis_simd");
    if (indices.size() == 0 || indices.logical_data() == nullptr)
    {
        return A(indices.shape());
    }
    std::optional<SimpleArray<I>> row_major;
    if (!indices.is_c_contiguous())
    {
        row_major.emplace(indices.to_row_major());
    }
    SimpleArray<I> const & contiguous_indices = row_major ? *row_major : indices;

    ssize_t const max_idx = athis->shape()[0];
    I const * oor_ptr = check_index_range(contiguous_indices, max_idx);
    if (oor_ptr != nullptr)
    {
        throw std::out_of_range(
            std::format("SimpleArray::take_along_axis_simd(): "
                        "indices{} is {}, which is out of range of the array size {}",
                        format_flat_index(indices.shape(), oor_ptr - contiguous_indices.logical_data()),
                        *oor_ptr,
                        max_idx));
    }

    // The shape-only constructor leaves rank-zero arrays without storage.
    A ret = indices.shape().empty()
                ? A(indices.shape(), indices.stride(), ConcreteBuffer::construct(sizeof(T)))
                : A(indices.shape());
    I const * const src = contiguous_indices.logical_data();
    detail::indexed_copy(ret.begin(), athis->begin(), src, src + indices.size());
    return ret;
}

template <typename S>
using is_simple_array = std::is_same<
    std::remove_reference_t<S>,
    SimpleArray<typename std::remove_reference_t<S>::value_type>>;

template <typename S>
inline constexpr bool is_simple_array_v = is_simple_array<S>::value; // NOLINT(modernize-type-traits)

using SimpleArrayBool = SimpleArray<bool>;
using SimpleArrayInt8 = SimpleArray<int8_t>;
using SimpleArrayInt16 = SimpleArray<int16_t>;
using SimpleArrayInt32 = SimpleArray<int32_t>;
using SimpleArrayInt64 = SimpleArray<int64_t>;
using SimpleArrayUint8 = SimpleArray<uint8_t>;
using SimpleArrayUint16 = SimpleArray<uint16_t>;
using SimpleArrayUint32 = SimpleArray<uint32_t>;
using SimpleArrayUint64 = SimpleArray<uint64_t>;
using SimpleArrayFloat16 = SimpleArray<Float16>;
using SimpleArrayFloat32 = SimpleArray<float>;
using SimpleArrayFloat64 = SimpleArray<double>;
using SimpleArrayComplex64 = SimpleArray<Complex<float>>;
using SimpleArrayComplex128 = SimpleArray<Complex<double>>;

/**
 * Runtime element-type tag mirroring the scalar types a SimpleArray supports.
 *
 * DataType::from<T>() maps a C++ type to its tag. The string constructor maps
 * registered public type names to tags.
 *
 * @ingroup group_core
 */
class DataType
{
public:
    enum enum_type : std::uint8_t
    {
        Undefined,
        Bool,
        Int8,
        Int16,
        Int32,
        Int64,
        Uint8,
        Uint16,
        Uint32,
        Uint64,
        Float16,
        Float32,
        Float64,
        Complex64,
        Complex128
    }; /* end enum enum_type */

    DataType() = default;

    constexpr DataType(const enum_type datatype) // NOLINT(google-explicit-constructor)
        : m_data_type(datatype)
    {
    }

    DataType(const std::string & data_type_string); // NOLINT(google-explicit-constructor)

    enum_type type() const { return m_data_type; }

    constexpr operator enum_type() const { return m_data_type; } // Allow implicit switch and comparisons. // NOLINT(google-explicit-constructor)
    explicit operator bool() const = delete; // Prevent usage: if(datatype)

    template <typename T>
    static DataType from();

private:
    enum_type m_data_type;

}; /* end class DataType */

/**
 * Type-erased SimpleArray pairing a buffer and shape with a runtime DataType.
 *
 * Holds an array of any supported element type behind one handle, dispatching
 * on the DataType, so code generic over the element type can store and pass
 * arrays uniformly.
 *
 * @ingroup group_core
 */
class SimpleArrayPlex
{
public:
    using shape_type = detail::shape_type;

    SimpleArrayPlex() = default;

    explicit SimpleArrayPlex(const shape_type & shape, const std::string & data_type_string)
        : SimpleArrayPlex(shape, DataType(data_type_string))
    {
    }

    explicit SimpleArrayPlex(const shape_type & shape, const std::shared_ptr<ConcreteBuffer> & buffer, const std::string & data_type_string)
        : SimpleArrayPlex(shape, buffer, DataType(data_type_string))
    {
    }

    explicit SimpleArrayPlex(const shape_type & shape, DataType data_type);
    explicit SimpleArrayPlex(const shape_type & shape, const std::shared_ptr<ConcreteBuffer> & buffer, DataType data_type);
    explicit SimpleArrayPlex(const shape_type & shape, DataType data_type, size_t alignment);

    template <typename T>
    // FIXME: NOLINTNEXTLINE(google-explicit-constructor)
    SimpleArrayPlex(const SimpleArray<T> & array)
        : m_has_instance_ownership(true)
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        , m_instance_ptr(reinterpret_cast<void *>(new SimpleArray<T>(array)))
        , m_data_type(DataType::from<T>())
    {
    }

    template <typename T>
    explicit SimpleArrayPlex(SimpleArray<T> && array)
        : m_has_instance_ownership(true)
        , m_instance_ptr(static_cast<void *>(new SimpleArray<T>(std::move(array))))
        , m_data_type(DataType::from<T>())
    {
    }

    SimpleArrayPlex(SimpleArrayPlex const & other);
    SimpleArrayPlex(SimpleArrayPlex && other) noexcept;
    SimpleArrayPlex & operator=(SimpleArrayPlex const & other);
    SimpleArrayPlex & operator=(SimpleArrayPlex && other) noexcept;

    ~SimpleArrayPlex();

    DataType data_type() const
    {
        return m_data_type;
    }

    size_t alignment() const;

    /// Get the pointer to the const instance of SimpleArray<T>.
    const void * instance_ptr() const
    {
        return m_instance_ptr;
    }

    /// Get the pointer to the mutable instance of SimpleArray<T>.
    void * mutable_instance_ptr() const
    {
        return m_instance_ptr;
    }

    /// TODO: add all SimpleArray public methods

private:
    bool m_has_instance_ownership = false; /// ownership of the instance
    void * m_instance_ptr = nullptr; /// the pointer of the SimpleArray<T> instance
    DataType m_data_type = DataType::Undefined; /// the data type for array casting
}; /* end class SimpleArrayPlex */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
