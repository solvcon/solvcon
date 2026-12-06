#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * A small JSON document model for the settings file.
 *
 * The settings file is edited by hand, so the parser treats its input as
 * untrusted: it reports malformed text with a line and column, bounds the
 * nesting depth, and never reads past the end of the buffer.
 *
 * @ingroup group_core
 */

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace solvcon
{

/**
 * Error raised for malformed JSON text, carrying the position of the fault.
 *
 * @ingroup group_core
 */
class JsonError
    : public std::runtime_error
{

public:

    JsonError(std::string const & message, size_t line, size_t column);

    size_t line() const { return m_line; }
    size_t column() const { return m_column; }

private:

    size_t m_line = 0;
    size_t m_column = 0;

}; /* end class JsonError */

/**
 * One JSON value.
 *
 * Integers and reals are kept apart so an integer setting written as `3`
 * stays an integer. Object members keep their keys sorted, which makes the
 * written file stable across saves.
 *
 * @ingroup group_core
 */
class JsonValue
{

public:

    using array_type = std::vector<JsonValue>;
    using object_type = std::map<std::string, JsonValue>;

    JsonValue() = default;
    explicit JsonValue(bool v)
        : m_data(v)
    {
    }
    explicit JsonValue(int64_t v)
        : m_data(v)
    {
    }
    explicit JsonValue(double v)
        : m_data(v)
    {
    }
    explicit JsonValue(std::string v)
        : m_data(std::move(v))
    {
    }
    explicit JsonValue(array_type v)
        : m_data(std::make_shared<array_type>(std::move(v)))
    {
    }
    explicit JsonValue(object_type v)
        : m_data(std::make_shared<object_type>(std::move(v)))
    {
    }

    bool is_null() const { return std::holds_alternative<std::monostate>(m_data); }
    bool is_bool() const { return std::holds_alternative<bool>(m_data); }
    bool is_int() const { return std::holds_alternative<int64_t>(m_data); }
    bool is_real() const { return std::holds_alternative<double>(m_data); }
    bool is_string() const { return std::holds_alternative<std::string>(m_data); }
    bool is_array() const { return std::holds_alternative<std::shared_ptr<array_type>>(m_data); }
    bool is_object() const { return std::holds_alternative<std::shared_ptr<object_type>>(m_data); }

    bool as_bool() const { return std::get<bool>(m_data); }
    int64_t as_int() const { return std::get<int64_t>(m_data); }
    double as_real() const { return std::get<double>(m_data); }
    std::string const & as_string() const { return std::get<std::string>(m_data); }
    array_type const & as_array() const { return *std::get<std::shared_ptr<array_type>>(m_data); }
    object_type const & as_object() const { return *std::get<std::shared_ptr<object_type>>(m_data); }

    /// Parse a whole document; trailing text other than whitespace is an error.
    static JsonValue parse(std::string const & text);

    /// Write the value with two-space indentation and sorted object keys.
    std::string dump() const;

private:

    void dump_to(std::string & out, size_t indent) const;

    std::variant<std::monostate, bool, int64_t, double, std::string, std::shared_ptr<array_type>, std::shared_ptr<object_type>> m_data;

}; /* end class JsonValue */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
