/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <gtest/gtest.h>

#ifdef Py_PYTHON_H
#error "Python.h should not be included."
#endif

#include <solvcon/toggle/toggle.hpp>

#include <cstdint>
#include <string>

namespace solvcon
{

namespace
{

// Parse text that must fail and return the error, so a test can check where.
JsonError parse_error(std::string const & text)
{
    try
    {
        JsonValue::parse(text);
    }
    catch (JsonError const & e)
    {
        return e;
    }
    ADD_FAILURE() << "no error for: " << text;
    return JsonError("", 0, 0);
}

} /* end namespace */

TEST(JsonValue, parse_scalars)
{
    EXPECT_TRUE(JsonValue::parse("null").is_null());
    EXPECT_TRUE(JsonValue::parse("true").as_bool());
    EXPECT_FALSE(JsonValue::parse(" false ").as_bool());
    EXPECT_EQ(JsonValue::parse("-42").as_int(), -42);
    EXPECT_DOUBLE_EQ(JsonValue::parse("2.5e-1").as_real(), 0.25);
    EXPECT_EQ(JsonValue::parse("\"a\\tb\"").as_string(), "a\tb");
}

TEST(JsonValue, integer_stays_integer)
{
    // An integer setting written as 3 must read back as an integer, not 3.0.
    EXPECT_TRUE(JsonValue::parse("3").is_int());
    EXPECT_TRUE(JsonValue::parse("3.0").is_real());
    // A value too wide for int64 becomes a real instead of failing.
    EXPECT_TRUE(JsonValue::parse("12345678901234567890").is_real());
}

TEST(JsonValue, unicode_escape)
{
    EXPECT_EQ(JsonValue::parse("\"\\u00e9\"").as_string(), "\xc3\xa9");
    // A surrogate pair decodes to one four-byte code point.
    EXPECT_EQ(JsonValue::parse("\"\\ud83d\\ude00\"").as_string(), "\xf0\x9f\x98\x80");
}

TEST(JsonValue, object_and_array)
{
    JsonValue const doc = JsonValue::parse(R"({"b": [1, 2.5, "x"], "a": {"c": true}})");
    ASSERT_TRUE(doc.is_object());
    JsonValue::object_type const & obj = doc.as_object();
    ASSERT_EQ(obj.size(), 2u);
    JsonValue::array_type const & arr = obj.at("b").as_array();
    ASSERT_EQ(arr.size(), 3u);
    EXPECT_EQ(arr[0].as_int(), 1);
    EXPECT_EQ(arr[2].as_string(), "x");
    EXPECT_TRUE(obj.at("a").as_object().at("c").as_bool());
}

TEST(JsonValue, dump_is_stable)
{
    // Sorted keys keep the written file the same across saves.
    JsonValue::object_type obj;
    obj.emplace("zeta", JsonValue(int64_t(1)));
    obj.emplace("alpha", JsonValue(std::string("q\"\n")));
    std::string const text = JsonValue(obj).dump();
    EXPECT_LT(text.find("alpha"), text.find("zeta"));
    // MSVC misreads a raw string literal inside a macro argument.
    std::string const escaped = R"("q\"\n")";
    EXPECT_NE(text.find(escaped), std::string::npos);
    EXPECT_EQ(JsonValue::parse(text).dump(), text);
}

TEST(JsonValue, round_trip)
{
    std::string const text = R"({"a": [true, null, -1, 0.5, "\u0001"], "b": {}, "c": []})";
    std::string const once = JsonValue::parse(text).dump();
    EXPECT_EQ(JsonValue::parse(once).dump(), once);
    EXPECT_EQ(JsonValue::parse(once).as_object().at("a").as_array()[4].as_string(), "\x01");
}

TEST(JsonValue, error_position)
{
    JsonError const e = parse_error("{\n  \"a\": tru\n}");
    EXPECT_EQ(e.line(), 2u);
    EXPECT_GT(e.column(), 1u);
}

TEST(JsonValue, reject_malformed)
{
    for (char const * text : {"", "{", "[1,]", "{\"a\" 1}", "01", "1.", "1e", "\"abc", "\"\\x\"", "\"\\u12\"", "tru", "1 2", "nan", "1e999"})
    {
        parse_error(text);
    }
}

TEST(JsonValue, reject_deep_nesting)
{
    // The hand-edited file is untrusted; a deep document must fail, not overflow the stack.
    std::string deep(10000, '[');
    deep += std::string(10000, ']');
    parse_error(deep);
    std::string shallow(32, '[');
    shallow += std::string(32, ']');
    EXPECT_TRUE(JsonValue::parse(shallow).is_array());
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
