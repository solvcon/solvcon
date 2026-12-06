/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/toggle/json.hpp>

#include <charconv>
#include <cmath>
#include <format>
#include <system_error>

namespace solvcon
{

JsonError::JsonError(std::string const & message, size_t line, size_t column)
    : std::runtime_error(std::format("{} at line {} column {}", message, line, column))
    , m_line(line)
    , m_column(column)
{
}

namespace
{

// A hand-edited file never nests this deep; the bound keeps a hostile file
// from exhausting the stack through recursion.
constexpr size_t MAX_DEPTH = 64;

class JsonParser
{

public:

    explicit JsonParser(std::string const & text)
        : m_text(text)
    {
    }

    JsonValue parse_document()
    {
        skip_space();
        JsonValue value = parse_value(0);
        skip_space();
        if (m_pos != m_text.size())
        {
            fail("unexpected text after the document");
        }
        return value;
    }

private:

    [[noreturn]] void fail(std::string const & message) const
    {
        size_t line = 1;
        size_t column = 1;
        for (size_t i = 0; i < m_pos && i < m_text.size(); ++i)
        {
            if (m_text[i] == '\n')
            {
                ++line;
                column = 1;
            }
            else
            {
                ++column;
            }
        }
        throw JsonError(message, line, column);
    }

    bool at_end() const { return m_pos >= m_text.size(); }
    char peek() const { return at_end() ? '\0' : m_text[m_pos]; }

    void skip_space()
    {
        while (!at_end() && (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r'))
        {
            ++m_pos;
        }
    }

    void expect(char c)
    {
        if (peek() != c)
        {
            fail(std::format("expected '{}'", c));
        }
        ++m_pos;
    }

    void expect_word(std::string_view word)
    {
        if (m_text.compare(m_pos, word.size(), word) != 0)
        {
            fail("invalid literal");
        }
        m_pos += word.size();
    }

    // The recursion is bounded by MAX_DEPTH.
    JsonValue parse_value(size_t depth) // NOLINT(misc-no-recursion)
    {
        if (depth > MAX_DEPTH)
        {
            fail("nesting is too deep");
        }
        switch (peek())
        {
        case '{':
            return parse_object(depth);
        case '[':
            return parse_array(depth);
        case '"':
            return JsonValue(parse_string());
        case 't':
            expect_word("true");
            return JsonValue(true);
        case 'f':
            expect_word("false");
            return JsonValue(false);
        case 'n':
            expect_word("null");
            return {};
        default:
            if (peek() == '-' || (peek() >= '0' && peek() <= '9'))
            {
                return parse_number();
            }
            fail(at_end() ? "unexpected end of text" : "unexpected character");
        }
    }

    JsonValue parse_object(size_t depth) // NOLINT(misc-no-recursion)
    {
        expect('{');
        JsonValue::object_type members;
        skip_space();
        if (peek() == '}')
        {
            ++m_pos;
            return JsonValue(std::move(members));
        }
        while (true)
        {
            skip_space();
            if (peek() != '"')
            {
                fail("expected a member name");
            }
            std::string name = parse_string();
            skip_space();
            expect(':');
            skip_space();
            JsonValue value = parse_value(depth + 1);
            if (members.contains(name))
            {
                fail(std::format("duplicate member \"{}\"", name));
            }
            members.emplace(std::move(name), std::move(value));
            skip_space();
            if (peek() == ',')
            {
                ++m_pos;
                continue;
            }
            expect('}');
            return JsonValue(std::move(members));
        }
    }

    JsonValue parse_array(size_t depth) // NOLINT(misc-no-recursion)
    {
        expect('[');
        JsonValue::array_type items;
        skip_space();
        if (peek() == ']')
        {
            ++m_pos;
            return JsonValue(std::move(items));
        }
        while (true)
        {
            skip_space();
            items.push_back(parse_value(depth + 1));
            skip_space();
            if (peek() == ',')
            {
                ++m_pos;
                continue;
            }
            expect(']');
            return JsonValue(std::move(items));
        }
    }

    uint32_t parse_hex4()
    {
        if (m_pos + 4 > m_text.size())
        {
            fail("truncated \\u escape");
        }
        uint32_t code = 0;
        auto const * first = m_text.data() + m_pos;
        auto const [ptr, ec] = std::from_chars(first, first + 4, code, 16);
        if (ec != std::errc() || ptr != first + 4)
        {
            fail("invalid \\u escape");
        }
        m_pos += 4;
        return code;
    }

    static void append_utf8(std::string & out, uint32_t code)
    {
        if (code < 0x80)
        {
            out.push_back(static_cast<char>(code));
        }
        else if (code < 0x800)
        {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
        else if (code < 0x10000)
        {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
        else
        {
            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }

    std::string parse_string() // NOLINT(readability-function-cognitive-complexity)
    {
        expect('"');
        std::string out;
        while (true)
        {
            if (at_end())
            {
                fail("unterminated string");
            }
            char const c = m_text[m_pos++];
            if (c == '"')
            {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20)
            {
                fail("control character in string");
            }
            if (c != '\\')
            {
                out.push_back(c);
                continue;
            }
            if (at_end())
            {
                fail("unterminated escape");
            }
            char const e = m_text[m_pos++];
            switch (e)
            {
            case '"':
            case '\\':
            case '/':
                out.push_back(e);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
            {
                uint32_t code = parse_hex4();
                if (code >= 0xD800 && code < 0xDC00)
                {
                    if (m_text.compare(m_pos, 2, "\\u") != 0)
                    {
                        fail("unpaired surrogate");
                    }
                    m_pos += 2;
                    uint32_t const low = parse_hex4();
                    if (low < 0xDC00 || low >= 0xE000)
                    {
                        fail("unpaired surrogate");
                    }
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                }
                else if (code >= 0xDC00 && code < 0xE000)
                {
                    fail("unpaired surrogate");
                }
                append_utf8(out, code);
                break;
            }
            default:
                fail("invalid escape");
            }
        }
    }

    JsonValue parse_number() // NOLINT(readability-function-cognitive-complexity)
    {
        size_t const start = m_pos;
        bool is_real = false;
        if (peek() == '-')
        {
            ++m_pos;
        }
        if (peek() == '0')
        {
            ++m_pos;
        }
        else if (peek() >= '1' && peek() <= '9')
        {
            while (peek() >= '0' && peek() <= '9')
            {
                ++m_pos;
            }
        }
        else
        {
            fail("invalid number");
        }
        if (peek() == '.')
        {
            is_real = true;
            ++m_pos;
            if (peek() < '0' || peek() > '9')
            {
                fail("invalid number");
            }
            while (peek() >= '0' && peek() <= '9')
            {
                ++m_pos;
            }
        }
        if (peek() == 'e' || peek() == 'E')
        {
            is_real = true;
            ++m_pos;
            if (peek() == '+' || peek() == '-')
            {
                ++m_pos;
            }
            if (peek() < '0' || peek() > '9')
            {
                fail("invalid number");
            }
            while (peek() >= '0' && peek() <= '9')
            {
                ++m_pos;
            }
        }
        char const * first = m_text.data() + start;
        char const * last = m_text.data() + m_pos;
        if (!is_real)
        {
            int64_t iv = 0;
            auto const [ptr, ec] = std::from_chars(first, last, iv);
            if (ec == std::errc() && ptr == last)
            {
                return JsonValue(iv);
            }
            // An integer too wide for int64 falls through to a real.
        }
        double dv = 0.0;
        auto const [ptr, ec] = std::from_chars(first, last, dv);
        if (ec != std::errc() || ptr != last || !std::isfinite(dv))
        {
            fail("number out of range");
        }
        return JsonValue(dv);
    }

    std::string const & m_text;
    size_t m_pos = 0;

}; /* end class JsonParser */

} /* end namespace */

JsonValue JsonValue::parse(std::string const & text)
{
    return JsonParser(text).parse_document();
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
