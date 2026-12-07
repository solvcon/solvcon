/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/serialization/XmlDocument.hpp>

#include <expat.h>

#include <array>
#include <cerrno>
#include <exception>
#include <fstream>
#include <string_view>
#include <system_error>
#include <vector>

namespace solvcon
{

XmlElement::pointer_type XmlElement::create(std::string name)
{
    return pointer_type(new XmlElement(std::move(name)), dispose);
}

void XmlElement::dispose(XmlElement * node) noexcept
{
    // Destroying a parent can release the last shared pointer to a child.
    // Queue that child on the same thread instead of nesting destructors.
    static thread_local XmlElement ** pending = nullptr;
    if (pending)
    {
        node->m_next_dispose = *pending;
        *pending = node;
        return;
    }

    pending = &node;
    while (node)
    {
        std::unique_ptr<XmlElement> current(node);
        node = current->m_next_dispose;
    }
    pending = nullptr;
}

void XmlElement::visit(pointer_type const & root, visitor_type const & visitor)
{
    std::vector<std::pair<pointer_type, size_t>> stack{{root, 0}};
    visitor(root, false);
    while (!stack.empty())
    {
        auto & [node, index] = stack.back();
        if (index == node->children().size())
        {
            visitor(node, true);
            stack.pop_back();
        }
        else
        {
            auto child = node->children()[index++];
            visitor(child, false);
            stack.emplace_back(std::move(child), 0);
        }
    }
}

XmlParseError::XmlParseError(char const * message, size_t line, size_t column, int code)
    : std::runtime_error(std::string(message) + " at line " + std::to_string(line) + ", column " + std::to_string(column))
    , m_line(line)
    , m_column(column)
    , m_code(code)
{
}

constexpr char separator = '\x1f';
constexpr size_t chunk_size = 65536;

static std::string expanded(char const * name)
{
    std::string result(name);
    if (auto pos = result.find(separator); pos != std::string::npos)
    {
        result[pos] = '}';
        result.insert(0, "{");
    }
    return result;
}

static void escape(std::string & output, std::string const & text, bool attribute)
{
    for (char const value : text)
    {
        switch (value)
        {
        case '&': output += "&amp;"; break;
        case '<': output += "&lt;"; break;
        case '>': output += "&gt;"; break;
        case '\r': output += "&#13;"; break;
        case '"': output += attribute ? "&quot;" : "\""; break;
        case '\t': output += attribute ? "&#9;" : "\t"; break;
        case '\n': output += attribute ? "&#10;" : "\n"; break;
        default: output += value;
        }
    }
}

namespace
{

class Parser
{
public:
    explicit Parser(char const * encoding, bool build_tree = true)
        : m_parser(XML_ParserCreateNS(encoding, separator), XML_ParserFree)
    {
        if (!m_parser)
        {
            throw std::bad_alloc();
        }
        XML_SetExternalEntityRefHandler(m_parser.get(), [](XML_Parser, char const *, char const *, char const *, char const *)
                                        { return 0; });
        if (!build_tree)
        {
            return;
        }
        XML_SetUserData(m_parser.get(), this);
        // Expat cannot report skipped entities inside attributes. Refuse external DTDs before they can affect values.
        XML_SetParamEntityParsing(m_parser.get(), XML_PARAM_ENTITY_PARSING_ALWAYS);
        XML_SetStartDoctypeDeclHandler(m_parser.get(), [](void * context, char const *, char const * system_id, char const *, int)
                                       {
            if (system_id)
            {
                auto & self = *static_cast<Parser *>(context);
                self.m_model_error = XML_ERROR_EXTERNAL_ENTITY_HANDLING;
                XML_StopParser(self.m_parser.get(), XML_FALSE);
            } });
        XML_SetSkippedEntityHandler(m_parser.get(), [](void * context, char const *, int is_parameter)
                                    {
            if (!is_parameter)
            {
                auto & self = *static_cast<Parser *>(context);
                self.m_model_error = XML_ERROR_UNDEFINED_ENTITY;
                XML_StopParser(self.m_parser.get(), XML_FALSE);
            } });
        XML_SetElementHandler(m_parser.get(), [](void * context, char const * name, char const ** attributes)
                              {
            auto & self = *static_cast<Parser *>(context);
            self.guard([&]
            {
                auto node = self.m_stack.empty() ? XmlElement::create(expanded(name)) : self.m_stack.back()->add_child(expanded(name));
                if (!self.m_root) { self.m_root = node; }
                for (; *attributes; attributes += 2) { node->m_attributes.emplace(expanded(attributes[0]), attributes[1]); }
                self.m_text = &node->m_text;
                self.m_stack.push_back(node.get());
            }); },
                              [](void * context, char const *)
                              {
            auto & self = *static_cast<Parser *>(context);
            if (self.m_error) { return; }
            self.m_text = &self.m_stack.back()->m_tail;
            self.m_stack.pop_back();
            if (self.m_stack.empty()) { self.m_text = nullptr; } });
        XML_SetCharacterDataHandler(m_parser.get(), [](void * context, char const * text, int length)
                                    {
            auto & self = *static_cast<Parser *>(context);
            if (self.m_text) { self.guard([&] { self.m_text->append(text, static_cast<size_t>(length)); }); } });
    }

    void feed(std::string_view input, bool final)
    {
        do
        {
            auto const part = input.substr(0, chunk_size);
            input.remove_prefix(part.size());
            auto const status = XML_Parse(m_parser.get(), part.data(), static_cast<int>(part.size()), final && input.empty());
            if (m_error)
            {
                std::rethrow_exception(m_error);
            }
            if (status == XML_STATUS_ERROR)
            {
                auto const code = m_model_error != XML_ERROR_NONE ? m_model_error : XML_GetErrorCode(m_parser.get());
                throw XmlParseError(XML_ErrorString(code), XML_GetCurrentLineNumber(m_parser.get()), XML_GetCurrentColumnNumber(m_parser.get()), code);
            }
        } while (!input.empty());
    }

    XmlElement::pointer_type root() const { return m_root; }

private:
    template <typename Function>
    void guard(Function const & action) noexcept
    {
        try
        {
            action();
        }
        catch (...)
        {
            m_error = std::current_exception();
            XML_StopParser(m_parser.get(), XML_FALSE);
        }
    }
    std::unique_ptr<XML_ParserStruct, decltype(&XML_ParserFree)> m_parser;
    std::exception_ptr m_error;
    XML_Error m_model_error = XML_ERROR_NONE;
    XmlElement::pointer_type m_root;
    std::vector<XmlElement *> m_stack;
    std::string * m_text = nullptr;
}; /* end class Parser */

struct Names
{
    void add(std::string const & name)
    {
        if (m_names.contains(name))
        {
            return;
        }
        auto const pos = name.rfind('}');
        std::string local = name;
        std::string prefix;
        if (pos != std::string::npos)
        {
            if (!name.starts_with('{') || pos <= 1)
            {
                throw std::invalid_argument("invalid expanded XML name");
            }
            local = name.substr(pos + 1);
            auto uri = name.substr(1, pos - 1);
            if (uri == "http://www.w3.org/2000/xmlns/")
            {
                throw std::invalid_argument("reserved XML namespace");
            }
            if (uri == "http://www.w3.org/XML/1998/namespace")
            {
                prefix = "xml:";
            }
            else
            {
                prefix = m_prefixes.try_emplace(uri, "ns" + std::to_string(m_prefixes.size())).first->second + ":";
            }
        }
        // Keep edited names out of markup. Expat checks the XML name grammar on the resulting UTF-8 document.
        if (local.empty() || local.find_first_of("<>/&:=?!\"' \t\r\n") != std::string::npos)
        {
            throw std::invalid_argument("invalid XML local name");
        }
        m_names.emplace(name, prefix + local);
    }
    std::map<std::string, std::string> m_names;
    std::map<std::string, std::string> m_prefixes;
}; /* end struct Names */

} /* end anonymous namespace */

void XmlDocument::from_xml(std::string const & xml)
{
    Parser parser(nullptr);
    parser.feed(xml, true);
    set_root(parser.root());
}

void XmlDocument::from_xml_utf8(std::string const & text)
{
    Parser parser("UTF-8");
    parser.feed(text, true);
    set_root(parser.root());
}

XmlDocument XmlDocument::load(std::filesystem::path const & path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        throw std::system_error(errno, std::generic_category(), path.string());
    }
    Parser parser(nullptr);
    std::array<char, chunk_size> buffer{};
    do
    {
        input.read(buffer.data(), buffer.size());
        if (input.bad() || (input.fail() && !input.eof()))
        {
            throw std::runtime_error("cannot read " + path.string());
        }
        parser.feed({buffer.data(), static_cast<size_t>(input.gcount())}, input.eof());
    } while (!input.eof());
    return XmlDocument(parser.root());
}

std::string XmlDocument::to_xml() const
{
    if (!m_root)
    {
        throw std::logic_error("XML document has no root element");
    }
    Names names;
    XmlElement::visit(m_root, [&](XmlElement::pointer_type const & element, bool closing)
                      {
        auto const & node = *element;
        if (closing) { return; }
        names.add(node.m_tag);
        for (auto const & [key, value] : node.m_attributes)
        {
            if (key == "xmlns") { throw std::invalid_argument("use expanded names for namespace declarations"); }
            names.add(key);
        } });
    std::string output;
    XmlElement::visit(m_root, [&](XmlElement::pointer_type const & element, bool closing)
                      {
        auto const & node = *element;
        auto const & name = names.m_names.at(node.m_tag);
        if (closing)
        {
            output += "</" + name + ">";
            if (&node != m_root.get()) { escape(output, node.m_tail, false); }
            return;
        }
        output += "<" + name;
        auto attribute = [&](std::string const & key, std::string const & value)
        {
            output += " " + key + "=\"";
            escape(output, value, true);
            output += '"';
        };
        if (&node == m_root.get())
        {
            for (auto const & [uri, prefix] : names.m_prefixes) { attribute("xmlns:" + prefix, uri); }
        }
        for (auto const & [key, value] : node.m_attributes) { attribute(names.m_names.at(key), value); }
        output += '>';
        escape(output, node.m_text, false); });
    try
    {
        Parser("UTF-8", false).feed(output, true);
    }
    catch (XmlParseError const & e)
    {
        throw std::invalid_argument(std::string("invalid character or XML name: ") + e.what());
    }
    return output;
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
