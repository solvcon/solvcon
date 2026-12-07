#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/buffer/small_vector.hpp>
#include <solvcon/serialization/SerializableItem.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>

namespace solvcon
{

struct XmlAttributes : std::map<std::string, std::string>
{
}; /* end struct XmlAttributes */

class XmlElement
{
public:
    using pointer_type = std::shared_ptr<XmlElement>;

    static pointer_type create(std::string name);

    using visitor_type = std::function<void(pointer_type const &, bool)>;
    static void visit(pointer_type const & root, visitor_type const & visitor);

    ~XmlElement() = default;
    XmlElement(XmlElement &&) = delete;
    XmlElement & operator=(XmlElement &&) = delete;
    XmlElement(XmlElement const &) = delete;
    XmlElement & operator=(XmlElement const &) = delete;

    pointer_type add_child(std::string name)
    {
        auto child = create(std::move(name));
        m_children.push_back(child);
        return child;
    }

    small_vector<pointer_type> const & children() const { return m_children; }

    std::string m_tag;
    // TODO: Evaluate compact attribute storage on the ODR maps in issue #1800.
    XmlAttributes m_attributes;
    std::string m_text;
    std::string m_tail; ///< Text before the next sibling or the parent's end tag.

private:
    explicit XmlElement(std::string name)
        : m_tag(std::move(name))
    {
    }
    static void dispose(XmlElement * node) noexcept;
    XmlElement * m_next_dispose = nullptr;
    small_vector<pointer_type> m_children;
}; /* end class XmlElement */

class XmlParseError : public std::runtime_error
{
public:
    XmlParseError(char const * message, size_t line, size_t column, int code);
    size_t const m_line;
    size_t const m_column;
    int const m_code;
}; /* end class XmlParseError */

class XmlDocument : public SerializableItem
{
public:
    explicit XmlDocument(XmlElement::pointer_type root = {})
        : m_root(std::move(root))
    {
    }

    XmlElement::pointer_type const & root() const { return m_root; }
    void set_root(XmlElement::pointer_type root) { m_root = std::move(root); }
    void from_xml(std::string const & xml) override;
    void from_xml_utf8(std::string const & text);
    static XmlDocument load(std::filesystem::path const & path);
    std::string to_xml() const override;
    std::string to_json() const override { throw std::logic_error("XML document has no JSON representation"); }
    void from_json(std::string const &) override { throw std::logic_error("XML document has no JSON representation"); }

private:
    XmlElement::pointer_type m_root;
}; /* end class XmlDocument */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
