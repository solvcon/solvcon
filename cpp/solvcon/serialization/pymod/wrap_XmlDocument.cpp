/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/python/common.hpp>
#include <solvcon/serialization/pymod/serialization_pymod.hpp>
#include <solvcon/serialization/XmlDocument.hpp>

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <optional>

namespace solvcon
{
namespace python
{

namespace py = pybind11;

static py::dict attribute_dict(XmlAttributes const & attributes)
{
    return py::cast(static_cast<std::map<std::string, std::string> const &>(attributes));
}

static void wrap_attributes(py::module_ & mod)
{
    py::class_<XmlAttributes> attributes(mod, "XmlAttributes");
    attributes
        .def("__len__", [](XmlAttributes const & self)
             { return self.size(); })
        .def("__contains__", [](XmlAttributes const & self, std::string const & key)
             { return self.contains(key); })
        .def("__contains__", [](XmlAttributes const &, py::object const &)
             { return false; })
        .def("__getitem__", [](XmlAttributes const & self, std::string const & key)
             {
                 auto it = self.find(key);
                 if (it == self.end()) { throw py::key_error(key); }
                 return it->second; })
        .def("__setitem__", [](XmlAttributes & self, std::string const & key, std::string const & value)
             { self[key] = value; })
        .def("__delitem__", [](XmlAttributes & self, std::string const & key)
             { if (!self.erase(key)) { throw py::key_error(key); } })
        .def("__iter__", [](XmlAttributes const & self)
             { return py::iter(attribute_dict(self)); });
    // Keep attribute views valid when the caller edits the element.
    for (auto const * name : {"keys", "values", "items"})
    {
        attributes.def(name, [name](XmlAttributes const & self)
                       { return attribute_dict(self).attr(name)(); });
    }
}

static XmlDocument load_document(py::object const & source)
{
    if (!py::hasattr(source, "read"))
    {
        try
        {
            return XmlDocument::load(source.cast<std::filesystem::path>());
        }
        catch (std::system_error const & error)
        {
            errno = error.code().value();
            PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, source.ptr());
            throw py::error_already_set();
        }
    }
    auto data = source.attr("read")();
    XmlDocument doc;
    if (py::isinstance<py::str>(data))
    {
        doc.from_xml_utf8(data.cast<std::string>());
    }
    else if (py::isinstance<py::bytes>(data))
    {
        doc.from_xml(data.cast<std::string>());
    }
    else
    {
        throw py::type_error("stream must return text or bytes");
    }
    return doc;
}

static void wrap_XmlDocument(py::module_ & mod)
{
    wrap_attributes(mod);
    py::class_<XmlElement, XmlElement::pointer_type> element(mod, "XmlElement");
    element.def(py::init([](std::string tag, std::map<std::string, std::string> values)
                         {
                             auto node = XmlElement::create(std::move(tag));
                             node->m_attributes.merge(values);
                             return node; }),
                py::arg("tag"),
                py::arg("attributes") = py::dict());
    element
        .def_readwrite("tag", &XmlElement::m_tag)
        .def_readwrite("text", &XmlElement::m_text)
        .def_readwrite("tail", &XmlElement::m_tail)
        .def_readonly("attrib", &XmlElement::m_attributes)
        .def("get", [](XmlElement const & self, std::string const & key, py::object const & fallback) -> py::object
             {
                 auto it = self.m_attributes.find(key);
                 return it == self.m_attributes.end() ? fallback : py::cast(it->second); },
             py::arg("key"),
             py::arg("default") = py::none())
        .def("add_child", [](XmlElement & self, std::string tag, std::map<std::string, std::string> values)
             {
                 auto node = self.add_child(std::move(tag));
                 node->m_attributes.merge(values);
                 return node; },
             py::arg("tag"),
             py::arg("attributes") = py::dict())
        .def("__iter__", [](XmlElement const & self)
             {
                 py::list children;
                 for (auto const & child : self.children()) { children.append(child); }
                 return py::iter(children); });

    auto const paths = py::module_::import("xml.etree.ElementPath");
    for (auto const * name : {"find", "findall", "findtext", "iterfind"})
    {
        element.attr(name) = paths.attr(name);
    }
    element.def("iter", [](XmlElement::pointer_type const & root, std::optional<std::string> const & tag)
                {
        py::list result;
        XmlElement::visit(root, [&](XmlElement::pointer_type const & node, bool closing)
        { if (!closing && (!tag || *tag == "*" || *tag == node->m_tag)) { result.append(node); } });
        return py::iter(result); },
                py::arg("tag") = py::none());
    element.def("itertext", [](XmlElement::pointer_type const & root)
                {
        py::list result;
        XmlElement::visit(root, [&](XmlElement::pointer_type const & node, bool closing)
        {
            auto const & text = closing ? node->m_tail : node->m_text;
            if (!text.empty() && !(closing && root == node)) { result.append(text); }
        });
        return py::iter(result); });

    mod.attr("XmlParseError") = py::module_::import("xml.etree.ElementTree").attr("ParseError");
    py::register_local_exception_translator([](std::exception_ptr error)
                                            {
        try { std::rethrow_exception(std::move(error)); }
        catch (XmlParseError const & exc)
        {
            auto const type = py::module_::import("xml.etree.ElementTree").attr("ParseError");
            auto value = type(exc.what());
            value.attr("position") = py::make_tuple(exc.m_line, exc.m_column);
            value.attr("code") = exc.m_code;
            PyErr_SetObject(type.ptr(), value.ptr());
        } });
    py::class_<XmlDocument> document(mod, "XmlDocument");
    document.def(py::init<XmlElement::pointer_type>(), py::arg("root") = nullptr)
        .def_property("root", &XmlDocument::root, &XmlDocument::set_root)
        .def("to_xml", &XmlDocument::to_xml)
        .def("from_xml", [](XmlDocument & self, py::str const & text)
             { self.from_xml_utf8(text.cast<std::string>()); },
             py::arg("xml").noconvert())
        .def("from_xml", [](XmlDocument & self, py::bytes const & data)
             { self.from_xml(data.cast<std::string>()); },
             py::arg("xml").noconvert())
        .def_static("load", &load_document, py::arg("source"));
}

struct serialization_pymod_tag;
template <>
OneTimeInitializer<serialization_pymod_tag> & OneTimeInitializer<serialization_pymod_tag>::me()
{
    static OneTimeInitializer<serialization_pymod_tag> instance;
    return instance;
}

void initialize_serialization(py::module_ & mod)
{
    OneTimeInitializer<serialization_pymod_tag>::me()(mod, wrap_XmlDocument);
}

} /* end namespace python */
} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
