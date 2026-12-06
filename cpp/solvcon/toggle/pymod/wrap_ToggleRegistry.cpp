/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/toggle/pymod/toggle_pymod.hpp> // Must be the first include.
#include <solvcon/toggle/registry.hpp>

#include <pybind11/functional.h>

namespace solvcon
{

namespace python
{

namespace detail
{

template <typename E, size_t N>
E enum_from_name(std::string const & name, std::array<E, N> const & values, char const * (*namer)(E), char const * what)
{
    for (E const value : values)
    {
        if (name == namer(value))
        {
            return value;
        }
    }
    throw pybind11::value_error(std::format("unknown {} \"{}\"", what, name));
}

inline ToggleType type_from_name(std::string const & name)
{
    return enum_from_name(name, std::array{ToggleType::Bool, ToggleType::Int, ToggleType::Real, ToggleType::String, ToggleType::Choice}, &toggle_type_name, "type");
}

inline ToggleMode mode_from_name(std::string const & name)
{
    return enum_from_name(name, std::array{ToggleMode::Live, ToggleMode::Latched, ToggleMode::Lookup}, &toggle_mode_name, "mode");
}

inline ToggleLayer layer_from_name(std::string const & name)
{
    return enum_from_name(name, std::array{ToggleLayer::Default, ToggleLayer::User, ToggleLayer::Session, ToggleLayer::Runtime, ToggleLayer::Test}, &toggle_layer_name, "layer");
}

inline ToggleCategory category_from_name(std::string const & name)
{
    return enum_from_name(name, std::array{ToggleCategory::Release, ToggleCategory::Ops, ToggleCategory::Experiment, ToggleCategory::Preference, ToggleCategory::Debug}, &toggle_category_name, "category");
}

// Build a declaration from Python keywords. Enumerations travel as their
// lowercase names, which is what a Python declaration writes.
ToggleSpec make_spec(pybind11::kwargs const & kw)
{
    namespace py = pybind11;
    ToggleSpec spec;
    auto take = [&kw](char const * name) -> py::object
    {
        return kw.contains(name) ? py::reinterpret_borrow<py::object>(kw[name]) : py::none();
    };
    for (auto const & item : kw)
    {
        static std::set<std::string> const known{"key", "type", "default", "doc", "owner", "category", "mode", "min", "max", "choices", "expires", "layers", "gui_only"};
        auto const name = item.first.cast<std::string>();
        if (!known.contains(name))
        {
            throw py::type_error(std::format("unknown declaration field \"{}\"", name));
        }
    }
    if (!kw.contains("key") || !kw.contains("type") || !kw.contains("default"))
    {
        throw py::type_error("a declaration needs key, type and default");
    }
    spec.key = kw["key"].cast<std::string>();
    spec.type = type_from_name(kw["type"].cast<std::string>());
    spec.default_value = kw["default"].cast<ToggleValue>();
    if (py::object const v = take("doc"); !v.is_none())
    {
        spec.doc = v.cast<std::string>();
    }
    if (py::object const v = take("owner"); !v.is_none())
    {
        spec.owner = v.cast<std::string>();
    }
    if (py::object const v = take("category"); !v.is_none())
    {
        spec.category = category_from_name(v.cast<std::string>());
    }
    if (py::object const v = take("mode"); !v.is_none())
    {
        spec.mode = mode_from_name(v.cast<std::string>());
    }
    if (py::object const v = take("min"); !v.is_none())
    {
        spec.min_value = v.cast<double>();
    }
    if (py::object const v = take("max"); !v.is_none())
    {
        spec.max_value = v.cast<double>();
    }
    if (py::object const v = take("choices"); !v.is_none())
    {
        spec.choices = v.cast<std::vector<std::string>>();
    }
    if (py::object const v = take("expires"); !v.is_none())
    {
        spec.expires = v.cast<std::string>();
    }
    if (py::object const v = take("layers"); !v.is_none())
    {
        spec.layers = toggle_layer_bit(ToggleLayer::Default);
        for (auto const & name : v.cast<std::vector<std::string>>())
        {
            spec.layers |= toggle_layer_bit(layer_from_name(name));
        }
    }
    if (py::object const v = take("gui_only"); !v.is_none())
    {
        spec.gui_only = v.cast<bool>();
    }
    return spec;
}

pybind11::dict spec_to_dict(ToggleSpec const & spec)
{
    namespace py = pybind11;
    py::dict out;
    out["key"] = spec.key;
    out["type"] = toggle_type_name(spec.type);
    out["default"] = spec.default_value;
    out["doc"] = spec.doc;
    out["owner"] = spec.owner;
    out["category"] = toggle_category_name(spec.category);
    out["mode"] = toggle_mode_name(spec.mode);
    out["min"] = spec.min_value ? py::cast(*spec.min_value) : py::none();
    out["max"] = spec.max_value ? py::cast(*spec.max_value) : py::none();
    out["choices"] = spec.choices;
    out["expires"] = spec.expires;
    py::list layers;
    for (size_t i = 1; i < TOGGLE_LAYER_COUNT; ++i)
    {
        if ((spec.layers & (1U << i)) != 0)
        {
            layers.append(toggle_layer_name(static_cast<ToggleLayer>(i)));
        }
    }
    out["layers"] = layers;
    out["gui_only"] = spec.gui_only;
    return out;
}

pybind11::dict change_to_dict(ToggleChange const & change)
{
    pybind11::dict out;
    out["key"] = change.key;
    out["old"] = change.old_value;
    out["new"] = change.new_value;
    out["layer"] = toggle_layer_name(change.layer);
    out["source"] = change.source;
    return out;
}

// Hold a Python callable that is released under the GIL, since a registry
// change may drop the last reference from a thread that does not hold it.
inline std::shared_ptr<pybind11::function> hold_callback(pybind11::function const & f)
{
    return {new pybind11::function(f), [](pybind11::function * p)
            {
                if (Py_IsInitialized() != 0)
                {
                    pybind11::gil_scoped_acquire const acquire;
                    delete p; // NOLINT(cppcoreguidelines-owning-memory)
                }
            }};
}

} /* end namespace detail */

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapToggleWatch
    : public WrapBase<WrapToggleWatch, ToggleWatch>
{

public:

    using base_type = WrapBase<WrapToggleWatch, ToggleWatch>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapToggleWatch(pybind11::module & mod, char const * pyname, char const * pydoc)
        : base_type(mod, pyname, pydoc)
    {
        (*this)
            .def("unsubscribe", &wrapped_type::reset)
            .def_property_readonly("active", &wrapped_type::active)
            //
            ;
    }

}; /* end class WrapToggleWatch */

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapToggleRegistry
    : public WrapBase<WrapToggleRegistry, ToggleRegistry>
{

public:

    using base_type = WrapBase<WrapToggleRegistry, ToggleRegistry>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapToggleRegistry(pybind11::module & mod, char const * pyname, char const * pydoc);

    static pybind11::dict explain(wrapped_type const & self, std::string const & key);
    static pybind11::list warnings(wrapped_type const & self);
    static ToggleWatch on_change(wrapped_type & self, std::string const & pattern, pybind11::function const & callback);

}; /* end class WrapToggleRegistry */

WrapToggleRegistry::WrapToggleRegistry(pybind11::module & mod, char const * pyname, char const * pydoc)
    : base_type(mod, pyname, pydoc)
{
    namespace py = pybind11;

    (*this)
        .def(py::init<>())
        .def_property_readonly_static(
            "instance",
            [](py::object const &) -> auto &
            { return wrapped_type::instance(); })
        .def_static("valid_key", &wrapped_type::valid_key, py::arg("key"))
        .def_static("today", &wrapped_type::today)
        .def_static("config_home", &wrapped_type::config_home)
        .def_static("default_user_file", &wrapped_type::default_user_file)
        .def_readonly_static("FILE_FORMAT", &wrapped_type::FILE_FORMAT)
        //
        ;

    (*this)
        .def(
            "declare",
            [](wrapped_type & self, py::kwargs const & kw)
            { self.declare(detail::make_spec(kw)); })
        .def(
            "declare_family",
            [](wrapped_type & self, std::string const & pattern, py::kwargs const & kw)
            {
                py::kwargs fields; // NOLINT(misc-const-correctness) Item assignment mutates it.
                for (auto const & item : kw)
                {
                    fields[item.first] = item.second;
                }
                fields["key"] = "family";
                self.declare_family(pattern, detail::make_spec(fields));
            },
            py::arg("pattern"))
        .def("retire", &wrapped_type::retire, py::arg("old_key"), py::arg("new_key"), py::arg("until"))
        .def("declared", &wrapped_type::declared, py::arg("key"))
        .def("__contains__", &wrapped_type::declared, py::arg("key"))
        .def("keys", &wrapped_type::keys)
        .def(
            "spec",
            [](wrapped_type const & self, std::string const & key)
            { return detail::spec_to_dict(self.spec(key)); },
            py::arg("key"))
        //
        ;

    // Reads and writes. Item access writes the runtime layer.
    (*this)
        .def("get", &wrapped_type::get, py::arg("key"))
        .def("__getitem__", &wrapped_type::get, py::arg("key"))
        .def("choice_index", &wrapped_type::choice_index, py::arg("key"))
        .def(
            "set",
            [](wrapped_type & self, std::string const & key, ToggleValue const & value, std::string const & layer, std::string const & source)
            {
                py::gil_scoped_release const release;
                self.set(key, value, detail::layer_from_name(layer), source);
            },
            py::arg("key"),
            py::arg("value"),
            py::arg("layer") = "runtime",
            py::arg("source") = "")
        .def(
            "__setitem__",
            [](wrapped_type & self, std::string const & key, ToggleValue const & value)
            {
                py::gil_scoped_release const release;
                self.set(key, value, ToggleLayer::Runtime, "");
            },
            py::arg("key"),
            py::arg("value"))
        .def(
            "set_text",
            [](wrapped_type & self, std::string const & key, std::string const & text, std::string const & layer, std::string const & source)
            {
                py::gil_scoped_release const release;
                self.set_text(key, text, detail::layer_from_name(layer), source);
            },
            py::arg("key"),
            py::arg("text"),
            py::arg("layer") = "session",
            py::arg("source") = "")
        .def(
            "unset",
            [](wrapped_type & self, std::string const & key, std::string const & layer)
            {
                py::gil_scoped_release const release;
                self.unset(key, detail::layer_from_name(layer));
            },
            py::arg("key"),
            py::arg("layer") = "runtime")
        .def("apply_set_arguments", &wrapped_type::apply_set_arguments, py::arg("arguments"), py::call_guard<py::gil_scoped_release>())
        .def("apply_session_json", &wrapped_type::apply_session_json, py::arg("text"), py::arg("source") = "SOLVCON_SETTINGS", py::call_guard<py::gil_scoped_release>())
        .def("begin_batch", &wrapped_type::begin_batch)
        .def("end_batch", &wrapped_type::end_batch, py::call_guard<py::gil_scoped_release>())
        .def("abort_batch", &wrapped_type::abort_batch)
        //
        ;

    // Provenance, observation and hygiene.
    (*this)
        .def("explain", &explain, py::arg("key"))
        .def("report", &wrapped_type::report)
        .def("on_change", &on_change, py::arg("pattern"), py::arg("callback"))
        .def("clear_observers", &wrapped_type::clear_observers)
        .def("settle", &wrapped_type::settle, py::arg("strict") = false)
        .def_property_readonly("settled", &wrapped_type::settled)
        .def("pending_keys", &wrapped_type::pending_keys)
        .def("warnings", &warnings)
        .def("clear_warnings", &wrapped_type::clear_warnings)
        .def("unread_keys", &wrapped_type::unread_keys)
        .def("reset_read_marks", &wrapped_type::reset_read_marks)
        .def("check_lifecycle", &wrapped_type::check_lifecycle, py::arg("today"))
        //
        ;

    // The user file.
    (*this)
        .def("load_user_file", &wrapped_type::load_user_file, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def("ensure_user_file_loaded", &wrapped_type::ensure_user_file_loaded, py::call_guard<py::gil_scoped_release>())
        .def(
            "save_user_file",
            [](wrapped_type & self, std::optional<std::string> const & path)
            {
                py::gil_scoped_release const release;
                if (path)
                {
                    self.save_user_file(*path);
                }
                else
                {
                    self.save_user_file();
                }
            },
            py::arg("path") = py::none())
        .def_property_readonly("user_file", &wrapped_type::user_file)
        //
        ;
}

pybind11::dict WrapToggleRegistry::explain(wrapped_type const & self, std::string const & key)
{
    namespace py = pybind11;
    ToggleExplanation const ex = self.explain(key);
    py::dict out;
    out["key"] = ex.key;
    out["value"] = ex.value;
    out["layer"] = toggle_layer_name(ex.layer);
    out["source"] = ex.source;
    out["default"] = ex.default_value;
    py::dict layers;
    for (size_t i = 0; i < TOGGLE_LAYER_COUNT; ++i)
    {
        if (std::optional<ToggleValue> const & value = ex.layer_values[i]; value)
        {
            py::dict slot;
            slot["value"] = *value;
            slot["source"] = ex.layer_sources[i];
            layers[toggle_layer_name(static_cast<ToggleLayer>(i))] = slot;
        }
    }
    out["layers"] = layers;
    out["restart_pending"] = ex.restart_pending;
    out["spec"] = detail::spec_to_dict(ex.spec);
    return out;
}

pybind11::list WrapToggleRegistry::warnings(wrapped_type const & self)
{
    pybind11::list out;
    for (ToggleWarning const & w : self.warnings())
    {
        pybind11::dict item;
        item["key"] = w.key;
        item["source"] = w.source;
        item["message"] = w.message;
        out.append(item);
    }
    return out;
}

ToggleWatch WrapToggleRegistry::on_change(wrapped_type & self, std::string const & pattern, pybind11::function const & callback)
{
    namespace py = pybind11;
    auto holder = detail::hold_callback(callback);
    // The callback runs on the writer's thread, so it takes the GIL itself and
    // never lets a Python error escape into the registry.
    // NOLINTNEXTLINE(bugprone-exception-escape)
    auto wrapped = [holder](ToggleChange const & change)
    {
        try
        {
            py::gil_scoped_acquire const acquire;
            try
            {
                (*holder)(detail::change_to_dict(change));
            }
            catch (py::error_already_set & e)
            {
                e.discard_as_unraisable("solvcon.ToggleRegistry on_change callback");
            }
        }
        // NOLINTNEXTLINE(bugprone-empty-catch)
        catch (...)
        {
        }
    };
    return self.on_change(pattern, std::move(wrapped));
}

void wrap_ToggleRegistry(pybind11::module & mod)
{
    namespace py = pybind11;

    WrapToggleWatch::commit(mod, "ToggleWatch", "Subscription to a registry key or prefix; dropping it unsubscribes.");
    WrapToggleRegistry::commit(mod, "ToggleRegistry", "The declared settings registry.");

    // Release the callbacks of the process registry while Python is alive.
    py::module_::import("atexit").attr("register")(
        py::cpp_function([]()
                         { ToggleRegistry::instance().clear_observers(); }));
}

} /* end namespace python */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
