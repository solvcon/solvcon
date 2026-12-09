/*
 * Copyright (c) 2022, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/toggle/pymod/toggle_pymod.hpp> // Must be the first include.

#ifdef SOLVCON_METAL
#include <solvcon/device/metal/metal.hpp>
#endif // SOLVCON_METAL

namespace solvcon
{

namespace python
{

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapCommandLineInfo
    : public WrapBase<WrapCommandLineInfo, CommandLineInfo>
{

public:

    using base_type = WrapBase<WrapCommandLineInfo, CommandLineInfo>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapCommandLineInfo(pybind11::module & mod, char const * pyname, char const * pydoc);

}; /* end class WrapCommandLineInfo */

WrapCommandLineInfo::WrapCommandLineInfo(pybind11::module & mod, char const * pyname, char const * pydoc)
    : base_type(mod, pyname, pydoc)
{
    (*this)
        .def("freeze", &wrapped_type::freeze)
        .def_property_readonly("frozen", &wrapped_type::frozen)
        .def_property_readonly("populated", &wrapped_type::populated)
        .def_property_readonly("populated_argv", &wrapped_type::populated_argv)
        .def_property_readonly("executable_basename", &wrapped_type::executable_basename)
        .def_property("python_argv", &wrapped_type::python_argv, &wrapped_type::set_python_argv);
}

class SOLVCON_PYTHON_WRAPPER_VISIBILITY WrapProcessInfo
    : public WrapBase<WrapProcessInfo, ProcessInfo>
{

public:

    using base_type = WrapBase<WrapProcessInfo, ProcessInfo>;
    using wrapped_type = typename base_type::wrapped_type;

    friend root_base_type;

protected:

    WrapProcessInfo(pybind11::module & mod, char const * pyname, char const * pydoc);

}; /* end class WrapProcessInfo */

WrapProcessInfo::WrapProcessInfo(pybind11::module & mod, char const * pyname, char const * pydoc)
    : base_type(mod, pyname, pydoc)
{
    namespace py = pybind11;
    (*this)
        .def_property_readonly_static(
            "instance",
            [](py::object const &) -> auto &
            {
                return wrapped_type::instance();
            })
        .def(
            "set_environment_variables",
            [](wrapped_type & self) -> auto &
            {
                return self.set_environment_variables();
            },
            py::return_value_policy::reference_internal)
        .def_property_readonly(
            "command_line",
            [](wrapped_type & self) -> auto &
            {
                return self.command_line();
            },
            py::return_value_policy::reference_internal);
}

void wrap_ProcessInfo(pybind11::module & mod)
{
    WrapCommandLineInfo::commit(mod, "CommandLineInfo", "CommandLineInfo");
    WrapProcessInfo::commit(mod, "ProcessInfo", "ProcessInfo");

#ifdef SOLVCON_METAL
    mod.attr("METAL_BUILT") = true;
#else // SOLVCON_METAL
    mod.attr("METAL_BUILT") = false;
#endif // SOLVCON_METAL
    mod.def(
        "metal_running",
        []()
        {
#ifdef SOLVCON_METAL
            return ::solvcon::device::MetalManager::instance().started();
#else // SOLVCON_METAL
            return false;
#endif // SOLVCON_METAL
        });
}

} /* end namespace python */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
