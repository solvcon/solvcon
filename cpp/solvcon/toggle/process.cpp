/*
 * Copyright (c) 2022, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/toggle/process.hpp>
#ifdef SOLVCON_METAL
#include <solvcon/device/metal/metal.hpp>
#endif // SOLVCON_METAL

#include <cstdlib>

namespace solvcon
{

int setenv(const char * name, const char * value, int overwrite)
{
#ifdef _WIN32
    int errcode = 0;
    if (!overwrite)
    {
        size_t envsize = 0;
        errcode = getenv_s(&envsize, NULL, 0, name);
        if (errcode || envsize)
        {
            return errcode;
        }
    }
    return _putenv_s(name, value);
#else // _WIN32
    // NOLINTNEXTLINE(concurrency-mt-unsafe) TODO: make the wrapper thread safe.
    return ::setenv(name, value, overwrite);
#endif // _WIN32
}

// NOLINTNEXTLINE(modernize-use-equals-default) lack of SOLVCON_METAL
ProcessInfo::ProcessInfo()
{
#ifdef SOLVCON_METAL
    solvcon::device::MetalManager::instance();
#endif // SOLVCON_METAL
}

ProcessInfo & ProcessInfo::set_environment_variables()
{
    // No process environment variables need to be set at present.
    return *this;
}

ProcessInfo & ProcessInfo::instance()
{
    static ProcessInfo inst;
    return inst;
}

void CommandLineInfo::populate(int argc, char ** argv, bool repopulate)
{
    if (!m_frozen && (!m_populated || repopulate))
    {
        m_populated_argv.clear();
        m_populated_argv.reserve(argc);
        size_t nchar = 0;
        for (int i = 0; i < argc; ++i)
        {
            m_populated_argv.emplace_back(argv[i]);
            nchar += m_populated_argv.back().size() + 1;
        }
        m_populated = true;
        // Determine Python entry-point mode.
        {
            // Populate char buffer.
            m_python_main_argv_char = SimpleArray<char>(nchar);
            m_python_main_argv_ptr = SimpleArray<char *>(argc);
            m_python_main_argc = 0;
            size_t ichar = 0;
            size_t icnt = 0;
            for (int i = 0; i < argc; ++i)
            {
                std::string const & arg = m_populated_argv[i];
                if ("--mode=python" == arg)
                {
                    m_python_main = true;
                }
                else
                {
                    ++m_python_main_argc;
                    m_python_main_argv_ptr[icnt++] = &m_python_main_argv_char[ichar];
                    for (size_t j = 0; j < arg.size(); ++j)
                    {
                        m_python_main_argv_char[ichar++] = arg[j];
                    }
                    m_python_main_argv_char[ichar++] = 0;
                }
            }
        }
        // Copy to other containers.
        m_python_argv = m_populated_argv;
        // Get executable base name.
        if (!m_populated_argv.empty())
        {
            std::string const & path = m_populated_argv.front();
            if (!path.empty())
            {
                size_t idx = path.find_last_of("/\\");
                idx = (idx < path.size()) ? idx + 1 : 0;
                m_executable_basename = path.substr(idx);
            }
        }
    }
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
