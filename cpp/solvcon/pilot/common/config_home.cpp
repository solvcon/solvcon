/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/common/config_home.hpp> // Must be the first include.
#include <solvcon/toggle/toggle.hpp>

#include <QDir>

namespace solvcon
{

QString configPath(QString const & name)
{
    return QDir(QString::fromStdString(ToggleRegistry::config_home())).filePath(name);
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
