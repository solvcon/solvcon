/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/common/render_misc.hpp> // Must be the first include.

namespace solvcon
{

void append_face_edges(StaticMesh const & mh, int32_t ifc, SimpleCollector<uint32_t> & ends)
{
    int32_t const nnd = mh.fcnds(ifc, 0);
    for (int32_t ind = 1; ind <= nnd; ++ind)
    {
        ends.push_back(static_cast<uint32_t>(mh.fcnds(ifc, ind)));
        int32_t const next = (ind == nnd) ? 1 : ind + 1;
        ends.push_back(static_cast<uint32_t>(mh.fcnds(ifc, next)));
        if (2 == nnd)
        {
            break; // A 2D face is one edge; avoid drawing it twice.
        }
    }
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
