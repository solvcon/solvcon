/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/visual/RFeatureEdges.hpp> // Must be the first include.

#include <solvcon/pilot/common/render_misc.hpp>

#include <array>

namespace solvcon
{

namespace
{

// A dark slate, the color drawings give an outline: apart from the hairline
// black wireframe by its width, and from the colors of the boundary sets.
constexpr std::array<float, 3> FEATURE_COLOR{0.20f, 0.22f, 0.25f};

} /* end namespace */

namespace
{

SimpleCollector<uint32_t> feature_ends(StaticMesh const & mh)
{
    // Every boundary face, across all sets, contributes its rim edges.
    SimpleCollector<uint32_t> ends;
    SimpleArray<int32_t> const & bndfcs = mh.bndfcs();
    for (ssize_t ibnd = 0; ibnd < bndfcs.shape(0); ++ibnd)
    {
        append_face_edges(mh, bndfcs(ibnd, 0), ends);
    }
    return ends;
}

} /* end namespace */

RFeatureEdges::RFeatureEdges(std::shared_ptr<StaticMesh> const & mesh)
    : RScreenLines(*mesh, feature_ends(*mesh), WIDTH)
{
    setColor(QVector4D(FEATURE_COLOR[0], FEATURE_COLOR[1], FEATURE_COLOR[2], 1.0f));
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
