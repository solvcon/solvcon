#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Draw the domain's boundary (feature) edges as one bold colored overlay.
 *
 * @ingroup group_domain
 */

#include <solvcon/pilot/common/common_detail.hpp> // Must be the first include.

#include <solvcon/pilot/visual/RScreenLines.hpp>

#include <solvcon/solvcon.hpp>

#include <memory>

namespace solvcon
{

/**
 * @brief The domain's boundary (feature) edges drawn as one bold colored
 * overlay over the hairline wireframe.
 *
 * The edges are the rim edges of every boundary face, gathered across all
 * boundary sets and drawn as smooth lines of a fixed width on screen in a
 * single color, so the whole domain outline reads as one distinct layer. This
 * complements the per-set highlight (RBoundary), which colors one set at a
 * time.
 *
 * @ingroup group_domain
 */
class RFeatureEdges
    : public RScreenLines
{

public:

    /// The width of the lines in logical pixels.
    static constexpr float WIDTH = 2.0f;

    explicit RFeatureEdges(std::shared_ptr<StaticMesh> const & mesh);

}; /* end class RFeatureEdges */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
