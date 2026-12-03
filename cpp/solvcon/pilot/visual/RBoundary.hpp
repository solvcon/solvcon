#pragma once

/*
 * Copyright (c) 2025, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Draw a single mesh boundary set: its edges as smooth lines of a fixed width
 * on screen, and in 3D its faces as a tinted patch of the surface.
 *
 * @ingroup group_domain
 */

#include <solvcon/pilot/common/common_detail.hpp> // Must be the first include.

#include <solvcon/pilot/visual/RScreenLines.hpp>

#include <solvcon/solvcon.hpp>

#include <array>
#include <memory>

namespace solvcon
{

/// The color of boundary set @p ibc, from a palette that people with a color
/// vision deficiency still tell apart (Okabe and Ito); it repeats for meshes
/// with many sets.
std::array<float, 3> boundary_color(int ibc);

/**
 * @brief The edges of a single boundary set drawn as smooth colored lines.
 *
 * A 2D set is a chain of edges, all of them drawn in the set color. A 3D set
 * is a patch of the surface, whose own edges the wireframe already shows;
 * only the rim of the patch, where it meets another set or ends, is drawn, in
 * a neutral slate, and the patch itself is tinted by @ref RBoundaryPatch.
 *
 * @ingroup group_domain
 */
class RBoundary
    : public RScreenLines
{

public:

    /// The width of the lines of a 2D set, and of the rim of a 3D one, in
    /// logical pixels.
    static constexpr float WIDTH = 3.0f;
    static constexpr float RIM_WIDTH = 2.0f;

    RBoundary(std::shared_ptr<StaticMesh> const & mesh, int ibc);

    int ibc() const { return m_ibc; }

private:

    int m_ibc = -1;

}; /* end class RBoundary */

/**
 * @brief The faces of a single boundary set of a 3D mesh, shaded in a light
 * tint of the set color over the surface.
 *
 * @ingroup group_domain
 */
class RBoundaryPatch
    : public RDrawable
{

public:

    RBoundaryPatch(std::shared_ptr<StaticMesh> const & mesh, int ibc);

    int ibc() const { return m_ibc; }

    bool hasGeometry() const { return m_indices.size() > 0; }

protected:

    RMaterial::Kind materialKind() const override { return RMaterial::Kind::Lit; }

    QRhiGraphicsPipeline::Topology topology() const override { return QRhiGraphicsPipeline::Triangles; }

    QRhiVertexInputLayout vertexInputLayout() const override;

    void createGeometry(QRhi * rhi, QRhiResourceUpdateBatch * batch) override;

    // Over the surface, which sinks by two, and under the coplanar wireframe.
    int depthBias() const override { return 1; }
    float slopeScaledDepthBias() const override { return 0.5f; }

private:

    int m_ibc = -1;

    // Interleaved [x, y, z, nx, ny, nz] per vertex, one flat normal per face.
    SimpleCollector<float> m_vertices;
    SimpleCollector<uint32_t> m_indices;

}; /* end class RBoundaryPatch */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
