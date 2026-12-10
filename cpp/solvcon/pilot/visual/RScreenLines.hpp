#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * Mesh edges drawn as lines of a fixed width on screen.
 *
 * @ingroup group_domain
 */

#include <solvcon/pilot/common/common_detail.hpp> // Must be the first include.

#include <solvcon/pilot/visual/RDrawable.hpp>

#include <solvcon/solvcon.hpp>

namespace solvcon
{

/**
 * @brief Edges between mesh nodes drawn as smooth lines of a width in
 * logical pixels, whatever the zoom.
 *
 * Line width is clamped to one pixel in the core profile, so each edge is a
 * quad the vertex shader widens on screen and pushes slightly toward the eye,
 * over the coplanar wireframe and surface. The fragment shader fades the last
 * pixel of the width, and each end overshoots by half the width to fill the
 * corner where edges meet.
 *
 * @ingroup group_domain
 */
class RScreenLines
    : public RDrawable
{

public:

    /// Draw the edges whose node pairs @p ends holds, two node indices per
    /// edge; an edge listed twice is drawn once.
    RScreenLines(StaticMesh const & mh, SimpleCollector<uint32_t> const & ends, float width);

    /// Draw each indexed XYZ quad's perimeter with the given width in logical pixels.
    RScreenLines(SimpleArray<float> const & vertices, SimpleArray<uint32_t> const & quads, float width);

    bool hasGeometry() const { return m_indices.size() > 0; }

    /// The width of the lines in logical pixels.
    float width() const { return m_width; }

protected:

    RMaterial::Kind materialKind() const override { return RMaterial::Kind::ScreenLine; }

    QRhiGraphicsPipeline::Topology topology() const override { return QRhiGraphicsPipeline::Triangles; }

    QRhiVertexInputLayout vertexInputLayout() const override;

    void createGeometry(QRhi * rhi, QRhiResourceUpdateBatch * batch) override;

    QVector4D auxUniform() const override;

    // The soft edge is see-through; were it to write its depth, a patch drawn
    // later would be cut where the edge fades out.
    bool depthWrite() const override { return false; }

private:

    template <typename T>
    void buildEdges(SimpleArray<T> const & coords, SimpleCollector<uint32_t> const & ends);

    float m_width;

    // Per corner: [x, y, z] of its end, [x, y, z] of the other end, and the
    // side: +1 or -1 at the first end of the edge, -2 or +2 at the second.
    SimpleCollector<float> m_corners;
    SimpleCollector<uint32_t> m_indices;

}; /* end class RScreenLines */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
