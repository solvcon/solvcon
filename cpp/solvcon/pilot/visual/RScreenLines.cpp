/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/visual/RScreenLines.hpp> // Must be the first include.

#include <algorithm>
#include <set>
#include <utility>

namespace solvcon
{

namespace
{

constexpr int FLOATS_PER_CORNER = 7;

// How far the lines are pulled toward the eye, in normalized depth, to win the
// depth test against the coplanar wireframe and surface. Perspective packs
// the far depths tight, so a larger pull would let an edge behind the mesh
// show through near the silhouette.
constexpr float DEPTH_NUDGE = 2.0e-6f;

} /* end namespace */

RScreenLines::RScreenLines(StaticMesh const & mh, SimpleCollector<uint32_t> const & ends, float width)
    : m_width(width)
{
    buildEdges(mh.ndcrd(), ends);
}

RScreenLines::RScreenLines(SimpleArray<float> const & vertices, SimpleArray<uint32_t> const & quads, float width)
    : m_width(width)
{
    SimpleCollector<uint32_t> ends;
    ends.reserve(quads.shape(0) * 8);
    for (ssize_t ifc = 0; ifc < quads.shape(0); ++ifc)
    {
        for (size_t corner = 0; corner < 4; ++corner)
        {
            ends.push_back(quads(ifc, corner));
            ends.push_back(quads(ifc, (corner + 1) % 4));
        }
    }
    buildEdges(vertices, ends);
}

template <typename T>
void RScreenLines::buildEdges(SimpleArray<T> const & coords, SimpleCollector<uint32_t> const & ends)
{
    auto node = [&coords](uint32_t ind, ssize_t dim) -> float
    { return (dim < coords.shape(1)) ? static_cast<float>(coords(ind, dim)) : 0.0f; };

    std::set<std::pair<uint32_t, uint32_t>> drawn;
    for (size_t ie = 0; ie + 1 < ends.size(); ie += 2)
    {
        uint32_t const i0 = ends[ie];
        uint32_t const i1 = ends[ie + 1];
        if (i0 == i1 || !drawn.insert(std::minmax(i0, i1)).second)
        {
            continue;
        }
        // The two corners at an end sit on opposite sides. Seen from the
        // other end the sides swap, so the corners there carry the opposite
        // signs, doubled to tell the shader which end they are at.
        uint32_t const ends_of[4][2] = {{i0, i1}, {i0, i1}, {i1, i0}, {i1, i0}};
        float const sides[4] = {1.0f, -1.0f, -2.0f, 2.0f};
        uint32_t const base = static_cast<uint32_t>(m_corners.size() / FLOATS_PER_CORNER);
        for (int k = 0; k < 4; ++k)
        {
            for (size_t dim = 0; dim < 3; ++dim)
            {
                m_corners.push_back(node(ends_of[k][0], dim));
            }
            for (size_t dim = 0; dim < 3; ++dim)
            {
                m_corners.push_back(node(ends_of[k][1], dim));
            }
            m_corners.push_back(sides[k]);
        }
        for (uint32_t const corner : {0u, 1u, 2u, 1u, 3u, 2u})
        {
            m_indices.push_back(base + corner);
        }
    }
}

QRhiVertexInputLayout RScreenLines::vertexInputLayout() const
{
    QRhiVertexInputLayout layout;
    layout.setBindings({{FLOATS_PER_CORNER * sizeof(float)}});
    layout.setAttributes({
        {0, 0, QRhiVertexInputAttribute::Float3, 0},
        {0, 1, QRhiVertexInputAttribute::Float3, 3 * sizeof(float)},
        {0, 2, QRhiVertexInputAttribute::Float, 6 * sizeof(float)},
    });
    return layout;
}

void RScreenLines::createGeometry(QRhi * rhi, QRhiResourceUpdateBatch * batch)
{
    if (0 == m_corners.size() || 0 == m_indices.size())
    {
        return;
    }

    quint32 const vbytes = static_cast<quint32>(m_corners.size() * sizeof(float));
    m_vbuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::VertexBuffer, vbytes));
    m_vbuf->create();
    batch->uploadStaticBuffer(m_vbuf.get(), m_corners.data());
    m_vertex_count = static_cast<quint32>(m_corners.size() / FLOATS_PER_CORNER);

    quint32 const ibytes = static_cast<quint32>(m_indices.size() * sizeof(uint32_t));
    m_ibuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::IndexBuffer, ibytes));
    m_ibuf->create();
    batch->uploadStaticBuffer(m_ibuf.get(), m_indices.data());
    m_index_count = static_cast<quint32>(m_indices.size());
}

QVector4D RScreenLines::auxUniform() const
{
    float const half = 0.5f * m_width * m_device_pixel_ratio;
    return QVector4D(
        static_cast<float>(std::max(m_viewport.width(), 1)),
        static_cast<float>(std::max(m_viewport.height(), 1)),
        half,
        DEPTH_NUDGE);
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
