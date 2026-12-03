/*
 * Copyright (c) 2025, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/visual/RBoundary.hpp> // Must be the first include.

#include <solvcon/pilot/common/render_misc.hpp>

#include <QVector3D>

#include <map>
#include <utility>

namespace solvcon
{

namespace
{

/// The edges of boundary set @p ibc as node-index pairs: every edge of a 2D
/// set, and the rim of a 3D set, the edges only one of its faces has.
SimpleCollector<uint32_t> boundary_ends(StaticMesh const & mh, int ibc)
{
    SimpleCollector<uint32_t> ends;
    SimpleArray<int32_t> const & bndfcs = mh.bndfcs();
    for (ssize_t ibnd = 0; ibnd < bndfcs.shape(0); ++ibnd)
    {
        if (bndfcs(ibnd, 1) == ibc)
        {
            append_face_edges(mh, bndfcs(ibnd, 0), ends);
        }
    }
    if (3 != mh.ndim())
    {
        return ends;
    }

    std::map<std::pair<uint32_t, uint32_t>, int> faces_of;
    for (size_t ie = 0; ie + 1 < ends.size(); ie += 2)
    {
        ++faces_of[std::minmax(ends[ie], ends[ie + 1])];
    }
    SimpleCollector<uint32_t> rim;
    for (auto const & [edge, count] : faces_of)
    {
        if (1 == count)
        {
            rim.push_back(edge.first);
            rim.push_back(edge.second);
        }
    }
    return rim;
}

constexpr std::array<float, 3> RIM_COLOR{0.20f, 0.22f, 0.25f};

/// Blend the set color toward white, so the shaded patch reads as a tint of
/// the surface and its rim, in the full color, stands out from it.
constexpr float PATCH_TINT = 0.45f;

} /* end namespace */

std::array<float, 3> boundary_color(int ibc)
{
    // Okabe-Ito vermillion, blue, bluish green, orange, reddish purple, and
    // sky blue; the yellow and the black are left out, the one too faint on
    // the white ground and the other the color of the wireframe.
    static const std::array<std::array<float, 3>, 6> palette{{
        {0.835f, 0.369f, 0.000f},
        {0.000f, 0.447f, 0.698f},
        {0.000f, 0.620f, 0.451f},
        {0.902f, 0.624f, 0.000f},
        {0.800f, 0.475f, 0.655f},
        {0.337f, 0.706f, 0.914f},
    }};
    return palette.at(static_cast<size_t>(ibc < 0 ? 0 : ibc) % palette.size());
}

RBoundary::RBoundary(std::shared_ptr<StaticMesh> const & mesh, int ibc)
    : RScreenLines(*mesh, boundary_ends(*mesh, ibc), (3 == mesh->ndim()) ? RIM_WIDTH : WIDTH)
    , m_ibc(ibc)
{
    // A 3D set reads by the tint of its patch; its rim, shared with the set
    // next to it, takes a neutral slate rather than either set's color.
    std::array<float, 3> const color = (3 == mesh->ndim()) ? RIM_COLOR : boundary_color(ibc);
    setColor(QVector4D(color[0], color[1], color[2], 1.0f));
}

RBoundaryPatch::RBoundaryPatch(std::shared_ptr<StaticMesh> const & mesh, int ibc)
    : m_ibc(ibc)
{
    StaticMesh const & mh = *mesh;
    auto node = [&mh](int32_t ind)
    {
        return QVector3D(
            static_cast<float>(mh.ndcrd(ind, 0)),
            static_cast<float>(mh.ndcrd(ind, 1)),
            static_cast<float>(mh.ndcrd(ind, 2)));
    };
    SimpleArray<int32_t> const & bndfcs = mh.bndfcs();
    for (ssize_t ibnd = 0; 3 == mh.ndim() && ibnd < bndfcs.shape(0); ++ibnd)
    {
        if (bndfcs(ibnd, 1) != ibc)
        {
            continue;
        }
        int32_t const ifc = bndfcs(ibnd, 0);
        int32_t const nnd = mh.fcnds(ifc, 0);
        if (nnd < 3)
        {
            continue;
        }
        QVector3D const a = node(mh.fcnds(ifc, 1));
        QVector3D const normal = QVector3D::normal(a, node(mh.fcnds(ifc, 2)), node(mh.fcnds(ifc, 3)));
        uint32_t const base = static_cast<uint32_t>(m_vertices.size() / 6);
        for (int32_t k = 1; k <= nnd; ++k)
        {
            QVector3D const p = node(mh.fcnds(ifc, k));
            for (float const v : {p.x(), p.y(), p.z(), normal.x(), normal.y(), normal.z()})
            {
                m_vertices.push_back(v);
            }
        }
        for (int32_t k = 1; k + 1 < nnd; ++k)
        {
            m_indices.push_back(base);
            m_indices.push_back(base + static_cast<uint32_t>(k));
            m_indices.push_back(base + static_cast<uint32_t>(k + 1));
        }
    }

    std::array<float, 3> const color = boundary_color(ibc);
    auto tint = [](float c)
    { return c + (1.0f - c) * PATCH_TINT; };
    setColor(QVector4D(tint(color[0]), tint(color[1]), tint(color[2]), 1.0f));
}

QRhiVertexInputLayout RBoundaryPatch::vertexInputLayout() const
{
    QRhiVertexInputLayout layout;
    layout.setBindings({{6 * sizeof(float)}});
    layout.setAttributes({
        {0, 0, QRhiVertexInputAttribute::Float3, 0},
        {0, 1, QRhiVertexInputAttribute::Float3, 3 * sizeof(float)},
    });
    return layout;
}

void RBoundaryPatch::createGeometry(QRhi * rhi, QRhiResourceUpdateBatch * batch)
{
    if (0 == m_vertices.size() || 0 == m_indices.size())
    {
        return;
    }

    quint32 const vbytes = static_cast<quint32>(m_vertices.size() * sizeof(float));
    m_vbuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::VertexBuffer, vbytes));
    m_vbuf->create();
    batch->uploadStaticBuffer(m_vbuf.get(), m_vertices.data());
    m_vertex_count = static_cast<quint32>(m_vertices.size() / 6);

    quint32 const ibytes = static_cast<quint32>(m_indices.size() * sizeof(uint32_t));
    m_ibuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::IndexBuffer, ibytes));
    m_ibuf->create();
    batch->uploadStaticBuffer(m_ibuf.get(), m_indices.data());
    m_index_count = static_cast<quint32>(m_indices.size());
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
