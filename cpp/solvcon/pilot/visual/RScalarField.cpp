/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/pilot/visual/RScalarField.hpp> // Must be the first include.

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace solvcon
{

RScalarField::RScalarField(
    SimpleArray<float> const & vertices,
    SimpleArray<float> const & scalars,
    SimpleArray<uint32_t> const & indices,
    RColormap colormap)
    : m_colormap(std::move(colormap))
{
    if (vertices.ndim() != 2 || vertices.shape(1) != 3)
    {
        throw std::invalid_argument("RScalarField: vertices must have shape (nvert, 3)");
    }
    if (scalars.ndim() != 1 || scalars.shape(0) != vertices.shape(0))
    {
        throw std::invalid_argument("RScalarField: scalars must have shape (nvert,) matching vertices");
    }
    if (indices.ndim() != 2 || (indices.shape(1) != 3 && indices.shape(1) != 4))
    {
        throw std::invalid_argument("RScalarField: indices must have three or four columns");
    }

    size_t const nvert = vertices.shape(0);
    size_t const nface = indices.shape(0);
    size_t const corners = indices.shape(1);
    m_has_quad_edges = corners == 4;
    if (0 == nvert || 0 == nface)
    {
        return;
    }

    float lo[3] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()};
    float hi[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()};
    float smin = std::numeric_limits<float>::max();
    float smax = std::numeric_limits<float>::lowest();

    m_interleaved.reserve(nvert * 4);
    for (size_t i = 0; i < nvert; ++i)
    {
        for (size_t d = 0; d < 3; ++d)
        {
            float const v = vertices(i, d);
            m_interleaved.push_back(v);
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
        float const s = scalars(i);
        m_interleaved.push_back(s);
        smin = std::min(smin, s);
        smax = std::max(smax, s);
    }
    m_lo = QVector3D(lo[0], lo[1], lo[2]);
    m_hi = QVector3D(hi[0], hi[1], hi[2]);

    m_indices.reserve(nface * (corners - 2) * 3);
    for (size_t ifc = 0; ifc < nface; ++ifc)
    {
        std::array<uint32_t, 4> nodes{};
        for (size_t corner = 0; corner < corners; ++corner)
        {
            nodes[corner] = indices(ifc, corner);
            if (nodes[corner] >= nvert)
            {
                throw std::invalid_argument("RScalarField: face index out of range [0, nvert)");
            }
        }
        for (size_t corner = 1; corner + 1 < corners; ++corner)
        {
            m_indices.push_back(nodes[0]);
            m_indices.push_back(nodes[corner]);
            m_indices.push_back(nodes[corner + 1]);
        }
    }

    m_range_lo = smin;
    m_range_hi = smax;
    packRange();
}

void RScalarField::setColormap(RColormap colormap)
{
    m_colormap = std::move(colormap);
    m_lut_dirty = true;
}

void RScalarField::setScalarRange(float lo, float hi)
{
    if (hi < lo)
    {
        throw std::invalid_argument("RScalarField: scalar range must have hi >= lo");
    }
    m_range_lo = lo;
    m_range_hi = hi;
    packRange();
}

void RScalarField::packRange()
{
    float const span = m_range_hi - m_range_lo;
    m_color = QVector4D(m_range_lo, (span > 0.0f) ? 1.0f / span : 0.0f, 0.0f, 0.0f);
}

QRhiVertexInputLayout RScalarField::vertexInputLayout() const
{
    QRhiVertexInputLayout layout;
    layout.setBindings({{4 * sizeof(float)}});
    layout.setAttributes({
        {0, 0, QRhiVertexInputAttribute::Float3, 0},
        {0, 1, QRhiVertexInputAttribute::Float, 3 * sizeof(float)},
    });
    return layout;
}

void RScalarField::createGeometry(QRhi * rhi, QRhiResourceUpdateBatch * batch)
{
    if (0 == m_interleaved.size() || 0 == m_indices.size())
    {
        return;
    }

    quint32 const vbytes = static_cast<quint32>(m_interleaved.size() * sizeof(float));
    m_vbuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::VertexBuffer, vbytes));
    m_vbuf->create();
    batch->uploadStaticBuffer(m_vbuf.get(), m_interleaved.data());
    m_vertex_count = static_cast<quint32>(m_interleaved.size() / 4);

    quint32 const ibytes = static_cast<quint32>(m_indices.size() * sizeof(uint32_t));
    m_ibuf.reset(rhi->newBuffer(QRhiBuffer::Immutable, QRhiBuffer::IndexBuffer, ibytes));
    m_ibuf->create();
    batch->uploadStaticBuffer(m_ibuf.get(), m_indices.data());
    m_index_count = static_cast<quint32>(m_indices.size());
}

void RScalarField::extendBindings(
    QRhi * rhi, QRhiResourceUpdateBatch * batch, std::vector<QRhiShaderResourceBinding> & bindings)
{
    m_sampler.reset(rhi->newSampler(
        QRhiSampler::Linear,
        QRhiSampler::Linear,
        QRhiSampler::None,
        QRhiSampler::ClampToEdge,
        QRhiSampler::ClampToEdge));
    m_sampler->create();

    m_lut.reset(rhi->newTexture(QRhiTexture::RGBA8, QSize(LUT_WIDTH, 1)));
    m_lut->create();
    batch->uploadTexture(m_lut.get(), m_colormap.image(LUT_WIDTH));
    m_lut_dirty = false;

    bindings.push_back(QRhiShaderResourceBinding::sampledTexture(
        1, QRhiShaderResourceBinding::FragmentStage, m_lut.get(), m_sampler.get()));
}

void RScalarField::updateUniform(QRhiResourceUpdateBatch * batch, QMatrix4x4 const & view_proj)
{
    RDrawable::updateUniform(batch, view_proj);
    if (m_lut_dirty && m_lut)
    {
        batch->uploadTexture(m_lut.get(), m_colormap.image(LUT_WIDTH));
        m_lut_dirty = false;
    }
}

void RScalarField::release()
{
    m_lut.reset();
    m_sampler.reset();
    RDrawable::release();
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
