# Copyright (c) 2021, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import gc
import unittest
import weakref

import numpy as np

import solvcon


class StaticMeshTC(unittest.TestCase):

    def _check_shape(self, mh, ndim, nnode, nface, ncell,
                     nbound, ngstnode, ngstface, ngstcell, nedge):
        self.assertEqual(ndim, mh.ndim)
        self.assertEqual(nnode, mh.nnode)
        self.assertEqual(nface, mh.nface)
        self.assertEqual(ncell, mh.ncell)
        self.assertEqual(nbound, mh.nbound)
        self.assertEqual(ngstnode, mh.ngstnode)
        self.assertEqual(ngstface, mh.ngstface)
        self.assertEqual(ngstcell, mh.ngstcell)

        self.assertEqual(nedge, mh.nedge)

        self.assertEqual((mh.ngstnode + mh.nnode, ndim), mh.ndcrd.shape)
        self.assertEqual((mh.ngstface + mh.nface, ndim), mh.fccnd.shape)
        self.assertEqual((mh.ngstface + mh.nface, ndim), mh.fcnml.shape)
        self.assertEqual((mh.ngstface + mh.nface,), mh.fcara.shape)
        self.assertEqual((mh.ngstcell + mh.ncell, ndim), mh.clcnd.shape)
        self.assertEqual((mh.ngstcell + mh.ncell,), mh.clvol.shape)

        self.assertEqual((mh.ngstface + mh.nface,), mh.fctpn.shape)
        self.assertEqual((mh.ngstface + mh.nface,), mh.fcgrp.shape)
        self.assertEqual((mh.ngstcell + mh.ncell,), mh.cltpn.shape)
        self.assertEqual((mh.ngstcell + mh.ncell,), mh.clgrp.shape)

        self.assertEqual(
            (mh.ngstface + mh.nface, mh.FCMND + 1), mh.fcnds.shape)
        self.assertEqual((mh.ngstface + mh.nface, mh.FCREL), mh.fccls.shape)
        self.assertEqual(
            (mh.ngstcell + mh.ncell, mh.CLMND + 1), mh.clnds.shape)
        self.assertEqual(
            (mh.ngstcell + mh.ncell, mh.CLMFC + 1), mh.clfcs.shape)

    def _check_metric_trivial(self, mh):
        self.assertTrue((mh.fccnd.ndarray[:, :] == 0).all())
        self.assertTrue((mh.fcnml.ndarray[:, :] == 0).all())
        self.assertTrue((mh.fcara.ndarray[:] == 0).all())
        self.assertTrue((mh.clcnd.ndarray[:, :] == 0).all())
        self.assertTrue((mh.clvol.ndarray[:] == 0).all())

    def test_construct(self):
        def _test(cls, ndim):
            mh = cls(ndim=ndim, nnode=0)
            self._check_shape(mh, ndim=ndim, nnode=0, nface=0, ncell=0,
                              nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                              nedge=0)

        _test(solvcon.StaticMesh, ndim=2)
        _test(solvcon.StaticMesh, ndim=3)

    def test_ndcrd_invalid(self):
        readonly = np.zeros((4, 2), dtype='float64')
        readonly.flags.writeable = False
        shape_error = 'input array shape differs from internal array shape'
        cases = ((4, np.zeros(8, dtype='float64'), shape_error),
                 (4, np.zeros((2, 4), dtype='float64'), shape_error),
                 (0, np.zeros((0, 3), dtype='float64'), shape_error),
                 (4, readonly, 'array is not writeable'))
        for nnode, src, error in cases:
            with self.subTest(nnode=nnode, shape=src.shape, error=error):
                mesh = solvcon.StaticMesh(ndim=2, nnode=nnode)
                expected = np.arange(nnode * 2, dtype='float64').reshape(-1, 2)
                dst = expected.copy()
                mesh.ndcrd = dst

                with self.assertRaises(ValueError) as caught:
                    mesh.ndcrd = src
                self.assertEqual(error, str(caught.exception))

                np.testing.assert_array_equal(expected, mesh.ndcrd.ndarray)
                self.assertEqual(dst.ctypes.data,
                                 mesh.ndcrd.ndarray.ctypes.data)

    def test_ndcrd_empty(self):
        mesh = solvcon.StaticMesh(ndim=2, nnode=0)
        src = np.empty((0, 2), dtype='float64')
        mesh.ndcrd = src
        self.assertEqual((0, 2), mesh.ndcrd.shape)
        self.assertEqual(src.ctypes.data, mesh.ndcrd.ndarray.ctypes.data)

    def test_ndcrd_layout(self):
        data = np.arange(8, dtype='float64').reshape(4, 2)
        storage = np.arange(32, dtype='float64').reshape(8, 4)
        views = {'C': data.copy(),
                 'F': np.asfortranarray(data, dtype='float64'),
                 'step': storage[::2, ::2], 'reverse': data[::-1, ::-1]}
        for layout, src in views.items():
            with self.subTest(layout=layout):
                mesh = solvcon.StaticMesh(ndim=2, nnode=4)
                mesh.ndcrd = src
                np.testing.assert_array_equal(src, mesh.ndcrd.ndarray)
                self.assertEqual(src.strides, mesh.ndcrd.ndarray.strides)
                mesh.ndcrd[0, 0] = -1
                self.assertEqual(-1, src[0, 0])

    def test_ndcrd_owner(self):
        src = np.arange(8, dtype='float64').reshape(4, 2)[::-1, ::-1]
        expected = src.copy()
        owner = weakref.ref(src.base)
        mesh = solvcon.StaticMesh(ndim=2, nnode=4)
        mesh.ndcrd = src
        del src
        gc.collect()
        self.assertIsNotNone(owner())
        np.testing.assert_array_equal(expected, mesh.ndcrd.ndarray)
        del mesh
        gc.collect()
        self.assertIsNone(owner())

    def test_ndcrd_build(self):
        coords = np.array(((0, 0), (1, 0), (0, 1)), dtype='float64')
        view = np.empty_like(coords, dtype='float64')[::-1, ::-1]
        view[:] = coords
        meshes = []
        for src in (coords, view):
            mesh = solvcon.StaticMesh(ndim=2, nnode=3, ncell=1)
            mesh.ndcrd = src
            mesh.cltpn.ndarray[:] = solvcon.StaticMesh.TRIANGLE
            mesh.clnds.ndarray[0, :4] = (3, 0, 1, 2)
            mesh.build_interior()
            mesh.build_boundary()
            mesh.build_ghost()
            meshes.append(mesh)
        for name in ('ndcrd', 'fccnd', 'fcnml', 'clcnd', 'clvol'):
            np.testing.assert_allclose(getattr(meshes[0], name).ndarray,
                                       getattr(meshes[1], name).ndarray)

    def test_face_group_of_generated_faces(self):
        mh = solvcon.StaticMesh(ndim=2, nnode=4, nface=0, ncell=3)
        mh.ndcrd.ndarray[:, :] = (0, 0), (-1, -1), (1, -1), (0, 1)
        mh.cltpn.ndarray[:] = solvcon.StaticMesh.TRIANGLE
        mh.clnds.ndarray[:, :4] = (3, 0, 1, 2), (3, 0, 2, 3), (3, 0, 3, 1)
        mh.build_interior()
        self.assertEqual(mh.fcgrp.tolist(), [-1] * 6)

        # Rebuilding makes new faces, which carry no group.
        mh.fcgrp.ndarray[:] = 7
        mh.build_interior()
        self.assertEqual(mh.fcgrp.tolist(), [-1] * 6)

        # Ghost faces carry no group and the interior faces keep theirs.
        groups = [3, 1, 4, 1, 5, 9]
        mh.fcgrp.ndarray[:] = groups
        mh.build_boundary()
        mh.build_ghost()
        self.assertEqual(mh.ngstface, 6)
        self.assertEqual(mh.fcgrp.ndarray[:6].tolist(), [-1] * 6)
        self.assertEqual(mh.fcgrp.ndarray[6:].tolist(), groups)

    def test_2d_trivial_triangles(self):
        mh = solvcon.StaticMesh(ndim=2, nnode=4, nface=0, ncell=3)
        mh.ndcrd.ndarray[:, :] = (0, 0), (-1, -1), (1, -1), (0, 1)
        mh.cltpn.ndarray[:] = solvcon.StaticMesh.TRIANGLE
        mh.clnds.ndarray[:, :4] = (3, 0, 1, 2), (3, 0, 2, 3), (3, 0, 3, 1)

        self._check_shape(mh, ndim=2, nnode=4, nface=0, ncell=3,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)

        # Test build interior data.
        mh.build_interior(do_metric=False, build_edge=False)
        self._check_shape(mh, ndim=2, nnode=4, nface=6, ncell=3,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)
        mh.build_interior()  # do_metric=True, build_edge=True
        self._check_shape(mh, ndim=2, nnode=4, nface=6, ncell=3,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=6)
        np.testing.assert_almost_equal(
            mh.fccnd,
            [[-0.5, -0.5], [0.0, -1.0], [0.5, -0.5],
             [0.5, 0.0], [0.0, 0.5], [-0.5, 0.0]])
        np.testing.assert_almost_equal(
            mh.fcnml,
            [[-0.7071068, 0.7071068], [0.0, -1.0], [0.7071068, 0.7071068],
             [0.8944272, 0.4472136], [-1.0, -0.0], [-0.8944272, 0.4472136]])
        np.testing.assert_almost_equal(
            mh.fcara, [1.4142136, 2.0, 1.4142136, 2.236068, 1.0, 2.236068])
        np.testing.assert_almost_equal(
            mh.clcnd, [[0.0, -0.6666667], [0.3333333, 0.0], [-0.3333333, 0.0]])
        np.testing.assert_almost_equal(
            mh.clvol, [1.0, 0.5, 0.5])

        # Build boundary data.
        self.assertEqual(0, mh.nbcs)
        self.assertEqual(0, mh.nbound)
        self.assertEqual((mh.nbound, 3), mh.bndfcs.shape)
        mh.build_boundary()
        self.assertEqual(1, mh.nbcs)
        self.assertEqual(3, mh.nbound)
        self.assertEqual((mh.nbound, 3), mh.bndfcs.shape)
        self.assertEqual(
            [[1, 0, -1], [3, 0, -1], [5, 0, -1]],
            mh.bndfcs.tolist()
        )

        # Build ghost data.
        self._check_shape(mh, ndim=2, nnode=4, nface=6, ncell=3,
                          nbound=3, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=6)
        mh.build_ghost()
        self._check_shape(mh, ndim=2, nnode=4, nface=6, ncell=3,
                          nbound=3, ngstnode=3, ngstface=6, ngstcell=3,
                          nedge=6)

    def test_3d_single_tetrahedron(self):
        mh = solvcon.StaticMesh(ndim=3, nnode=4, nface=4, ncell=1)
        mh.ndcrd.ndarray[:, :] = (0, 0, 0), (0, 1, 0), (-1, 1, 0), (0, 1, 1)
        mh.cltpn.ndarray[:] = solvcon.StaticMesh.TETRAHEDRON
        mh.clnds.ndarray[:, :5] = [(4, 0, 1, 2, 3)]

        self._check_shape(mh, ndim=3, nnode=4, nface=4, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)

        mh.build_interior(do_metric=False, build_edge=False)
        self._check_shape(mh, ndim=3, nnode=4, nface=4, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)
        mh.build_interior()  # do_metric=True, build_edge=True
        self._check_shape(mh, ndim=3, nnode=4, nface=4, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=6)
        # TODO: I have not verified the numbers.  But the mesh looks OK in
        # pilot.
        np.testing.assert_almost_equal(
            mh.fccnd,
            [[-0.3333333,  0.6666667,  0.       ],  # noqa
             [ 0.       ,  0.6666667,  0.3333333],  # noqa
             [-0.3333333,  0.6666667,  0.3333333],  # noqa
             [-0.3333333,  1.       ,  0.3333333]])  # noqa
        np.testing.assert_almost_equal(
            mh.fcnml,
            [[ 0.       ,  0.       , -1.       ],  # noqa
             [ 1.       ,  0.       ,  0.       ],  # noqa
             [-0.5773503, -0.5773503,  0.5773503],  # noqa
             [ 0.       ,  1.       ,  0.       ]])  # noqa
        np.testing.assert_almost_equal(
            mh.fcara, [0.5      , 0.5      , 0.8660254, 0.5      ])  # noqa
        np.testing.assert_almost_equal(
            mh.clcnd, [[-0.25,  0.75,  0.25]])
        np.testing.assert_almost_equal(
            mh.clvol, [0.1666667])

        # Build boundary data.
        self.assertEqual(0, mh.nbcs)
        self.assertEqual(0, mh.nbound)
        self.assertEqual((mh.nbound, 3), mh.bndfcs.shape)
        mh.build_boundary()
        self.assertEqual(1, mh.nbcs)
        self.assertEqual(4, mh.nbound)
        self.assertEqual((mh.nbound, 3), mh.bndfcs.shape)
        self.assertEqual(
            [[0, 0, -1], [1, 0, -1], [2, 0, -1], [3, 0, -1]],
            mh.bndfcs.tolist()
        )

        # Build ghost data.
        self._check_shape(mh, ndim=3, nnode=4, nface=4, ncell=1,
                          nbound=4, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=6)
        mh.build_ghost()
        self._check_shape(mh, ndim=3, nnode=4, nface=4, ncell=1,
                          nbound=4, ngstnode=4, ngstface=12, ngstcell=4,
                          nedge=6)

    def test_1d_single_line(self):
        mh = solvcon.StaticMesh(ndim=1, nnode=2, nface=0, ncell=1)
        mh.ndcrd.ndarray[:] = [[0], [1]]
        mh.cltpn.ndarray[:] = solvcon.StaticMesh.LINE
        mh.clnds.ndarray[:, :3] = [(2, 0, 1)]

        self._check_shape(mh, ndim=1, nnode=2, nface=0, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)

        mh.build_interior(do_metric=False, build_edge=False)
        self._check_shape(mh, ndim=1, nnode=2, nface=2, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=0)
        self._check_metric_trivial(mh)

        mh.build_interior()  # do_metric=True, build_edge=True
        self._check_shape(mh, ndim=1, nnode=2, nface=2, ncell=1,
                          nbound=0, ngstnode=0, ngstface=0, ngstcell=0,
                          nedge=2)

        # do_metric do nothing due to dim == 1
        self._check_metric_trivial(mh)
        # TODO: Need to add build_boundary and build_ghost to make sure
        #       Line type behavior.


class FaceAdjacencyTC(unittest.TestCase):

    @staticmethod
    def _surface(nnode, faces):
        mh = solvcon.StaticMesh(ndim=3, nnode=nnode, nface=len(faces))
        for i, nodes in enumerate(faces):
            n = len(nodes)
            mh.fctpn[i] = mh.TRIANGLE if n == 3 else mh.QUADRILATERAL
            mh.fcnds[i, :n + 1] = (n, *nodes)
        return mh

    def test_quad_and_triangle_share_reversed_edge(self):
        mh = self._surface(5, [(0, 1, 2, 3), (2, 1, 4)])
        mh.ndcrd[:] = [(0, 0, 0), (1, 0, 0), (1, 1, 1),
                       (0, 1, 1), (1, 0, 2)]
        mh.build_surface()

        self.assertEqual((mh.nface, mh.nedge, mh.ncell), (2, 6, 0))
        self.assertEqual(mh.ednds.tolist(), [
            [0, 1], [1, 2], [2, 3], [0, 3], [1, 4], [2, 4]])
        self.assertEqual(mh.fceds.tolist(),
                         [[4, 0, 1, 2, 3], [3, 1, 4, 5, -1]])
        self.assertEqual(mh.edfcs.tolist(), [
            [0, -1], [0, 1], [0, -1], [0, -1], [1, -1], [1, -1]])
        self.assertTrue((mh.fccls.ndarray == -1).all())
        self.assertEqual(mh.nbound, 0)
        np.testing.assert_array_equal(mh.ndcrd.ndarray[:, 2], [0, 0, 1, 1, 2])

    def test_face_group_of_supplied_faces(self):
        mh = self._surface(5, [(0, 1, 2, 3), (2, 1, 4)])
        self.assertEqual(mh.fcgrp.tolist(), [-1, -1])
        mh.fcgrp.ndarray[:] = [5, 8]
        mh.build_surface()
        self.assertEqual(mh.fcgrp.tolist(), [5, 8])

    def test_partial_edge_at_t_junction(self):
        mh = self._surface(7, [(0, 1, 2, 3), (3, 4, 5, 6)])
        mh.ndcrd[:] = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0),
                       (1, 1, 0), (1, 2, 0), (0, 2, 0)]
        mh.build_surface()
        self.assertEqual(mh.nedge, 8)
        self.assertTrue((mh.edfcs.ndarray[:, 1] == -1).all())

    def test_third_face_rejected_without_partial_adjacency(self):
        mh = self._surface(5, [(0, 1, 2), (1, 0, 3), (0, 2, 4)])
        mh.build_surface()
        self.assertEqual(mh.edfcs.ndarray[0].tolist(), [0, 1])

        mh.fcnds[2, 2] = 1
        with self.assertRaisesRegex(ValueError, 'Edge 0 .*more than two'):
            mh.build_surface()
        self.assertEqual(mh.fceds.shape, (0, 5))
        self.assertEqual(mh.edfcs.shape, (0, 2))

        mh.fcnds[2, 2] = 2
        mh.build_surface()
        self.assertEqual(mh.edfcs.ndarray[2].tolist(), [0, 2])

    def test_rebuild_after_joining_coincident_edges(self):
        mh = self._surface(6, [(0, 1, 2), (3, 4, 5)])
        mh.ndcrd[:] = [(0, 0, 0), (1, 0, 0), (0, 1, 0),
                       (0, 1, 0), (1, 0, 0), (1, 1, 1)]
        mh.build_surface()
        self.assertEqual(mh.nedge, 6)
        self.assertTrue((mh.edfcs.ndarray[:, 1] == -1).all())
        mh.fcnds[1, 1:3] = 2, 1
        mh.build_surface()
        self.assertEqual(mh.nedge, 5)
        self.assertEqual(mh.fceds[0, 2], mh.fceds[1, 1])
        self.assertEqual(mh.edfcs.ndarray[1].tolist(), [0, 1])
        edges = mh.ednds.ndarray.copy()
        mh.build_edge()
        np.testing.assert_array_equal(edges, mh.ednds.ndarray)
        self.assertEqual(mh.fceds.shape[0], 0)
        self.assertEqual(mh.edfcs.shape, (0, 2))

    def test_volume_build_still_accepts_edges_with_many_faces(self):
        mh = solvcon.StaticMesh(ndim=3, nnode=5, ncell=2)
        mh.cltpn.fill(mh.TETRAHEDRON)
        mh.clnds[:, :5] = [(4, 0, 1, 2, 3), (4, 0, 2, 1, 4)]
        mh.build_interior(do_metric=False)
        self.assertEqual(mh.fceds.shape[0], 0)
        edges = mh.ednds.ndarray.copy()
        cells = mh.fccls.ndarray.copy()
        with self.assertRaisesRegex(ValueError, 'more than two faces'):
            mh.build_surface()
        np.testing.assert_array_equal(mh.ednds.ndarray, edges)
        np.testing.assert_array_equal(mh.fccls.ndarray, cells)
        self.assertEqual((mh.nface, mh.nedge), (7, 9))
        self.assertEqual(mh.edfcs.shape, (0, 2))
        mh.build_interior(do_metric=False, build_edge=False)
        self.assertEqual((mh.nedge, mh.edfcs.shape[0]), (0, 0))

    def test_ghost_faces_do_not_enter_body_adjacency(self):
        mh = solvcon.StaticMesh(3, 4, ncell=1)
        mh.ndcrd[:] = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        mh.cltpn.fill(mh.TETRAHEDRON)
        mh.clnds[0, :5] = 4, 0, 1, 2, 3
        mh.build_interior()
        mh.build_surface()
        before = mh.edfcs.ndarray.copy()
        mh.build_boundary()
        mh.build_ghost()
        mh.build_surface()
        self.assertGreater(mh.ngstface, 0)
        self.assertEqual(mh.fceds.shape[0], 4)
        np.testing.assert_array_equal(mh.edfcs.ndarray, before)
        self.assertTrue((mh.edfcs.ndarray[:, 1] >= 0).all())

    def test_cell_builders_preserve_standalone_faces(self):
        mh = self._surface(3, [(0, 1, 2)])
        mh.build_surface()
        with self.assertRaisesRegex(ValueError, 'not a boundary face'):
            mh.add_bc('surface', [0])
        for build in (mh.build_interior, mh.build_boundary, mh.build_ghost):
            with self.assertRaisesRegex(ValueError, 'requires cells'):
                build()
        self.assertEqual((mh.nface, mh.nedge, mh.nbound), (1, 3, 0))
        self.assertEqual(mh.edfcs.tolist(), [[0, -1]] * 3)

    def test_empty_and_invalid_input(self):
        mh = self._surface(0, [])
        mh.build_surface()
        self.assertEqual(mh.edfcs.shape, (0, 2))
        with self.assertRaisesRegex(ValueError, '3D'):
            solvcon.StaticMesh(2, 0).build_surface()
        for nodes in [(0, 1, 0), (0, 1, -1), (0, 1, 3), (0, 1)]:
            with self.subTest(nodes=nodes):
                mh = self._surface(3, [nodes])
                with self.assertRaises(ValueError):
                    mh.build_surface()
        mh = self._surface(3, [(0, 1, 2)])
        mh.fctpn[0] = mh.LINE
        with self.assertRaises(ValueError):
            mh.build_surface()


class StaticMeshBcTC(unittest.TestCase):
    """Populate boundary-condition groups from Python.

    The three-triangle fan of StaticMeshTC has the boundary faces 1, 3,
    and 5; the other faces are interior.
    """

    def _make_mesh(self):
        mh = solvcon.StaticMesh(ndim=2, nnode=4, nface=0, ncell=3)
        mh.ndcrd.ndarray[:, :] = (0, 0), (-1, -1), (1, -1), (0, 1)
        mh.cltpn.ndarray[:] = solvcon.StaticMesh.TRIANGLE
        mh.clnds.ndarray[:, :4] = (3, 0, 1, 2), (3, 0, 2, 3), (3, 0, 3, 1)
        mh.build_interior()
        return mh

    def test_populate_and_build(self):
        mh = self._make_mesh()
        bottom = mh.add_bc('bottom', [1])
        flank = mh.add_bc('flank', [3, 5])
        self.assertEqual(2, mh.nbcs)
        self.assertEqual('bottom', bottom.name)
        self.assertEqual(1, bottom.nbound)
        self.assertEqual(2, flank.nbound)

        mh.build_boundary()
        # No leftover face: no catch-all group is appended.
        self.assertEqual(2, mh.nbcs)
        # Column 1 carries the group index in attach order.
        self.assertEqual(
            [[1, 0, -1], [3, 1, -1], [5, 1, -1]],
            mh.bndfcs.tolist())
        # Column 1 of facn is back-filled with the bndfcs row; column 2
        # stays at its -1 idle value.
        self.assertEqual([[1, 0, -1]], bottom.facn.tolist())
        self.assertEqual([[3, 1, -1], [5, 2, -1]], flank.facn.tolist())

    def test_catch_all_collects_leftover(self):
        mh = self._make_mesh()
        mh.add_bc('bottom', [1])
        mh.build_boundary()
        self.assertEqual(2, mh.nbcs)
        leftover = mh.bc(1)
        self.assertEqual(solvcon.StaticMeshBc.NONAME, leftover.name)
        self.assertEqual([[3, 1, -1], [5, 2, -1]], leftover.facn.tolist())
        self.assertEqual(
            [[1, 0, -1], [3, 1, -1], [5, 1, -1]],
            mh.bndfcs.tolist())

    def test_read_back(self):
        mh = self._make_mesh()
        bottom = mh.add_bc('bottom', [1])
        self.assertIs(bottom, mh.bc(0))
        self.assertIs(bottom, mh.bc('bottom'))
        self.assertEqual(1, len(mh.bcs))
        self.assertIs(bottom, mh.bcs[0])

    def test_rename(self):
        mh = self._make_mesh()
        mh.add_bc('bottom', [1])
        mh.bc(0).name = 'floor'
        self.assertEqual('floor', mh.bc('floor').name)
        with self.assertRaises(KeyError):
            mh.bc('bottom')

    def test_add_bc_rejects_bad_faces(self):
        mh = self._make_mesh()
        with self.assertRaisesRegex(ValueError, 'not a boundary face'):
            mh.add_bc('interior', [0])
        with self.assertRaisesRegex(ValueError, 'out of range'):
            mh.add_bc('outside', [99])
        with self.assertRaisesRegex(ValueError, 'out of range'):
            mh.add_bc('negative', [-1])
        with self.assertRaisesRegex(ValueError, 'already claimed'):
            mh.add_bc('doubled', [3, 3])
        mh.add_bc('bottom', [1])
        with self.assertRaisesRegex(ValueError, 'already claimed'):
            mh.add_bc('again', [1])

    def test_add_bc_rejects_bad_names(self):
        mh = self._make_mesh()
        mh.add_bc('bottom', [1])
        with self.assertRaisesRegex(ValueError, 'duplicated name'):
            mh.add_bc('bottom', [3])
        with self.assertRaisesRegex(ValueError, 'empty name'):
            mh.add_bc('', [3])

    def test_add_bc_after_build_raises(self):
        mh = self._make_mesh()
        mh.build_boundary()
        with self.assertRaisesRegex(RuntimeError, 'already built'):
            mh.add_bc('late', [1])

    def test_double_build_boundary_raises(self):
        mh = self._make_mesh()
        mh.build_boundary()
        with self.assertRaisesRegex(RuntimeError, 'already built'):
            mh.build_boundary()

    def test_lookup_errors(self):
        mh = self._make_mesh()
        with self.assertRaises(IndexError):
            mh.bc(0)
        with self.assertRaises(KeyError):
            mh.bc('absent')
# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
