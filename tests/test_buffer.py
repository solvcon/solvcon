# Copyright (c) 2020, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import gc
import itertools
import operator
import unittest
import weakref

import numpy as np
from numpy.testing import assert_array_equal

import solvcon


def dtype_sample(rng, dtype, size):
    """Draw values small enough to be exact in every dtype, with ties."""
    if dtype == 'bool':
        return rng.integers(0, 2, size).astype(dtype)
    elif dtype.startswith('uint'):
        return rng.integers(0, 30, size).astype(dtype)
    elif dtype.startswith('int'):
        return rng.integers(-15, 15, size).astype(dtype)
    elif dtype.startswith('float'):
        return (rng.integers(-15, 15, size) / 2).astype(dtype)
    else:
        return (rng.integers(-4, 4, size)
                + 1j * rng.integers(-4, 4, size)).astype(dtype)


class ConcreteBufferBasicTC(unittest.TestCase):

    def test_ConcreteBuffer(self):

        buf = solvcon.ConcreteBuffer(10)
        ndarr = np.array(buf, copy=False)

        # initialization
        for it in range(len(buf)):
            buf[it] = it

        self.assertEqual(10, buf.nbytes)
        self.assertEqual(10, len(buf))

        self.assertEqual(np.int8, ndarr.dtype)

        with self.assertRaisesRegex(
                IndexError,
                "ConcreteBuffer: index 10 is out of bounds with size 10"
        ):
            buf[10]
        with self.assertRaisesRegex(
                IndexError, "index 10 is out of bounds for axis 0 with size 10"
        ):
            ndarr[10]

        buf2 = buf.clone()
        for it in range(len(buf)):
            buf[it] = 100 + it
        self.assertEqual(list(buf), ndarr.tolist())
        self.assertEqual(list(range(100, 110)), ndarr.tolist())
        self.assertEqual(list(range(10)), list(buf2))

        ndarr2 = buf2.ndarray
        buf2[5] = 19
        self.assertEqual(19, ndarr2[5])

    def test_ConcreteBuffer_from_ndarray(self):

        buf = solvcon.ConcreteBuffer(24)
        self.assertFalse(buf.is_from_python)

        ndarr = np.arange(24, dtype='float64').reshape((2, 3, 4))

        buf = solvcon.ConcreteBuffer(array=ndarr)
        self.assertEqual(ndarr.nbytes, buf.nbytes)
        self.assertTrue(buf.is_from_python)

        # The data buffer is shared.
        self.assertFalse((ndarr == 0).all())
        buf.ndarray.fill(0)
        self.assertTrue((ndarr == 0).all())

    def test_from_ndarray_rejects_noncontiguous(self):
        storage = np.arange(64, dtype='int8')
        cases = (
            ('step', storage[:8:2]),
            ('reverse', storage[:8][::-1]),
            ('columns', storage.reshape(8, 8)[:, ::2]),
            ('zero', np.ndarray((4,), dtype='int8', buffer=storage,
                                strides=(0,))),
        )
        for layout, source in cases:
            with self.subTest(layout=layout):
                with self.assertRaisesRegex(
                        ValueError,
                        'input array must be C- or F-contiguous'):
                    solvcon.ConcreteBuffer(array=source)

    def test_from_ndarray_contiguous_layouts(self):
        shapes = ((2, 3), (1, 3), (0, 3), ())
        for shape, order, dtype in itertools.product(
                shapes, ('C', 'F'), ('int8', 'float64')):
            with self.subTest(shape=shape, order=order, dtype=dtype):
                source = np.empty(shape, dtype=dtype, order=order)
                source.flat = np.arange(source.size, dtype=dtype)
                expected = np.frombuffer(source.tobytes(order='A'),
                                         dtype='int8')

                buffer = solvcon.ConcreteBuffer(array=source)

                self.assertEqual(source.nbytes, buffer.nbytes)
                self.assertTrue(buffer.is_from_python)
                np.testing.assert_array_equal(expected, buffer.ndarray)
                self.assertEqual(source.ctypes.data,
                                 buffer.ndarray.ctypes.data)
                if source.size:
                    self.assertTrue(np.shares_memory(source, buffer.ndarray))
                    buffer.ndarray.fill(0)
                    self.assertFalse(np.any(source))


class ConcreteBufferAlignmentTC(unittest.TestCase):
    """
    Test memory alignment support for ConcreteBuffer.
    Valid alignment values are: 0 (default, no alignment), 16, 32, or 64 bytes.
    """

    def test_default_alignment(self):
        buffer = solvcon.ConcreteBuffer(256)  # default alignment 0
        self.assertEqual(0, buffer.alignment)
        self.assertEqual(256, buffer.nbytes)

    def test_alignment_creation(self):
        buffer = solvcon.ConcreteBuffer(256, 16)
        self.assertEqual(16, buffer.alignment)
        self.assertEqual(256, buffer.nbytes)

        buffer = solvcon.ConcreteBuffer(512, 32)
        self.assertEqual(32, buffer.alignment)
        self.assertEqual(512, buffer.nbytes)

        buffer = solvcon.ConcreteBuffer(1024, 64)
        self.assertEqual(64, buffer.alignment)
        self.assertEqual(1024, buffer.nbytes)

    def test_alignment_validation_valid_values(self):
        solvcon.ConcreteBuffer(256, 16)
        solvcon.ConcreteBuffer(512, 32)
        solvcon.ConcreteBuffer(1024, 64)

    def test_alignment_validation_invalid_values(self):
        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 17"  # noqa E501
        ):
            solvcon.ConcreteBuffer(256, 17)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 100"  # noqa E501
        ):
            solvcon.ConcreteBuffer(256, 100)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 128"  # noqa E501
        ):
            solvcon.ConcreteBuffer(1024, 128)

    def test_alignment_size_validation(self):
        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 64"  # noqa E501
        ):
            solvcon.ConcreteBuffer(5, 64)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            solvcon.ConcreteBuffer(100, 16)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            solvcon.ConcreteBuffer(200, 32)

    def test_alignment_with_zero_size(self):
        buffer = solvcon.ConcreteBuffer(0, 0)
        self.assertEqual(0, buffer.alignment)
        self.assertEqual(0, buffer.nbytes)

        buffer = solvcon.ConcreteBuffer(0, 16)
        self.assertEqual(16, buffer.alignment)
        self.assertEqual(0, buffer.nbytes)

    def test_alignment_with_ndarray(self):
        buffer = solvcon.ConcreteBuffer(256, 16)
        self.assertEqual(16, buffer.alignment)

        ndarr = buffer.ndarray
        self.assertEqual(256, ndarr.nbytes)

        buffer[0] = 42
        self.assertEqual(42, ndarr[0])

    def test_alignment_with_clone(self):
        buffer = solvcon.ConcreteBuffer(256, 32)
        for it in range(len(buffer)):
            buffer[it] = it % 128

        cloned = buffer.clone()
        self.assertEqual(32, cloned.alignment)
        self.assertEqual(256, cloned.nbytes)
        self.assertEqual(list(buffer), list(cloned))

        buffer[0] = 99
        self.assertEqual(99, buffer[0])
        self.assertEqual(0, cloned[0])


class BufferExpanderBasicTC(unittest.TestCase):

    def test_BufferExpander(self):
        ep = solvcon.BufferExpander(10)
        self.assertEqual(10, ep.capacity)
        self.assertEqual(10, len(ep))

        ep = solvcon.BufferExpander()
        self.assertEqual(0, ep.capacity)
        self.assertEqual(0, len(ep))

        with self.assertRaisesRegex(
                IndexError,
                "BufferExpander: index 0 is out of bounds with size 0"
        ):
            ep[0]

        ep.reserve(10)
        self.assertEqual(10, ep.capacity)
        self.assertEqual(0, len(ep))  # size unchanged

        with self.assertRaisesRegex(
                IndexError,
                "BufferExpander: index 0 is out of bounds with size 0"
        ):
            ep[0]

        ep.expand(10)
        self.assertEqual(10, ep.capacity)
        self.assertEqual(10, len(ep))  # size changed

        ep[9]  # should not raise an exception
        with self.assertRaisesRegex(
                IndexError,
                "BufferExpander: index 10 is out of bounds with size 10"
        ):
            ep[10]

        # initialize
        for it in range(len(ep)):
            ep[it] = it

        self.assertFalse(ep.is_concrete)
        cbuf = ep.as_concrete()
        self.assertTrue(ep.is_concrete)
        self.assertEqual(10, len(cbuf))
        self.assertEqual(list(range(10)), list(cbuf))

        # prove cbuf and gbuf share memory
        for it in range(len(cbuf)):
            cbuf[it] = it + 10
        self.assertEqual(list(i + 10 for i in range(10)), list(ep))

    def test_BufferExpanderFromConcreteBuffer(self):
        buf = solvcon.ConcreteBuffer(10)
        for it in range(len(buf)):
            buf[it] = it

        ep = solvcon.BufferExpander(buf)
        self.assertEqual(10, ep.capacity)
        self.assertEqual(10, len(ep))
        for it in range(len(ep)):
            ep[it] = it + 100

        for it in range(len(buf)):
            self.assertEqual(buf[it] + 100, ep[it])


class SimpleArrayBasicTC(unittest.TestCase):

    @staticmethod
    def make_owned(cls, shape):
        if cls is solvcon.SimpleArray:
            return cls(shape=shape, dtype='float64')
        return cls(shape=shape)

    def test_SimpleArray(self):

        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.array(sarr, copy=False)

        self.assertEqual(2 * 3 * 4 * 8, sarr.nbytes)
        self.assertEqual((2, 3, 4), sarr.shape)
        self.assertEqual((12, 4, 1), sarr.stride)  # number of skip elements

        np.ravel(ndarr)[:] = np.arange(24)  # initialize contents

        self.assertEqual(24, len(sarr))  # number of elements
        # Multi-dimensional interface.
        v = 0
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1
        v = 100
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    sarr[i, j, k] = v
                    v += 1

        with self.assertRaisesRegex(
                RuntimeError,
                "SimpleArray: cannot reshape size 24 into size 23"
        ):
            sarr.reshape(23)

        sarr2 = sarr.reshape(24)
        self.assertEqual((24,), sarr2.shape)
        self.assertEqual(np.arange(100, 124).tolist(),
                         [sarr2[i] for i in range(24)])
        self.assertEqual(np.arange(100, 124).tolist(), list(sarr2))

        ndarr2 = sarr2.ndarray
        for i in range(24):
            sarr2[i] = 200 + i
        self.assertEqual(np.arange(200, 224).tolist(), ndarr2.tolist())

        self.assertEqual((1, 24), sarr.reshape((1, 24)).shape)
        self.assertEqual((12, 2), sarr.reshape((12, 2)).shape)
        self.assertEqual((2, 2, 2, 3), sarr.reshape((2, 2, 2, 3)).shape)

    def test_SimpleArray_reshape_transposed(self):
        ndarr = np.arange(6, dtype="float64").reshape((2, 3))
        view = ndarr.T
        sarr = solvcon.SimpleArrayFloat64(array=view)

        expected = view.reshape((6,))
        actual = sarr.reshape((6,)).ndarray
        np.testing.assert_array_equal(actual, expected)

    def test_SimpleArray_reshape_fortran(self):
        ndarr = np.asfortranarray(
            np.arange(6, dtype="float64").reshape((2, 3)))
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)

        np.testing.assert_array_equal(
            sarr.reshape((6,)).ndarray, ndarr.reshape((6,)))
        np.testing.assert_array_equal(
            sarr.reshape((3, 2)).ndarray, ndarr.reshape((3, 2)))

    def test_SimpleArray_reshape_strided(self):
        ndarr = np.arange(12, dtype="float64").reshape((3, 4))
        view = ndarr[:, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=view)

        np.testing.assert_array_equal(
            sarr.reshape((6,)).ndarray, view.reshape((6,)))

    def test_SimpleArray_reshape_contiguous_slice(self):
        ndarr = np.arange(12, dtype="float64").reshape((3, 4))
        view = ndarr[:2]
        sarr = solvcon.SimpleArrayFloat64(array=view)

        np.testing.assert_array_equal(
            sarr.reshape((8,)).ndarray, view.reshape((8,)))

    def test_SimpleArray_reshape_reversed_view(self):
        ndarr = np.arange(6, dtype="float64").reshape((2, 3))
        view = ndarr[::-1]
        sarr = solvcon.SimpleArrayFloat64(array=view)

        np.testing.assert_array_equal(
            sarr.reshape((6,)).ndarray, view.reshape((6,)))

    def test_SimpleArray_reshape_contiguous_is_view(self):
        ndarr = np.arange(6, dtype="float64").reshape((2, 3))
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)

        reshaped = sarr.reshape((6,))
        reshaped[0] = 100.0
        self.assertEqual(100.0, ndarr[0, 0])

    def test_SimpleArray_reshape_copy_is_independent(self):
        ndarr = np.arange(6, dtype="float64").reshape((2, 3))
        view = ndarr.T
        sarr = solvcon.SimpleArrayFloat64(array=view)

        reshaped = sarr.reshape((6,))
        reshaped[0] = 100.0
        self.assertEqual(0.0, ndarr[0, 0])

    def test_SimpleArray_reshape_ghost_raises(self):
        sarr = solvcon.SimpleArrayFloat64((6,))
        sarr.nghost = 2
        with self.assertRaisesRegex(
                RuntimeError,
                "SimpleArray: cannot reshape an array with 2 ghost cells"
        ):
            sarr.reshape((3, 2))

    def test_SimpleArray_reshape_zero_size(self):
        sarr = solvcon.SimpleArrayFloat64((0,))

        np.testing.assert_array_equal(
            sarr.reshape((0, 3)).ndarray, np.empty((0, 3), dtype="float64"))

        with self.assertRaisesRegex(
                RuntimeError,
                "SimpleArray: cannot reshape size 0 into size 1"
        ):
            sarr.reshape(())

    def test_SimpleArray_negative_shape_raises(self):
        with self.assertRaisesRegex(
                IndexError,
                "SimpleArray: shape dimension must be non-negative"
        ):
            solvcon.SimpleArrayFloat64((-1, 2))

    def test_SimpleArray_from_zero_sized_ndarray(self):
        for shape in ((0, 0), (3, 0), (0, 3), (2, 1, 0)):
            for order in ('C', 'F'):
                with self.subTest(shape=shape, order=order):
                    ndarr = np.empty(shape, dtype='float64', order=order)
                    sarr = solvcon.SimpleArrayFloat64(array=ndarr)

                    self.assertEqual(shape, sarr.shape)
                    self.assertEqual(tuple(0 for _ in shape), sarr.stride)
                    self.assertTrue(sarr.is_c_contiguous)
                    self.assertTrue(sarr.is_f_contiguous)
                    np.testing.assert_array_equal(ndarr, sarr.ndarray)

    def test_slice_empty_and_scalar(self):
        for cls, shape in itertools.product(
                (solvcon.SimpleArrayFloat64, solvcon.SimpleArray),
                ((0,), (0, 3), (3, 0), ())):
            with self.subTest(cls=cls, shape=shape):
                source = np.zeros(shape, dtype='float64')
                array = cls(array=source)
                result = array[...]
                self.assertEqual(result.shape, shape)
                assert_array_equal(result, source)
                if shape:
                    assert_array_equal(array[::-1], source[::-1])
                else:
                    with self.assertRaises(IndexError) as raised:
                        array[:]
                    self.assertEqual(str(raised.exception),
                                     'cannot slice a zero-dimensional array')
        for cls in (solvcon.SimpleArrayFloat64, solvcon.SimpleArray):
            with self.assertRaises(IndexError) as raised:
                self.make_owned(cls, ())[...]
            self.assertEqual(str(raised.exception),
                             'cannot slice an array without storage')

    def test_SimpleArray_fortran_1x2(self):
        ndarr = np.asfortranarray([[1.0, 0.1]])
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        self.assertTrue(sarr.is_c_contiguous)
        self.assertTrue(sarr.is_f_contiguous)
        np.testing.assert_array_equal(ndarr, sarr.ndarray)

    def test_SimpleArray_fortran_2x1(self):
        ndarr = np.asfortranarray([[1.0], [0.0]])
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        self.assertTrue(sarr.is_c_contiguous)
        self.assertTrue(sarr.is_f_contiguous)
        np.testing.assert_array_equal(ndarr, sarr.ndarray)

    def test_SimpleArray_fortran_2x2(self):
        ndarr = np.asfortranarray([[1.0, 0.1], [0.0, 1.0]])
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        self.assertFalse(sarr.is_c_contiguous)
        self.assertTrue(sarr.is_f_contiguous)
        np.testing.assert_array_equal(ndarr, sarr.ndarray)

    def test_SimpleArray_from_numpy_negative_stride(self):
        ndarr = np.arange(2 * 3, dtype='float64').reshape((2, 3))
        view = ndarr[::-1, ::-1]
        sarr = solvcon.SimpleArrayFloat64(array=view)

        self.assertEqual((2, 3), sarr.shape)
        self.assertEqual((-3, -1), sarr.stride)
        np.testing.assert_array_equal(view, sarr.ndarray)
        self.assertEqual(np.sum(view), sarr.sum())

        rhs = np.arange(2 * 3, dtype='float64').reshape((2, 3)) + 100
        sarr[:, :] = rhs
        np.testing.assert_array_equal(rhs, view)
        np.testing.assert_array_equal(rhs, sarr.ndarray)

        row_major = sarr.to_row_major()
        self.assertTrue(row_major.is_c_contiguous)
        np.testing.assert_array_equal(rhs, row_major.ndarray)

        transposed = sarr.transpose(inplace=False, copy=True)
        np.testing.assert_array_equal(rhs.T, transposed.ndarray)

        clone = sarr.clone()
        self.assertFalse(clone.is_from_python)
        np.testing.assert_array_equal(rhs, clone.ndarray)

        sarr.ndarray[0, 0] = 200
        self.assertEqual(200, ndarr[1, 2])
        self.assertEqual(100, clone.ndarray[0, 0])

    def test_SimpleArray_base_cycle(self):
        class CyclicArray(np.ndarray):
            @property
            def base(self):
                # Fail on a second visit instead of hanging on a regression.
                if self.visited:
                    raise RuntimeError('base traversal revisited an array')
                self.visited = True
                return self.parent

        for length in (1, 2, 3):
            with self.subTest(length=length):
                src = np.arange(8, dtype='float64').reshape(4, 2)
                expected = src.copy()
                views = [src.view(CyclicArray) for _ in range(length)]
                for index in range(length):
                    views[index].parent = views[(index + 1) % length]
                    views[index].visited = False
                owner = weakref.ref(src.base)
                array = solvcon.SimpleArrayFloat64(array=views[0])
                self.assertEqual(src.ctypes.data, array.ndarray.ctypes.data)
                del src, views
                gc.collect()
                self.assertIsNotNone(owner())
                np.testing.assert_array_equal(expected, array.ndarray)
                del array
                gc.collect()
                self.assertIsNone(owner())

    def test_slice_lifetime(self):
        for cls, numpy_owned in itertools.product(
                (solvcon.SimpleArrayFloat64, solvcon.SimpleArray),
                (False, True)):
            with self.subTest(cls=cls, numpy_owned=numpy_owned):
                source = np.arange(10, dtype='float64')
                source_ref = weakref.ref(source)
                array = (cls(array=source) if numpy_owned else
                         self.make_owned(cls, 10))
                array[...] = source
                view = array[8:1:-2]
                nested = view[1:]
                if cls is solvcon.SimpleArrayFloat64:
                    self.assertEqual(nested.is_from_python, numpy_owned)
                del array, source, view
                gc.collect()
                if numpy_owned:
                    self.assertIsNotNone(source_ref())
                assert_array_equal(nested, [6, 4, 2])
                nested[0] = 99.0
                assert_array_equal(nested, [99, 4, 2])
                nested[...] = np.array([7, 8, 9], dtype='float64')
                assert_array_equal(nested, [7, 8, 9])
                del nested
                gc.collect()
                self.assertIsNone(source_ref())

    def test_SimpleArray_clone(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        sarr.fill(2.0)
        sarr_ref = sarr
        sarr_clone = sarr.clone()

        self.assertTrue(sarr_ref is sarr)
        np.testing.assert_equal(sarr_ref.ndarray[...], sarr.ndarray[...])

        self.assertFalse(sarr_clone is sarr)
        self.assertEqual(sarr.shape, sarr_clone.shape)
        self.assertEqual(sarr.stride, sarr_clone.stride)
        np.testing.assert_equal(sarr_clone.ndarray[...], sarr.ndarray[...])

        sarr[0, 0, 3] = 3.0
        self.assertEqual(sarr_ref[0, 0, 3], 3.0)
        self.assertEqual(sarr_clone[0, 0, 3], 2.0)

    def test_SimpleArray_clone_empty_shape(self):
        sarr = solvcon.SimpleArrayFloat64(shape=[])
        sarr_clone = sarr.clone()

        self.assertIsNot(sarr, sarr_clone)
        self.assertEqual((), sarr_clone.shape)
        self.assertEqual((), sarr_clone.stride)
        self.assertEqual(sarr.size, sarr_clone.size)
        self.assertEqual(sarr.nbytes, sarr_clone.nbytes)
        with self.assertRaisesRegex(
                IndexError, 'cannot slice an array without storage'):
            sarr_clone[...]

    def test_SimpleArray_clone_zero_size(self):
        for shape in ((0,), (0, 3), (3, 0), (2, 1, 0)):
            with self.subTest(shape=shape):
                sarr = solvcon.SimpleArrayFloat64(shape=shape)
                sarr_clone = sarr.clone()

                self.assertIsNot(sarr, sarr_clone)
                self.assertEqual(shape, sarr_clone.shape)
                self.assertEqual(sarr.stride, sarr_clone.stride)
                self.assertEqual(0, sarr_clone.size)
                self.assertEqual(0, sarr_clone.nbytes)
                np.testing.assert_array_equal(sarr.ndarray, sarr_clone.ndarray)

    def test_SimpleArray_transpose(self):
        def check_equal(sarr, ndarr):
            self.assertEqual(sarr.shape, ndarr.shape)
            shape = sarr.shape
            for idx1 in range(shape[0]):
                for idx2 in range(shape[1]):
                    for idx3 in range(shape[2]):
                        for idx4 in range(shape[3]):
                            ndnum = ndarr[idx1, idx2, idx3, idx4]
                            sarrnum = sarr[idx1, idx2, idx3, idx4]
                            self.assertEqual(ndnum, sarrnum)

        ndarr = np.arange(2 * 3 * 4 * 5, dtype='float64')
        ndarr = ndarr.reshape((2, 3, 4, 5))
        ndarrT = ndarr.transpose()

        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        sarr2 = sarr.transpose()
        check_equal(sarr, ndarrT)
        check_equal(sarr2, ndarrT)
        self.assertEqual(memoryview(sarr), memoryview(sarr2))

        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        sarr2 = sarr.transpose(inplace=False)
        check_equal(sarr, ndarr)
        check_equal(sarr2, ndarrT)
        self.assertNotEqual(memoryview(sarr), memoryview(sarr2))

        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        sarr2 = sarr.T
        check_equal(sarr, ndarr)
        check_equal(sarr2, ndarrT)
        self.assertNotEqual(memoryview(sarr), memoryview(sarr2))

        ndarrT = ndarr.transpose(0, 3, 2, 1)

        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        sarr2 = sarr.transpose((0, 3, 2, 1))
        check_equal(sarr, ndarrT)
        check_equal(sarr2, ndarrT)
        self.assertEqual(memoryview(sarr), memoryview(sarr2))

        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        sarr2 = sarr.transpose((0, 3, 2, 1), inplace=False)
        check_equal(sarr, ndarr)
        check_equal(sarr2, ndarrT)
        self.assertNotEqual(memoryview(sarr), memoryview(sarr2))

    def test_SimpleArray_transpose_invalid_axes(self):
        ndarr = np.arange(24, dtype='float64').reshape(2, 3, 4)
        cases = [
            ((0, 0, 2), 'axis already set'),
            ((2, 1, 2), 'axis already set'),
            ((0, 1), 'axis size mismatch'),
            ((0, 1, 3), 'axis out of range'),
        ]
        for inplace, copy, (axes, message) in itertools.product(
                (False, True), (False, True), cases):
            with self.subTest(inplace=inplace, copy=copy, axes=axes):
                sarr = solvcon.SimpleArrayFloat64(array=ndarr.copy())
                original_stride = sarr.stride

                with self.assertRaisesRegex(RuntimeError, message):
                    sarr.transpose(axis=axes, inplace=inplace, copy=copy)

                self.assertEqual(sarr.shape, ndarr.shape)
                self.assertEqual(sarr.stride, original_stride)
                np.testing.assert_array_equal(sarr.ndarray, ndarr)

    def test_SimpleArray_transpose_modes(self):
        ndarr = np.arange(24, dtype='float64').reshape(2, 3, 4)
        for inplace, copy, axes in itertools.product(
                (False, True), (False, True), (None, (2, 0, 1))):
            with self.subTest(inplace=inplace, copy=copy, axes=axes):
                sarr = solvcon.SimpleArrayFloat64(array=ndarr.copy())
                expected = ndarr.transpose(axes)

                result = sarr.transpose(axis=axes, inplace=inplace, copy=copy)

                np.testing.assert_array_equal(result.ndarray, expected)
                np.testing.assert_array_equal(
                    sarr.ndarray, expected if inplace else ndarr)
                if not inplace:
                    result.ndarray.flat[0] = -1
                    np.testing.assert_array_equal(sarr.ndarray, ndarr)

        ndarr = np.array(3.5, dtype='float64')
        for inplace in (False, True):
            with self.subTest(shape=(), inplace=inplace):
                sarr = solvcon.SimpleArrayFloat64(array=ndarr)
                result = sarr.transpose(axis=(), inplace=inplace, copy=True)

                self.assertEqual(result.shape, ())
                np.testing.assert_array_equal(result.ndarray, ndarr)
                self.assertFalse(np.shares_memory(result.ndarray, ndarr))

    def test_SimpleArray_transpose_copy(self):
        # Physical (deep-copy) transpose variants.  Cover 1D, 2D, 3D, 4D;
        # square / non-square; C-contiguous / F-contiguous input.

        def make_sarr(ndarr):
            return solvcon.SimpleArrayFloat64(array=ndarr.copy())

        def values_equal(sarr, ref):
            np.testing.assert_array_equal(np.array(sarr, copy=False), ref)

        shapes = [
            (7,),
            (3, 5),
            (4, 4),
            (2, 3, 4),
            (2, 3, 4, 5),
        ]

        for shape in shapes:
            ndarr = np.arange(
                int(np.prod(shape)), dtype="float64").reshape(shape)

            # transpose_copy(): equivalent to numpy a.T then a fresh C-contig.
            sarr = make_sarr(ndarr)
            self.assertTrue(sarr.is_c_contiguous)
            tc = sarr.transpose_copy()
            self.assertEqual(tc.shape, ndarr.T.shape)
            self.assertTrue(tc.is_c_contiguous)
            values_equal(tc, np.ascontiguousarray(ndarr.T))
            # Source unchanged.
            values_equal(sarr, ndarr)

            # to_row_major(): same shape and values, C-contiguous.
            rm = sarr.to_row_major()
            self.assertEqual(rm.shape, ndarr.shape)
            self.assertTrue(rm.is_c_contiguous)
            values_equal(rm, ndarr)

            # to_column_major(): same shape and values, F-contiguous.
            cm = sarr.to_column_major()
            self.assertEqual(cm.shape, ndarr.shape)
            self.assertTrue(cm.is_f_contiguous)
            values_equal(cm, ndarr)

            # transpose(copy=True): in-place physical transpose.
            mutated = make_sarr(ndarr)
            mutated.transpose(copy=True)
            self.assertEqual(mutated.shape, ndarr.T.shape)
            self.assertTrue(mutated.is_c_contiguous)
            values_equal(mutated, np.ascontiguousarray(ndarr.T))

            # Round trip: transpose_copy twice gives the original.
            roundtrip = sarr.transpose_copy().transpose_copy()
            self.assertEqual(roundtrip.shape, ndarr.shape)
            values_equal(roundtrip, ndarr)

            # Mutating the source after the copy does not affect the copy.
            tc_before = np.array(tc, copy=True)
            np.array(sarr, copy=False).flat[0] = -42.0
            values_equal(tc, tc_before)

        # F-contiguous source: take a transpose view to get non-C-contig
        # storage, then verify the copy variants still produce correct output.
        for shape in [(3, 5), (2, 3, 4), (2, 3, 4, 5)]:
            ndarr = np.arange(
                int(np.prod(shape)), dtype="float64").reshape(shape)

            sarr = make_sarr(ndarr)
            # transpose(inplace=False) returns a view that swaps shape/stride;
            # the resulting array is F-contiguous w.r.t. its new shape.
            fview = sarr.transpose(inplace=False)
            self.assertEqual(fview.shape, ndarr.T.shape)
            self.assertTrue(fview.is_f_contiguous)
            self.assertFalse(fview.is_c_contiguous)

            # transpose_copy on an F-contig array should yield a C-contig
            # buffer whose contents are the (further) transpose, i.e. ndarr.
            tc = fview.transpose_copy()
            self.assertEqual(tc.shape, ndarr.shape)
            self.assertTrue(tc.is_c_contiguous)
            values_equal(tc, ndarr)

            # to_row_major on an F-contig array reorders bytes.
            rm = fview.to_row_major()
            self.assertEqual(rm.shape, ndarr.T.shape)
            self.assertTrue(rm.is_c_contiguous)
            values_equal(rm, ndarr.T)

            # to_column_major on an F-contig array is essentially a clone.
            cm = fview.to_column_major()
            self.assertEqual(cm.shape, ndarr.T.shape)
            self.assertTrue(cm.is_f_contiguous)
            values_equal(cm, ndarr.T)

        ndarr = np.arange(60, dtype='float64').reshape((3, 4, 5))
        for layout, view in (
            ('contiguous', ndarr[0]),
            ('fortran', ndarr[0].T),
            ('stepped', ndarr[0, ::-1, ::2]),
            ('strided_nd', ndarr[::-1, ::2, ::-2]),
        ):
            for method in ('to_row_major', 'to_column_major',
                           'transpose_copy'):
                with self.subTest(layout=layout, method=method):
                    before = view.copy()
                    sarr = solvcon.SimpleArrayFloat64(array=view)
                    sarr.nghost = 1
                    ref = before.T if method == 'transpose_copy' else before
                    out = getattr(sarr, method)()

                    values_equal(out, ref)
                    self.assertEqual(sarr.nghost, 1)
                    out.ndarray[...] = -1
                    values_equal(sarr, before)

    def test_SimpleArray_ghost_1d(self):

        sarr = solvcon.SimpleArrayFloat64(4 * 3 * 2)
        ndarr = np.array(sarr, copy=False)
        ndarr[:] = np.arange(24)  # initialize contents

        sarr.nghost = 10

        self.assertTrue(sarr.has_ghost)
        self.assertEqual(10, sarr.nghost)
        self.assertEqual(14, sarr.nbody)

        v = 0
        for i in range(-10, 14):
            self.assertEqual(v, sarr[i])
            v += 1

        self.assertEqual(23, sarr[-11])
        self.assertEqual(10, sarr[-24])
        self.assertEqual(0, sarr[-34])

    def test_SimpleArray_ghost_1d_out_of_range(self):
        sarr = solvcon.SimpleArrayFloat64(4 * 3 * 2)
        sarr.nghost = 10

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: index -35 < -nghost - shape\[0\]: -34"
        ):
            sarr[-35]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: index 14 >= 14 \(shape\[0\]: 24 - nghost: 10\)"
        ):
            sarr[14]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: index -35 < -nghost - shape\[0\]: -34"
        ):
            sarr[-35] = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: index 14 >= 14 \(shape\[0\]: 24 - nghost: 10\)"
        ):
            sarr[14] = 1

    def test_SimpleArray_ghost_1d_shifted_negative_index(self):
        sarr = solvcon.SimpleArrayInt8(8)
        sarr.ndarray[:] = np.arange(8, dtype='int8')
        sarr.nghost = 3

        self.assertEqual(5, sarr.nbody)
        self.assertEqual(7, sarr[-4])
        self.assertEqual(0, sarr[-3])
        self.assertEqual(0, sarr[-11])
        sarr[-4] = 70
        sarr[-3] = 30
        self.assertEqual(70, sarr.ndarray[7])
        self.assertEqual(30, sarr.ndarray[0])

    def test_SimpleArray_ghost_1d_strided(self):
        base = np.arange(12, dtype='float64')
        strided = base[::2]
        sarr = solvcon.SimpleArrayFloat64(array=strided)
        sarr.nghost = 2

        self.assertEqual(2, sarr.stride[0])
        self.assertEqual(0, sarr[-2])
        self.assertEqual(10, sarr[-3])
        sarr[-3] = 200
        self.assertEqual(200, base[10])

    def test_SimpleArray_ghost_invalid_setting(self):
        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: cannot set nghost 11 > shape\(0\) 10"
        ):
            sarr = solvcon.SimpleArrayInt8(10)
            sarr.nghost = 11

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: cannot set nghost 1 > 0 to an empty array"
        ):
            sarr = solvcon.SimpleArrayInt8(())
            sarr.nghost = 1

    def test_SimpleArray_ghost_md(self):

        sarr = solvcon.SimpleArrayFloat64((4, 3, 2))
        ndarr = np.array(sarr, copy=False)
        np.ravel(ndarr)[:] = np.arange(24)  # initialize contents

        sarr.nghost = 1

        self.assertTrue(sarr.has_ghost)
        self.assertEqual(1, sarr.nghost)
        self.assertEqual(3, sarr.nbody)

        v = 0
        for i in range(-1, 3):
            for j in range(3):
                for k in range(2):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

        self.assertEqual(18, sarr[-2, 0, 0])
        self.assertEqual(0, sarr[-5, 0, 0])
        self.assertEqual(10, sarr[0, -1, 0])
        self.assertEqual(11, sarr[0, -1, -1])
        sarr[-2, 0, 0] = 180
        sarr[0, -1, -1] = 110
        self.assertEqual(180, ndarr[3, 0, 0])
        self.assertEqual(110, ndarr[1, 2, 1])

    def test_SimpleArray_ghost_md_out_of_range(self):
        sarr = solvcon.SimpleArrayFloat64((4, 3, 2))
        sarr.nghost = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray::normalize_index\(\): empty index"
        ):
            invalid_empty_idx = ()
            sarr[invalid_empty_idx]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 0 in \[-6, 0, 0\] "
                r"< -nghost - shape\[0\]: -5"
        ):
            sarr[-6, 0, 0]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 0 in \[3, 0, 0\] >= nbody: 3 "
                r"\(shape\[0\]: 4 - nghost: 1\)"
        ):
            sarr[3, 0, 0]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 1 in \[0, -4, 0\] < 0"
        ):
            sarr[0, -4, 0]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 2 in \[0, 2, 2\] >= shape\[2\]: 2"
        ):
            sarr[0, 2, 2]

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray::normalize_index\(\): empty index"
        ):
            invalid_empty_idx = ()
            sarr[invalid_empty_idx] = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 0 in \[-6, 0, 0\] "
                r"< -nghost - shape\[0\]: -5"
        ):
            sarr[-6, 0, 0] = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 0 in \[3, 0, 0\] >= nbody: 3 "
                r"\(shape\[0\]: 4 - nghost: 1\)"
        ):
            sarr[3, 0, 0] = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 1 in \[0, -4, 0\] < 0"
        ):
            sarr[0, -4, 0] = 1

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray: dim 2 in \[0, 2, 2\] >= shape\[2\]: 2"
        ):
            sarr[0, 2, 2] = 1

    def test_SimpleArray_negative_index_1d(self):
        sarr = solvcon.SimpleArrayFloat64(4 * 3 * 2)
        ndarr = np.array(sarr, copy=False)
        ndarr[:] = np.arange(24)  # initialize contents

        self.assertFalse(sarr.has_ghost)
        self.assertEqual(0, sarr.nghost)
        self.assertEqual(24, sarr.nbody)

        v = 0
        for i in range(24):
            self.assertEqual(v, sarr[i])
            v += 1

        self.assertEqual(23, sarr[-1])
        self.assertEqual(0, sarr[-24])

    def test_SimpleArray_negative_index_1d_strided(self):
        base = np.arange(12, dtype='float64')
        strided = base[::2]
        sarr = solvcon.SimpleArrayFloat64(array=strided)

        self.assertEqual(2, sarr.stride[0])
        self.assertEqual(4, sarr[2])
        self.assertEqual(10, sarr[-1])
        sarr[1] = 100
        self.assertEqual(100, base[2])

    def test_SimpleArray_negative_index_md(self):
        sarr = solvcon.SimpleArrayFloat64((4, 3, 2))
        ndarr = np.array(sarr, copy=False)
        np.ravel(ndarr)[:] = np.arange(24)  # initialize contents

        self.assertFalse(sarr.has_ghost)
        self.assertEqual(0, sarr.nghost)
        self.assertEqual(4, sarr.nbody)

        self.assertEqual(23, sarr[-1, -1, -1])
        self.assertEqual(0, sarr[-4, -3, -2])
        sarr[-1, -1, -1] = 230
        self.assertEqual(230, ndarr[3, 2, 1])

    def test_SimpleArray_scalar_index_rejects_md(self):
        sarr = solvcon.SimpleArrayFloat64((4, 3, 2))

        with self.assertRaisesRegex(
                IndexError,
                r"SimpleArray::normalize_index\(\): cannot use scalar index "
                r"for 3-dimensional array"
        ):
            sarr[-1]

    def test_scalar_indices(self):
        for cls in (solvcon.SimpleArrayFloat64, solvcon.SimpleArray):
            source = np.arange(6, dtype='float64').reshape(2, 3)
            array = cls(array=source)
            for key in ((1, 2), [1, 2], (np.int64(1), np.int64(2))):
                with self.subTest(cls=cls, key=key):
                    self.assertEqual(array[key], 5)
            line = cls(array=source.reshape(-1))
            self.assertEqual(line[np.int64(2)], 2)

    def test_SimpleArray_types(self):

        def _check(sarr, nbytes, dtype, get=True):
            self.assertEqual(nbytes, sarr.nbytes)
            self.assertEqual(dtype, sarr.ndarray.dtype)
            if get:
                dtype = getattr(np, dtype)
                self.assertEqual(dtype, sarr.ndarray.dtype)

        # Boolean.
        _check(solvcon.SimpleArrayBool((2, 3, 4)), 24, 'bool', get=False)
        _check(solvcon.SimpleArrayBool((2, 3, 4)), 24, 'bool_')

        # Integer types.
        _check(solvcon.SimpleArrayInt8((2, 3)), 6, 'int8')
        _check(solvcon.SimpleArrayUint8((2, 3)), 6, 'uint8')
        _check(solvcon.SimpleArrayInt16((3, 5)), 30, 'int16')
        _check(solvcon.SimpleArrayUint16((3, 5)), 30, 'uint16')
        _check(solvcon.SimpleArrayInt32(7), 28, 'int32')
        _check(solvcon.SimpleArrayUint32(7), 28, 'uint32')
        _check(solvcon.SimpleArrayInt64((2, 3, 4)), 2 * 3 * 4 * 8, 'int64')
        _check(solvcon.SimpleArrayUint64((2, 3, 4)), 2 * 3 * 4 * 8, 'uint64')

        # Real-number types.
        _check(solvcon.SimpleArrayFloat32((2, 3, 4, 5)), 2 * 3 * 4 * 5 * 4,
               'float32')
        _check(solvcon.SimpleArrayFloat64((2, 3, 4, 5)), 2 * 3 * 4 * 5 * 8,
               'float64')

    def test_SimpleArray_from_ndarray(self):

        ndarr = np.arange(24, dtype='float64').reshape((2, 3, 4))

        with self.assertRaisesRegex(RuntimeError, r"dtype mismatch"):
            solvcon.SimpleArrayInt8(array=ndarr)
        with self.assertRaisesRegex(RuntimeError, r"dtype mismatch"):
            solvcon.SimpleArrayUint64(array=ndarr)
        with self.assertRaisesRegex(RuntimeError, r"dtype mismatch"):
            solvcon.SimpleArrayFloat32(array=ndarr)

        sarr_from_py = solvcon.SimpleArrayFloat64(array=ndarr)
        self.assertTrue(sarr_from_py.is_from_python)

        sarr_from_cpp = solvcon.SimpleArrayFloat64(shape=(2, 3, 4))
        self.assertFalse(sarr_from_cpp.is_from_python)

        shape = (2, 3, 5, 7)
        np_sarr = np.empty(shape, dtype='float64')
        py_sarr = solvcon.SimpleArrayFloat64(array=np_sarr)
        self.assertTupleEqual(shape, py_sarr.shape)
        self.assertEqual(np_sarr.nbytes, py_sarr.nbytes)
        self.assertEqual(np_sarr.size, py_sarr.size)

        shape = (5, 5, 5, 5)
        np_sarr = np.empty(shape, dtype='float64')
        for i in range(5):
            for j in range(5):
                for k in range(5):
                    for x in range(5):
                        np_sarr[i, j, k, x] = i * 1000 + j * 100 + k * 10 + x

        py_sarr = solvcon.SimpleArrayFloat64(array=np_sarr)
        self.assertTupleEqual(shape, py_sarr.shape)
        self.assertEqual(np_sarr.nbytes, py_sarr.nbytes)
        self.assertEqual(np_sarr.size, py_sarr.size)

    def test_SimpleArray_from_ndarray_rejects_byte_stride(self):
        ndarr = np.ndarray(
            (3,), dtype='int32', buffer=bytearray(range(32)), strides=(1,))

        with self.assertRaisesRegex(
                RuntimeError,
                "NumPy byte stride 1 in dimension 0 is not divisible by "
                "item size 4"
        ):
            solvcon.SimpleArrayInt32(array=ndarr)

    def test_SimpleArray_from_ndarray_rejects_unaligned_data(self):
        ndarr = np.ndarray(
            (3,), dtype='int32', buffer=bytearray(range(32)), offset=1)

        with self.assertRaisesRegex(
                RuntimeError,
                "NumPy data pointer is not aligned for item alignment 4"
        ):
            solvcon.SimpleArrayInt32(array=ndarr)

    def test_SimpleArray_from_ndarray_content(self):

        ndarr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        # Populate using ndarray interface.
        sarr.ndarray.fill(1)
        self.assertTrue((ndarr == 1).all())
        # Set value using setitem interface.
        sarr[0, 0, 0] = 10
        self.assertFalse((ndarr == 1).all())
        # Repopulate using ndarray interface.
        sarr.ndarray.fill(100)
        self.assertTrue((ndarr == 100).all())

        ndarr = np.zeros((2, 3, 4), dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=ndarr)
        # Reassign the numpy array to ensure data is not shared.
        ndarr = np.zeros((2, 3, 4), dtype='complex128')

        for i in range(2):
            for j in range(3):
                for k in range(4):
                    ndarr[i, j, k] = complex(i + j, k)
                    sarr[i, j, k] = ndarr[i, j, k]
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    complex_ndarr = complex(ndarr[i, j, k])
                    complex_sarr = complex(sarr[i, j, k])
                    self.assertEqual(complex_ndarr, complex_sarr)

    def test_SimpleArray_from_ndarray_slice(self):
        ndarr = np.arange(1000, dtype='float64').reshape((10, 10, 10))
        parr = ndarr[1:7:3, 6:2:-1, 3:9]
        sarr = solvcon.SimpleArrayFloat64(array=ndarr[1:7:3, 6:2:-1, 3:9])

        for i in range(2):
            for j in range(4):
                for k in range(6):
                    self.assertEqual(parr[i, j, k], sarr[i, j, k])
        self.assertEqual(parr.nbytes, sarr.nbytes)
        self.assertEqual(parr.size, sarr.size)

    def test_SimpleArray_from_ndarray_transpose(self):
        ndarr = np.arange(350, dtype='float64').reshape((5, 7, 10))
        # The following array is F contiguous.
        parr = ndarr[2:4].T
        sarr = solvcon.SimpleArrayFloat64(array=ndarr[2:4].T)

        for i in range(10):
            for j in range(7):
                for k in range(2):
                    self.assertEqual(parr[i, j, k], sarr[i, j, k])

    def test_SimpleArray_broadcast_ellipsis_shape(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.arange(2 * 3 * 4, dtype='float64').reshape((2, 3, 4))
        sarr[...] = ndarr[...]
        v = 0
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

        ndarr = np.arange(2 * 3, dtype='float64').reshape((2, 3))
        with self.assertRaisesRegex(
                RuntimeError,
                r"Broadcast input array from shape\(2, 3\) "
                r"into shape\(2, 3, 4\)"
        ):
            sarr[...] = ndarr[...]

        ndarr = np.arange(2 * 4 * 3, dtype='float64').reshape((2, 4, 3))
        with self.assertRaisesRegex(
                RuntimeError,
                r"Broadcast input array from shape\(2, 4, 3\) "
                r"into shape\(2, 3, 4\)"
        ):
            sarr[...] = ndarr[...]

    def test_SimpleArray_broadcast_ellipsis_ghost_1d(self):

        N = 13
        G = 3

        sarr = solvcon.SimpleArrayFloat64(N)
        ndarr = np.arange(N, dtype='float64')
        sarr.nghost = G

        sarr[...] = ndarr[...]

        v = 0
        for i in range(-G, N - G):
            self.assertEqual(v, sarr[i])
            v += 1

    def test_SimpleArray_broadcast_ellipsis_ghost_md(self):
        N = 5
        G = 2

        sarr = solvcon.SimpleArrayFloat64((5, 3, 4))
        ndarr = np.arange(5 * 3 * 4, dtype='float64').reshape((5, 3, 4))
        sarr.nghost = G

        sarr[...] = ndarr[...]

        v = 0
        for i in range(-G, N - G):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

    def test_SimpleArray_broadcast_ellipsis_stride(self):

        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.arange(
            (4 * 2) * (3 * 3) * (2 * 4), dtype='float64').reshape(
            (4 * 2, 3 * 3, 2 * 4))

        stride_arr = ndarr[::4, ::3, ::2]

        # point to the same data
        self.assertEqual(ndarr.__array_interface__['data'],
                         stride_arr.__array_interface__['data'])

        sarr[...] = stride_arr[...]

        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(stride_arr[i, j, k], sarr[i, j, k])

    def test_assign_source_layouts(self):
        base = np.arange(8, dtype='float64')
        values = np.arange(4, dtype='float64') + 1.25
        non_itemsize_stride = np.ndarray(
            (4,), dtype='float64', buffer=bytearray(40), strides=(9,))
        unaligned = np.ndarray(
            (4,), dtype='float64', buffer=bytearray(40), offset=1)
        non_itemsize_stride[...] = values
        unaligned[...] = values
        sources = (
            ('negative_stride', base[::-2]),
            ('zero_stride', np.lib.stride_tricks.as_strided(
                base[:1], shape=(4,), strides=(0,))),
            ('non_itemsize_stride', non_itemsize_stride),
            ('unaligned', unaligned),
        )

        for name, source in sources:
            with self.subTest(name=name):
                sarr = solvcon.SimpleArrayFloat64(shape=source.shape, value=-1)
                sarr[...] = source
                np.testing.assert_array_equal(sarr.ndarray, source)

        with self.subTest(name='zero_dimensional'):
            backing = np.array(-1.0, dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=backing)
            sarr[...] = np.array(1.25, dtype='float64')
            self.assertEqual(1.25, backing)

    def test_assign_overlap(self):
        cases = (
            ('shift_right', np.s_[1:], np.s_[:-1]),
            ('reverse', np.s_[:], np.s_[::-1]),
        )
        for name, destination_key, source_key in cases:
            with self.subTest(name=name):
                backing = np.arange(1, 6, dtype='float64')
                expected = backing.copy()
                expected[destination_key] = expected[source_key].copy()
                sarr = solvcon.SimpleArrayFloat64(array=backing)
                sarr[destination_key] = sarr.ndarray[source_key]
                np.testing.assert_array_equal(backing, expected)

    def test_assign_empty_conversion(self):
        backing = np.empty((2, 0), dtype='float64')
        source = np.empty((2, 0), dtype='complex128')
        sarr = solvcon.SimpleArrayFloat64(array=backing)
        sarr[...] = source

    def test_fill_layouts(self):
        cases = (
            ('positive_stride', np.s_[:, ::2]),
            ('negative_stride', np.s_[::-1, ::-2]),
        )
        for name, key in cases:
            with self.subTest(name=name):
                backing = np.arange(12, dtype='float64').reshape((3, 4))
                expected = backing.copy()
                expected[key] = -2
                sarr = solvcon.SimpleArrayFloat64(array=backing[key])
                sarr.fill(-2)
                np.testing.assert_array_equal(backing, expected)

        with self.subTest(name='negative_stride_ghost'):
            backing = np.arange(10, dtype='float64')
            expected = backing.copy()
            expected[8:1:-2] = -2
            sarr = solvcon.SimpleArrayFloat64(array=backing[8:1:-2])
            sarr.nghost = 1
            sarr.fill(-2)
            np.testing.assert_array_equal(backing, expected)

        with self.subTest(name='fortran_contiguous'):
            backing = np.asfortranarray(
                np.arange(12, dtype='float64').reshape((3, 4)),
                dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=backing)
            sarr.fill(-2)
            np.testing.assert_array_equal(
                backing, np.full((3, 4), -2, dtype='float64'))

        with self.subTest(name='zero_stride'):
            backing = np.arange(7, dtype='float64')
            view = np.lib.stride_tricks.as_strided(
                backing[1:], shape=(3, 2), strides=(0, 16))
            expected = backing.copy()
            expected[[1, 3]] = -2
            sarr = solvcon.SimpleArrayFloat64(array=view)
            sarr.fill(-2)
            np.testing.assert_array_equal(backing, expected)

    def test_SimpleArray_broadcast_ellipsis_dtype(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.arange(2 * 3 * 4, dtype='int32').reshape((2, 3, 4))
        sarr[...] = ndarr[...]
        v = 0
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.arange(2 * 3 * 4, dtype='uint8').reshape((2, 3, 4))
        sarr[...] = ndarr[...]
        v = 0
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        ndarr = np.arange(2 * 3 * 4, dtype='float32').reshape((2, 3, 4))
        sarr[...] = ndarr[...]
        v = 0
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(v, sarr[i, j, k])
                    v += 1

    def test_SimpleArray_broadcast_error_preserves_nghost(self):
        sarr = solvcon.SimpleArrayFloat64(shape=(2, 2), value=0)
        rhs = np.ones((2, 2), dtype='complex128')

        for key in (Ellipsis, np.s_[:, :]):
            with self.subTest(key=key):
                sarr.nghost = 1
                with self.assertRaisesRegex(
                        RuntimeError,
                        r"^Cannot convert between complex and "
                        r"non-complex types$"
                ):
                    sarr[key] = rhs
                self.assertEqual(1, sarr.nghost)

    def test_SimpleArray_broadcast_slice_basic(self):
        ndarr_input = np.arange(
            1 * 2 * 3 * 4 * 5, dtype='float64').reshape((1, 2, 3, 4, 5))
        ndarr_input += 999  # just a magic number

        def init(sarr):
            v = 0
            for x1 in range(sarr.shape[0]):
                for x2 in range(sarr.shape[1]):
                    for x3 in range(sarr.shape[2]):
                        for x4 in range(sarr.shape[3]):
                            for x5 in range(sarr.shape[4]):
                                sarr[x1, x2, x3, x4, x5] = v
                                v += 1

        def check(sarr, ndarr):
            for x1 in range(sarr.shape[0]):
                for x2 in range(sarr.shape[1]):
                    for x3 in range(sarr.shape[2]):
                        for x4 in range(sarr.shape[3]):
                            for x5 in range(sarr.shape[4]):
                                self.assertEqual(
                                    ndarr[x1, x2, x3, x4, x5],
                                    sarr[x1, x2, x3, x4, x5])

        sarr = solvcon.SimpleArrayFloat64((2, 2, 3, 4, 5))
        ndarr = np.arange(2 * 2 * 3 * 4 * 5, dtype='float64').reshape(
            (2, 2, 3, 4, 5))
        init(sarr)
        sarr[::2, ...] = ndarr_input[...]
        ndarr[::2, ...] = ndarr_input[...]
        check(sarr, ndarr)

        sarr = solvcon.SimpleArrayFloat64((2, 4, 3, 4, 5))
        ndarr = np.arange(2 * 4 * 3 * 4 * 5, dtype='float64').reshape(
            (2, 4, 3, 4, 5))
        init(sarr)
        sarr[::2, ::2, ...] = ndarr_input[...]
        ndarr[::2, ::2, ...] = ndarr_input[...]
        check(sarr, ndarr)

        sarr = solvcon.SimpleArrayFloat64((2, 2, 3, 8, 10))
        ndarr = np.arange(
            2 * 2 * 3 * 8 * 10, dtype='float64').reshape((2, 2, 3, 8, 10))
        init(sarr)
        sarr[::2, ..., ::2, ::2] = ndarr_input[...]
        ndarr[::2, ..., ::2, ::2] = ndarr_input[...]
        check(sarr, ndarr)

        sarr = solvcon.SimpleArrayFloat64((1, 2, 3, 8, 10))
        ndarr = np.arange(
            1 * 2 * 3 * 8 * 10, dtype='float64').reshape((1, 2, 3, 8, 10))
        init(sarr)
        sarr[..., ::2, ::2] = ndarr_input[...]
        ndarr[..., ::2, ::2] = ndarr_input[...]
        check(sarr, ndarr)

        sarr = solvcon.SimpleArrayFloat64((2, 4, 6, 8, 10))
        ndarr = np.arange(
            2 * 4 * 6 * 8 * 10, dtype='float64').reshape((2, 4, 6, 8, 10))
        init(sarr)
        sarr[::2, ::2, ::2, ::2, ::2] = ndarr_input[...]
        ndarr[::2, ::2, ::2, ::2, ::2] = ndarr_input[...]
        check(sarr, ndarr)

        sarr = solvcon.SimpleArrayFloat64((2, 6, 3, 4, 5))
        ndarr = np.arange(
            2 * 6 * 3 * 4 * 5, dtype='float64').reshape((2, 6, 3, 4, 5))
        init(sarr)
        sarr[::2, ::3, ::, :, ::1] = ndarr_input[...]
        ndarr[::2, ::3, ::, :, ::1] = ndarr_input[...]
        check(sarr, ndarr)

    def test_SimpleArray_broadcast_slice_complex_ndarray(self):
        ndarr = np.zeros((2, 3), dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=ndarr)

        sarr[0, 1] = 1 + 2j
        ndarr[0, 1] = 1 + 2j
        sarr[1, 2] = solvcon.complex128(3, 4)
        ndarr[1, 2] = 3 + 4j
        np.testing.assert_array_equal(ndarr, sarr.ndarray)

        rhs = np.arange(2 * 3, dtype='float64').reshape((2, 3))
        rhs = (rhs + 3j).astype('complex128')
        sarr[:, :] = rhs
        np.testing.assert_array_equal(rhs, sarr.ndarray)

    def test_SimpleArray_broadcast_slice_shape(self):
        ndarr = np.arange(2 * 3 * 4, dtype='float64').reshape((2, 3, 4))

        sarr = solvcon.SimpleArrayFloat64((4, 6, 8))
        with self.assertRaisesRegex(
                RuntimeError,
                r"Broadcast input array from shape\(2, 3, 4\) "
                r"into shape\(2, 2, 2\)"
        ):
            sarr[::2, ::3, ::4] = ndarr[...]

        sarr = solvcon.SimpleArrayFloat64((4, 6, 8))
        with self.assertRaisesRegex(
                RuntimeError,
                r"Broadcast input array from shape\(2, 3, 4\) "
                r"into shape\(2, 6, 8\)"
        ):
            sarr[::2, ::1, ...] = ndarr[...]

        sarr = solvcon.SimpleArrayFloat64((2, 3, 4))
        sarr[:, :, :, ...] = ndarr
        np.testing.assert_array_equal(sarr.ndarray, ndarr)

        with self.assertRaisesRegex(
                RuntimeError,
                r"syntax error\. dimensions mismatches"
        ):
            sarr[:, :, :, :] = np.zeros((2, 3, 4, 1), dtype='float64')

    def test_SimpleArray_broadcast_slice_from_strided_ndarray(self):
        ndarr_shape = (16, 18, 20, 22, 24)
        ndarr = np.arange(np.prod(ndarr_shape), dtype='float64')
        ndarr = ndarr.reshape(ndarr_shape)
        sliced_ndarr = ndarr[15::-2, 1::2, 19::-2, 1::2, 23::-2]
        expected = sliced_ndarr.copy()
        sarr = solvcon.SimpleArrayFloat64(array=sliced_ndarr)
        self.assertEqual(
            sliced_ndarr[1, 2, 3, 4, 5],
            sarr[1, 2, 3, 4, 5])

        key = np.index_exp[::-2, 1:-1:2, -8:-1:2, 10:2:-3, ...]
        value_shape = expected[key].shape
        value = np.arange(np.prod(value_shape), dtype='float64')
        value = value.reshape(value_shape) + 1000.0

        sarr[key] = value
        expected[key] = value

        np.testing.assert_array_equal(sliced_ndarr, expected)

    def test_slice_layouts(self):
        dtypes = ('bool', 'int8', 'int16', 'int32', 'int64', 'uint8',
                  'uint16', 'uint32', 'uint64', 'float16', 'float32',
                  'float64', 'complex64', 'complex128')
        keys = (np.s_[:], np.s_[...], np.s_[1:4, ...], np.s_[..., 1:4],
                np.s_[1:4:2, ::-1], np.s_[..., 1::2], np.s_[::-1, ...],
                np.s_[2:2], np.s_[100:], np.s_[:-100:-1], np.s_[:, 3:1],
                np.s_[1, :], np.s_[:, -1], np.s_[1, 3:3],
                np.s_[np.int64(1), ...], np.s_[..., np.int64(-1)])
        for dtype, layout, key in itertools.product(
                dtypes, ('C', 'F', 'step', 'reverse', 'zero'), keys):
            data = np.arange(30, dtype='int32').reshape(5, 6).astype(dtype)
            source = {'C': data, 'F': np.asfortranarray(data),
                      'step': data[:, ::2], 'reverse': data[::-1],
                      'zero': np.ndarray(data.shape, dtype=dtype, buffer=data,
                                         strides=(0, data.itemsize))}[layout]
            classes = (getattr(solvcon, 'SimpleArray' + dtype.capitalize()),
                       solvcon.SimpleArray)
            for cls in classes:
                with self.subTest(dtype=dtype, layout=layout, key=key,
                                  cls=cls):
                    array = cls(array=source)
                    result = array[key]
                    self.assertIsInstance(result, cls)
                    self.assertEqual(result.shape, source[key].shape)
                    self.assertEqual(np.asarray(result).dtype, source.dtype)
                    self.assertEqual(result.nghost, 0)
                    assert_array_equal(result, source[key])
                    if result.size:
                        self.assertTrue(np.shares_memory(result, source))
                        assert_array_equal(result[::-1], source[key][::-1])

    def test_SimpleArray_broadcast_slice_ghost_1d(self):
        import math
        N = 13
        G = 3
        STEP = 3

        sarr = solvcon.SimpleArrayFloat64(N)
        ndarr = np.arange(math.ceil(N / STEP), dtype='float64')
        ndarr2 = np.arange(N, dtype='float64')
        sarr.nghost = G

        sarr[::STEP] = ndarr[...]
        ndarr2[::STEP] = ndarr[...]

        print(ndarr2.shape)

        for i in range(0, N, STEP):
            self.assertEqual(ndarr2[i], sarr[i - G])

    def test_SimpleArray_broadcast_slice_ghost_logical_indices(self):
        sarr = solvcon.SimpleArrayFloat64(shape=5, value=0)
        sarr.nghost = 2

        sarr[0] = 10
        sarr[0:1] = np.array([20.0], dtype='float64')

        np.testing.assert_array_equal(
            sarr.ndarray, np.array([0, 0, 20, 0, 0], dtype='float64'))
        self.assertEqual(20, sarr[0])
        self.assertEqual(2, sarr.nghost)

        cases = (
            (np.s_[-2:0], [10, 11], [10, 11, 0, 0, 0]),
            (np.s_[:0], [10, 11], [10, 11, 0, 0, 0]),
            (np.s_[0:], [10, 11, 12], [0, 0, 10, 11, 12]),
            (np.s_[::2], [10, 11, 12], [10, 0, 11, 0, 12]),
            (np.s_[::-1], range(5), [4, 3, 2, 1, 0]),
        )
        for key, value, expected in cases:
            with self.subTest(key=key):
                sarr = solvcon.SimpleArrayFloat64(shape=5, value=0)
                sarr.nghost = 2
                sarr[key] = np.array(value, dtype='float64')
                np.testing.assert_array_equal(sarr.ndarray, expected)
                self.assertEqual(2, sarr.nghost)

    def test_SimpleArray_broadcast_slice_ghost_logical_indices_md(self):
        sarr = solvcon.SimpleArrayFloat64(shape=(5, 3), value=0)
        sarr.nghost = 2
        expected = np.zeros((5, 3), dtype='float64')

        body_value = np.array([[10, 11]], dtype='float64')
        sarr[0:1, 1:3] = body_value
        expected[2:3, 1:3] = body_value

        ghost_value = np.arange(6, dtype='float64').reshape((2, 3))
        sarr[-2:0, ...] = ghost_value
        expected[0:2, ...] = ghost_value

        np.testing.assert_array_equal(sarr.ndarray, expected)
        self.assertEqual(2, sarr.nghost)

    def test_SimpleArray_broadcast_slice_ghost_md(self):
        import math
        N = 5
        G = 2
        STEP = 2

        sarr = solvcon.SimpleArrayFloat64((N, 3, 4))
        ndarr = np.arange(math.ceil(N / STEP) * 3 * 4, dtype='float64') \
            .reshape((math.ceil(N / STEP), 3, 4))
        ndarr2 = np.arange(N * 3 * 4, dtype='float64').reshape((N, 3, 4))
        sarr.nghost = G

        sarr[::STEP, ...] = ndarr[...]
        ndarr2[::STEP, ...] = ndarr[...]

        for i in range(0, N, STEP):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(ndarr2[i, j, k], sarr[i - G, j, k])

    def test_slice_ghost_read_write(self):
        keys = ((np.s_[-2:0], np.s_[:2]),
                (np.s_[0:], np.s_[2:]),
                (np.s_[:], np.s_[:]),
                (np.s_[...], np.s_[...]),
                (np.s_[::-1], np.s_[::-1]),
                (np.s_[0::2, ...], np.s_[2::2, ...]),
                (np.s_[-2:0, ::-1], np.s_[:2, ::-1]),
                (np.s_[..., 1:], np.s_[..., 1:]),
                (np.s_[0, :], np.s_[2, :]),
                (np.s_[-2, ::-1], np.s_[0, ::-1]),
                (np.s_[-3, ...], np.s_[-1, ...]),
                (np.s_[-7, :], np.s_[0, :]),
                (np.s_[..., 1], np.s_[..., 1]))
        for cls, (key, np_key) in itertools.product(
                (solvcon.SimpleArrayFloat64, solvcon.SimpleArray), keys):
            with self.subTest(cls=cls, key=key):
                source = np.arange(15, dtype='float64').reshape(5, 3)
                expected = source.copy()
                array = cls(array=source)
                array.nghost = 2
                result = array[key]
                assert_array_equal(result, source[np_key])
                self.assertEqual(result.nghost, 0)
                first = (0,) * len(result.shape)
                self.assertEqual(result[first], source[np_key][first])
                values = np.full(result.shape, 42, dtype='float64')
                if len(result.shape) == 1:
                    error = ('Broadcast input array from shape(1, {0}) '
                             'into shape({0})').format(result.size)
                    with self.assertRaises(RuntimeError) as raised:
                        array[key] = values[np.newaxis]
                    self.assertEqual(str(raised.exception), error)
                array[key] = values
                assert_array_equal(result, values)
                result[first] = 99.0
                expected[np_key] = values
                expected[np_key][first] = 99
                assert_array_equal(source, expected)
                self.assertEqual(array.nghost, 2)

    def test_SimpleArray_broadcast_slice_negative_bounds(self):
        ndarr_shape = (8, 9, 10, 11, 12)
        ndarr = np.arange(np.prod(ndarr_shape), dtype='float64')
        ndarr = ndarr.reshape(ndarr_shape)
        expected = ndarr.copy()
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)

        key = np.index_exp[-8:-1:2, 8:1:-2, 1:-1:3, ..., -2:-8:-2]
        value_shape = expected[key].shape
        value = np.arange(np.prod(value_shape), dtype='float64')
        value = value.reshape(value_shape) + 1000.0

        sarr[key] = value
        expected[key] = value

        np.testing.assert_array_equal(sarr.ndarray, expected)
        np.testing.assert_array_equal(ndarr, expected)

    def test_SimpleArray_broadcast_slice_zero_step(self):
        ndarr = np.arange(4 * 5 * 6, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        with self.assertRaisesRegex(ValueError, "slice step cannot be zero"):
            sarr[::0, :, :] = np.zeros((4, 5, 6), dtype='float64')

    def test_slice_errors(self):
        cases = ((np.s_[::0], ValueError, 'slice step cannot be zero'),
                 (np.s_[..., ...], RuntimeError,
                  'syntax error. no more than one ellipsis.'),
                 (np.s_[:, :, :], RuntimeError,
                  'syntax error. dimensions mismatches'),
                 (np.s_[None, :], RuntimeError, 'unsupported operation.'),
                 (np.s_[3, :], IndexError, 'index out of range for axis 0'),
                 (np.s_[-8, :], IndexError, 'index out of range for axis 0'),
                 (np.s_[:, 3], IndexError, 'index out of range for axis 1'),
                 (np.s_[:, -4], IndexError, 'index out of range for axis 1'),
                 (np.s_[::2**100], OverflowError,
                  'slice stride exceeds the supported range'),
                 (np.s_[:, ::2**100], OverflowError,
                  'slice byte stride exceeds the supported range'))
        for cls, (key, error, message) in itertools.product(
                (solvcon.SimpleArrayFloat64, solvcon.SimpleArray), cases):
            with self.subTest(cls=cls, key=key):
                source = np.arange(15, dtype='float64').reshape(5, 3)
                expected = source.copy()
                array = cls(array=source)
                array.nghost = 2
                with self.assertRaises(error) as raised:
                    array[key]
                self.assertEqual(str(raised.exception), message)
                with self.assertRaises(error) as raised:
                    array[key] = np.zeros((5, 3), dtype='float64')
                self.assertEqual(str(raised.exception), message)
                self.assertEqual(array.nghost, 2)
                assert_array_equal(array, expected)

    def test_SimpleArray_broadcast_from_list_list(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:, :] = [[1, 2, 3], [4, 5, 6]]
        for i in range(2):
            for j in range(3):
                self.assertEqual(sarr[i, j], i * 3 + j + 1)

        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:1, :2] = [[1, 2]]
        self.assertEqual(sarr[0, 0], 1)
        self.assertEqual(sarr[0, 1], 2)

    def test_SimpleArray_broadcast_from_tuple_list(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:, :] = [(1, 2, 3), (4, 5, 6)]
        for i in range(2):
            for j in range(3):
                self.assertEqual(sarr[i, j], i * 3 + j + 1)

        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:1, :2] = [(1, 2)]
        self.assertEqual(sarr[0, 0], 1)
        self.assertEqual(sarr[0, 1], 2)

    def test_SimpleArray_broadcast_from_tuple_tuple(self):
        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:, :] = ((1, 2, 3), (4, 5, 6))
        for i in range(2):
            for j in range(3):
                self.assertEqual(sarr[i, j], i * 3 + j + 1)

        sarr = solvcon.SimpleArrayFloat64((2, 3))
        sarr[:1, :2] = ((1, 2),)
        self.assertEqual(sarr[0, 0], 1)
        self.assertEqual(sarr[0, 1], 2)

    def test_SimpleArray_SimpleArrayPlex_type_switch(self):
        arrayplex_int32 = solvcon.SimpleArray((2, 3, 4), dtype="int32")

        # from plex to typed
        array_int32 = arrayplex_int32.typed
        self.assertEqual(
            str(type(array_int32)), "<class '_solvcon.SimpleArrayInt32'>")

        # from typed to plex
        arrayplex_int32_2 = array_int32.plex
        self.assertEqual(
            str(type(arrayplex_int32_2)), "<class '_solvcon.SimpleArray'>")

    def test_sort(self):
        # Note: tests on array with ghost indices should be added
        #       in the future

        test_data = [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            [1, 5, 10, 2, 6, 9, 7, 8, 4, 3],
            [1, 0, 1, -3, -4, -1, 1, 9, 5, -4],
            [-1.3, -4.8, 1.5, 0.3, 7.1, 2.5, 4.8, -0.1, 9.4, 7.6]
        ]

        def _check(arr, use_float=False):
            if use_float:
                narr = np.array(arr, dtype='float64')
                sarr = solvcon.SimpleArrayFloat64(array=narr)
            else:
                narr = np.array(arr, dtype='int32')
                sarr = solvcon.SimpleArrayInt32(array=narr)

            args = sarr.argsort()
            for i in range(1, len(args)):
                self.assertLessEqual(sarr[args[i - 1]], sarr[args[i]])

            sorted_arr = sarr.take_along_axis(args)
            for i in range(1, len(sorted_arr)):
                self.assertLessEqual(sorted_arr[i - 1], sorted_arr[i])

            sarr.sort()
            for i in range(1, len(sarr)):
                self.assertLessEqual(sarr[i - 1], sarr[i])

        _check(test_data[0])
        _check(test_data[1])
        _check(test_data[2])
        _check(test_data[3])
        _check(test_data[4], True)

    def test_argsort_breaks_ties_by_position(self):
        # Long enough to reach the unstable branch of std::sort; a handful of
        # elements would be insertion-sorted and tie-break by accident.
        data = np.array([i % 5 for i in range(300)], dtype='int32')
        sarr = solvcon.SimpleArrayInt32(array=data)

        args = sarr.argsort()
        np.testing.assert_array_equal(args.ndarray,
                                      np.argsort(data, kind='stable'))

    def test_argsort_with_ghost(self):
        data = np.array([40, 30, 20, 10], dtype='int32')
        sarr = solvcon.SimpleArrayInt32(array=data)
        sarr.nghost = 1

        # The indices span the whole buffer, as they do for `sort()` and
        # `take_along_axis()`. A basis that skips the ghost part instead reads
        # past the end of the buffer and returns a different order every run.
        np.testing.assert_array_equal(sarr.argsort().ndarray, [3, 2, 1, 0])

    def test_sort_nan_goes_last(self):
        # The built-in `<` answers false in both directions for a NaN, which
        # is not a strict ordering and leaves std::sort undefined.
        nan = float('nan')
        for dtype in ('float16', 'float32', 'float64'):
            with self.subTest(dtype=dtype):
                cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
                data = np.array([3.0, nan, 1.0, nan, 2.0], dtype=dtype)

                sarr = cls(array=data.copy())
                sarr.sort()
                np.testing.assert_array_equal(sarr.ndarray, np.sort(data))

                sarr = cls(array=data.copy())
                np.testing.assert_array_equal(
                    sarr.argsort().ndarray,
                    np.argsort(data, kind='stable'))

                sarr = cls(array=data.copy())
                sarr.sort()
                varr = cls(array=data)
                for side in ('left', 'right'):
                    np.testing.assert_array_equal(
                        sarr.searchsorted(varr, side=side).ndarray,
                        np.searchsorted(np.sort(data), data, side=side))

    def test_sort_complex_nan_goes_last(self):
        nan = float('nan')
        data = np.array([2 + 1j, complex(nan, 0), 1 + 5j,
                         complex(0, nan), 0 + 0j], dtype='complex128')

        sarr = solvcon.SimpleArrayComplex128(array=data.copy())
        sarr.sort()
        np.testing.assert_array_equal(sarr.ndarray, np.sort(data))

        sarr = solvcon.SimpleArrayComplex128(array=data.copy())
        np.testing.assert_array_equal(sarr.argsort().ndarray,
                                      np.argsort(data, kind='stable'))

    def test_sort_complex_is_lexicographic(self):
        # Ordering complex values is undefined unless the order is strict.
        data = np.array([2 + 1j, 1 + 5j, 2 - 1j, 1 + 5j, 0 + 0j],
                        dtype='complex128')

        sarr = solvcon.SimpleArrayComplex128(array=data.copy())
        sarr.sort()
        np.testing.assert_array_equal(sarr.ndarray, np.sort(data))

        sarr = solvcon.SimpleArrayComplex128(array=data.copy())
        np.testing.assert_array_equal(sarr.argsort().ndarray,
                                      np.argsort(data, kind='stable'))

    def test_complex_comparison_is_strict(self):
        # `<` and `>` are bound on the complex scalar, so making the ordering
        # strict changes what Python sees: a value used to compare less than
        # itself. Ties in the reductions resolve to the first occurrence as a
        # result, which is what numpy does.
        value = solvcon.complex128(1.0, 2.0)
        same = solvcon.complex128(1.0, 2.0)

        self.assertFalse(value < same)
        self.assertFalse(value > same)
        self.assertTrue(value == same)

        data = np.array([1 + 1j, 3 + 0j, 1 + 1j], dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=data)
        self.assertEqual(sarr.argmin(), np.argmin(data))
        self.assertEqual(sarr.argmax(), np.argmax(data))

    def test_searchsorted(self):
        # A sorted run is searched forward, so the unsorted and repeating
        # cases are what keep that honest.
        test_data = [
            ([10, 20, 20, 20, 30, 40], [5, 10, 20, 25, 40, 45]),
            ([10, 20, 20, 20, 30, 40], [45, 5, 25, 20, 40, 10]),
            ([10, 20, 20, 20, 30, 40], [40, 30, 25, 20, 10, 5]),
            ([10, 20, 20, 20, 30, 40], [20, 20, 20, 20]),
            ([7, 7, 7, 7], [6, 7, 8]),
            ([1, 2, 3], []),
            ([], [1, 2, 3]),
        ]

        for data, values in test_data:
            ndata = np.array(data, dtype='uint64')
            nvalues = np.array(values, dtype='uint64')
            sarr = solvcon.SimpleArrayUint64(array=ndata)
            varr = solvcon.SimpleArrayUint64(array=nvalues)

            for side in ('left', 'right'):
                got = sarr.searchsorted(varr, side=side)
                want = np.searchsorted(ndata, nvalues, side=side)
                np.testing.assert_array_equal(got.ndarray, want)
                for i, value in enumerate(values):
                    self.assertEqual(sarr.searchsorted(int(value), side=side),
                                     want[i])

    def test_searchsorted_agrees_across_the_forward_run(self):
        # The forward loop, the full search, and the switch between them have
        # to answer alike. This pins what they compute, not which one runs:
        # routing everything through the full search would pass too.
        rng = np.random.default_rng(20260808)
        ndata = np.sort(rng.integers(0, 400, 500).astype('uint64'))
        sarr = solvcon.SimpleArrayUint64(array=ndata)

        # These two drop out of order, ending the forward run early.
        late_drop = np.sort(rng.integers(0, 400, 700).astype('uint64'))
        late_drop[600], late_drop[601] = late_drop[601], late_drop[600]
        head_drop = np.sort(rng.integers(0, 400, 700).astype('uint64'))
        head_drop[0], head_drop[1] = head_drop[1], head_drop[0]

        for values in (np.sort(rng.integers(0, 400, 700).astype('uint64')),
                       np.arange(500, dtype='uint64'),
                       np.full(300, 7, dtype='uint64'),
                       late_drop, head_drop):
            varr = solvcon.SimpleArrayUint64(array=values)

            for side in ('left', 'right'):
                np.testing.assert_array_equal(
                    sarr.searchsorted(varr, side=side).ndarray,
                    np.searchsorted(ndata, values, side=side))

    def test_searchsorted_default_side_is_left(self):
        data = np.array([1.5, 2.5, 2.5, 4.0], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=data)

        self.assertEqual(sarr.searchsorted(2.5), 1)
        self.assertEqual(sarr.searchsorted(2.5, side='right'), 3)

        varr = solvcon.SimpleArrayFloat64(
            array=np.array([2.5, 4.0], dtype='float64'))
        got = sarr.searchsorted(varr)
        np.testing.assert_array_equal(got.ndarray, [1, 3])

    def test_searchsorted_nan(self):
        nan = float('nan')
        for dtype in ('float16', 'float32', 'float64'):
            with self.subTest(dtype=dtype):
                cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
                nvalues = np.array([2.0, nan, 1.0, nan, 3.0], dtype=dtype)
                varr = cls(array=nvalues)
                scalar_nan = nvalues[1]

                # A NaN answers with the trailing run of NaN, not the end of
                # the array, so it must not bound the search of the value
                # after it.
                for data in ([1.0, 2.0, 3.0], [1.0, 2.0, nan],
                             [1.0, nan, nan], [nan]):
                    ndata = np.array(data, dtype=dtype)
                    sarr = cls(array=ndata)

                    for side in ('left', 'right'):
                        self.assertEqual(
                            sarr.searchsorted(scalar_nan, side=side),
                            np.searchsorted(
                                ndata, scalar_nan, side=side))
                        np.testing.assert_array_equal(
                            sarr.searchsorted(varr, side=side).ndarray,
                            np.searchsorted(
                                ndata, nvalues, side=side))

    def test_searchsorted_complex_nan(self):
        nan = float('nan')
        # A complex value with a NaN in either component sorts last as one
        # group, so a real part of 0 does not put `0+nanj` at the front.
        values = [1 + 1j, 2 + 0j, complex(nan, 0),
                  complex(0, nan), complex(nan, nan)]
        nvalues = np.array(values, dtype='complex128')
        varr = solvcon.SimpleArrayComplex128(array=nvalues)

        for count in range(1, len(values) + 1):
            ndata = np.sort(np.array(values[:count], dtype='complex128'))
            sarr = solvcon.SimpleArrayComplex128(array=ndata)

            for side in ('left', 'right'):
                np.testing.assert_array_equal(
                    sarr.searchsorted(varr, side=side).ndarray,
                    np.searchsorted(ndata, nvalues, side=side),
                    err_msg='count=%d side=%s' % (count, side))

    def test_searchsorted_before_first_sample(self):
        # The result is unsigned, so a query before the first sample answers
        # 0 rather than giving `- 1` a negative to land on.
        index = solvcon.SimpleArrayUint64(
            array=np.array([10, 20, 30], dtype='uint64'))
        grid = solvcon.SimpleArrayUint64(
            array=np.array([5, 10, 25, 40], dtype='uint64'))

        got = index.searchsorted(grid, side='right')
        self.assertEqual(got.ndarray.dtype, np.uint64)
        np.testing.assert_array_equal(got.ndarray, [0, 1, 2, 3])

    SEARCHSORTED_DTYPES = (
        'bool', 'int8', 'int16', 'int32', 'int64',
        'uint8', 'uint16', 'uint32', 'uint64',
        'float16', 'float32', 'float64', 'complex64', 'complex128',
    )

    @staticmethod
    def _searchsorted_scalar(dtype, value):
        if dtype.startswith('complex'):
            return getattr(solvcon, dtype)(value.real, value.imag)
        return value.item()

    def test_searchsorted_every_dtype(self):
        rng = np.random.default_rng(20260806)

        for dtype in self.SEARCHSORTED_DTYPES:
            cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
            ndata = np.sort(dtype_sample(rng, dtype, 40))
            nvalues = dtype_sample(rng, dtype, 25)
            sarr = cls(array=ndata)
            varr = cls(array=nvalues)

            for side in ('left', 'right'):
                msg = '%s side=%s' % (dtype, side)
                want = np.searchsorted(ndata, nvalues, side=side)
                np.testing.assert_array_equal(
                    sarr.searchsorted(varr, side=side).ndarray, want,
                    err_msg=msg)
                for i, value in enumerate(nvalues):
                    scalar = self._searchsorted_scalar(dtype, value)
                    self.assertEqual(sarr.searchsorted(scalar, side=side),
                                     want[i], msg)

    def test_searchsorted_invalid_argument(self):
        sarr = solvcon.SimpleArrayFloat64(
            array=np.array([1.0, 2.0], dtype='float64'))

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::searchsorted\(\): "
            r'side must be "left" or "right" but got "middle"'
        ):
            sarr.searchsorted(1.0, side='middle')

        arr2d = solvcon.SimpleArrayFloat64(
            array=np.arange(6, dtype='float64').reshape((2, 3)))

        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::searchsorted\(\): currently only support 1D "
            "array but the array is 2 dimension"
        ):
            arr2d.searchsorted(1.0)

        # A zero-dimensional value array has no shape for the result.
        arr0d = solvcon.SimpleArrayFloat64(
            array=np.array(1.0, dtype='float64'))

        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::searchsorted\(\): currently only support 1D "
            "array but the value array is 0 dimension"
        ):
            sarr.searchsorted(arr0d)

    def test_take_along_axis(self):
        data = [1, 5, 10, 2, 6, 9, 7, 8, 4, 3]
        narr = np.array(data, dtype='int32')
        data_arr = solvcon.SimpleArrayInt32(array=narr)

        # test 1-D indices
        idx = [0, 2, 4, 6, 1, 3, 5, 7]
        narr = np.array(idx, dtype='uint64')
        idx_arr = solvcon.SimpleArrayUint64(array=narr)

        ret_arr = data_arr.take_along_axis(idx_arr)
        for i in range(len(idx)):
            self.assertEqual(ret_arr[i], data[idx[i]])

        ret_arr = data_arr.take_along_axis_simd(idx_arr)
        for i in range(len(idx)):
            self.assertEqual(ret_arr[i], data[idx[i]])

        # test 2-D indices
        idx = [[0, 2, 4, 6], [1, 3, 5, 7]]
        narr = np.array(idx, dtype='uint64')
        idx_arr = solvcon.SimpleArrayUint64(array=narr)

        ret_arr = data_arr.take_along_axis(idx_arr)
        for i in range(len(idx)):
            for j in range(len(idx[i])):
                self.assertEqual(ret_arr[i, j], data[idx_arr[i, j]])

        ret_arr = data_arr.take_along_axis_simd(idx_arr)
        for i in range(len(idx)):
            for j in range(len(idx[i])):
                self.assertEqual(ret_arr[i, j], data[idx_arr[i, j]])

        # test out-of-range index
        idx = [[0, 1], [2, 3], [4, 20]]
        narr = np.array(idx, dtype='uint64')
        idx_arr = solvcon.SimpleArrayUint64(array=narr)

        with self.assertRaisesRegex(
            IndexError,
            r"SimpleArray::take_along_axis\(\): indices\[2, 1\] is 20, " +
            "which is out of range of the array size 10"
        ):
            ret_arr = data_arr.take_along_axis(idx_arr)

        with self.assertRaisesRegex(
            IndexError,
            r"SimpleArray::take_along_axis_simd\(\): indices\[2, 1\] is 20, " +
            "which is out of range of the array size 10"
        ):
            ret_arr = data_arr.take_along_axis_simd(idx_arr)

    def test_take_along_axis_index_views(self):
        data = np.arange(10, 70, 10, dtype='int32')
        source = solvcon.SimpleArrayInt32(array=data)
        base = np.arange(6, dtype='int64')
        indices = solvcon.SimpleArrayInt64(array=base)
        transposed = base.reshape(2, 3).T
        scalar = np.array(2, dtype='int64')
        cases = (
            ('stepped', indices[::2], base[::2]),
            ('reversed', indices[3:0:-1], base[3:0:-1]),
            ('transposed', solvcon.SimpleArrayInt64(array=transposed),
             transposed),
            ('offset', indices[2:5], base[2:5]),
            ('empty', indices[3:3], base[3:3]),
            ('scalar', solvcon.SimpleArrayInt64(array=scalar), scalar),
        )
        for (layout, view, expected_indices), method in itertools.product(
                cases, ('take_along_axis', 'take_along_axis_simd')):
            with self.subTest(layout=layout, method=method):
                result = getattr(source, method)(view)
                self.assertEqual(result.shape, expected_indices.shape)
                assert_array_equal(result.ndarray,
                                   np.take(data, expected_indices))

    def test_take_along_axis_index_view_bounds(self):
        data = np.arange(6, dtype='int32')
        source = solvcon.SimpleArrayInt32(array=data)
        for value, method in itertools.product(
                (6, -1), ('take_along_axis', 'take_along_axis_simd')):
            with self.subTest(value=value, method=method):
                # The invalid value lies outside the first four buffer slots.
                base = np.array([[1, 0, 2, 0], [3, 0, value, 0]],
                                dtype='int64')
                indices = solvcon.SimpleArrayInt64(array=base)[:, ::2]
                with self.assertRaisesRegex(
                    IndexError,
                    rf"SimpleArray::{method}\(\): indices\[1, 1\] is {value}, "
                    "which is out of range of the array size 6"
                ):
                    getattr(source, method)(indices)


class SimpleArrayAlignmentTC(unittest.TestCase):
    """
    Test memory alignment support for SimpleArray.
    Valid alignment values are: 0 (default, no alignment), 16, 32, or 64 bytes.
    Tests cover various array types (Float64, Int32, Uint64) and shapes (1D, 2D, 3D).
    """  # noqa: E501

    def test_default_alignment(self):
        array = solvcon.SimpleArrayFloat64((2, 3, 4))  # default alignment
        self.assertEqual(0, array.alignment)
        self.assertEqual((2, 3, 4), array.shape)

    def test_alignment_creation(self):
        array = solvcon.SimpleArrayFloat64((4, 4), 16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((4, 4), array.shape)

        array = solvcon.SimpleArrayFloat64((8, 8), 32)
        self.assertEqual(32, array.alignment)
        self.assertEqual((8, 8), array.shape)

        array = solvcon.SimpleArrayFloat64((16, 8), 64)
        self.assertEqual(64, array.alignment)
        self.assertEqual((16, 8), array.shape)

    def test_alignment_with_value_initialization(self):
        # default alignment 0
        array = solvcon.SimpleArrayFloat64((4, 4), 3.14159)
        self.assertEqual(0, array.alignment)
        self.assertEqual((4, 4), array.shape)
        self.assertEqual(3.14159, array[0, 0])

        # 16-byte alignment
        array = solvcon.SimpleArrayFloat64((4, 4), 2.71828, 16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((4, 4), array.shape)
        self.assertEqual(2.71828, array[0, 0])

    def test_alignment_validation_valid_values(self):
        solvcon.SimpleArrayFloat64((4, 4), 16)
        solvcon.SimpleArrayFloat64((8, 8), 32)
        solvcon.SimpleArrayFloat64((16, 8), 64)

    def test_alignment_validation_invalid_values(self):
        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 17"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((4, 4), 17)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 100"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((4, 4), 100)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: alignment must be 0, 16, 32, or 64, but got 128"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((16, 16), 128)

    def test_alignment_size_validation(self):
        solvcon.SimpleArrayFloat64((2, 2), 32)  # 2*2*8=32, multiple of 32
        solvcon.SimpleArrayFloat64((4, 4), 64)  # 4*4*8=128, multiple of 64

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((5, 1), 16)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((3, 5), 32)

    def test_alignment_with_operations(self):
        array1 = solvcon.SimpleArrayFloat64((4, 4), 16)
        array2 = solvcon.SimpleArrayFloat64((4, 4), 32)

        self.assertEqual(16, array1.alignment)
        self.assertEqual(32, array2.alignment)

        array1.fill(5.0)
        array2.fill(10.0)

        self.assertEqual(5.0, array1[0, 0])
        self.assertEqual(10.0, array2[0, 0])

        self.assertEqual(5.0 * 16, array1.sum())
        self.assertEqual(10.0 * 16, array2.sum())

    def test_alignment_with_ndarray_conversion(self):
        array = solvcon.SimpleArrayFloat64((4, 4), 16)
        self.assertEqual(16, array.alignment)

        ndarr = np.array(array, copy=False)
        self.assertEqual((4, 4), ndarr.shape)
        self.assertEqual(np.float64, ndarr.dtype)

        array[0, 0] = 42.0
        self.assertEqual(42.0, ndarr[0, 0])

    def test_alignment_with_clone(self):
        array = solvcon.SimpleArrayFloat64((4, 4), 3.14, 32)
        self.assertEqual(32, array.alignment)
        self.assertEqual(3.14, array[0, 0])

        cloned = array.clone()
        self.assertEqual(32, cloned.alignment)
        self.assertEqual((4, 4), cloned.shape)
        self.assertEqual(3.14, cloned[0, 0])

        array[0, 0] = 99.9
        self.assertEqual(99.9, array[0, 0])
        self.assertEqual(3.14, cloned[0, 0])

    def test_alignment_int32_array(self):
        array = solvcon.SimpleArrayInt32((8, 8), 16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((8, 8), array.shape)

        array.fill(42)
        self.assertEqual(42, array[0, 0])
        self.assertEqual(42 * 64, array.sum())

    def test_alignment_uint64_array(self):
        array = solvcon.SimpleArrayUint64((4, 8), 32)
        self.assertEqual(32, array.alignment)
        self.assertEqual((4, 8), array.shape)

        array.fill(100)
        self.assertEqual(100, array[0, 0])
        self.assertEqual(100 * 32, array.sum())

    def test_alignment_with_different_shapes(self):
        array1d = solvcon.SimpleArrayFloat64((32,), 16)
        self.assertEqual(16, array1d.alignment)
        self.assertEqual((32,), array1d.shape)

        array2d = solvcon.SimpleArrayFloat64((4, 8), 32)
        self.assertEqual(32, array2d.alignment)
        self.assertEqual((4, 8), array2d.shape)

        array3d = solvcon.SimpleArrayFloat64((2, 4, 4), 64)
        self.assertEqual(64, array3d.alignment)
        self.assertEqual((2, 4, 4), array3d.shape)

    def test_alignment_with_simd_operations(self):
        size = 16
        alignments = [16, 32, 64]

        for alignment in alignments:
            arr1 = solvcon.SimpleArrayFloat64((size,), alignment)
            arr2 = solvcon.SimpleArrayFloat64((size,), alignment)

            self.assertEqual(alignment, arr1.alignment)
            self.assertEqual(alignment, arr2.alignment)

            for index in range(size):
                arr1[index] = index * 2.0
                arr2[index] = index * 3.0

            result_add = arr1.add_simd(arr2)
            self.assertEqual(0, result_add.alignment)
            for index in range(size):
                expected = index * 2.0 + index * 3.0
                self.assertAlmostEqual(expected, result_add[index])

            result_sub = arr1.sub_simd(arr2)
            self.assertEqual(0, result_sub.alignment)
            for index in range(size):
                expected = index * 2.0 - index * 3.0
                self.assertAlmostEqual(expected, result_sub[index])

            result_mul = arr1.mul_simd(arr2)
            self.assertEqual(0, result_mul.alignment)
            for index in range(size):
                expected = index * 2.0 * index * 3.0
                self.assertAlmostEqual(expected, result_mul[index])

            result_div = arr2.div_simd(arr1)
            self.assertEqual(0, result_div.alignment)
            for index in range(1, size):
                expected = index * 3.0 / (index * 2.0)
                self.assertAlmostEqual(expected, result_div[index])

    def test_alignment_with_simd_operations_multidimensional(self):
        alignments = [16, 32, 64]

        for alignment in alignments:
            array1_2d = solvcon.SimpleArrayFloat64((4, 8), alignment)
            array2_2d = solvcon.SimpleArrayFloat64((4, 8), alignment)

            self.assertEqual(alignment, array1_2d.alignment)
            self.assertEqual(alignment, array2_2d.alignment)
            self.assertEqual((4, 8), array1_2d.shape)
            self.assertEqual((4, 8), array2_2d.shape)

            for i in range(4):
                for j in range(8):
                    array1_2d[i, j] = (i * 8 + j) * 2.0
                    array2_2d[i, j] = (i * 8 + j) * 3.0

            result_add_2d = array1_2d.add_simd(array2_2d)
            self.assertEqual(0, result_add_2d.alignment)
            self.assertEqual((4, 8), result_add_2d.shape)
            for i in range(4):
                for j in range(8):
                    value = i * 8 + j
                    expected = value * 2.0 + value * 3.0
                    self.assertAlmostEqual(expected, result_add_2d[i, j])

            result_sub_2d = array1_2d.sub_simd(array2_2d)
            self.assertEqual(0, result_sub_2d.alignment)
            self.assertEqual((4, 8), result_sub_2d.shape)
            for i in range(4):
                for j in range(8):
                    value = i * 8 + j
                    expected = value * 2.0 - value * 3.0
                    self.assertAlmostEqual(expected, result_sub_2d[i, j])

            result_mul_2d = array1_2d.mul_simd(array2_2d)
            self.assertEqual(0, result_mul_2d.alignment)
            self.assertEqual((4, 8), result_mul_2d.shape)
            for i in range(4):
                for j in range(8):
                    value = i * 8 + j
                    expected = value * 2.0 * value * 3.0
                    self.assertAlmostEqual(expected, result_mul_2d[i, j])

            result_div_2d = array2_2d.div_simd(array1_2d)
            self.assertEqual(0, result_div_2d.alignment)
            self.assertEqual((4, 8), result_div_2d.shape)
            for i in range(4):
                for j in range(8):
                    value = i * 8 + j
                    if value > 0:
                        expected = value * 3.0 / (value * 2.0)
                        self.assertAlmostEqual(expected, result_div_2d[i, j])

            array1_3d = solvcon.SimpleArrayFloat64((2, 4, 4), alignment)
            array2_3d = solvcon.SimpleArrayFloat64((2, 4, 4), alignment)

            self.assertEqual(alignment, array1_3d.alignment)
            self.assertEqual(alignment, array2_3d.alignment)
            self.assertEqual((2, 4, 4), array1_3d.shape)
            self.assertEqual((2, 4, 4), array2_3d.shape)

            for i in range(2):
                for j in range(4):
                    for k in range(4):
                        array1_3d[i, j, k] = (i * 16 + j * 4 + k) * 2.0
                        array2_3d[i, j, k] = (i * 16 + j * 4 + k) * 3.0

            result_add_3d = array1_3d.add_simd(array2_3d)
            self.assertEqual(0, result_add_3d.alignment)
            self.assertEqual((2, 4, 4), result_add_3d.shape)
            for i in range(2):
                for j in range(4):
                    for k in range(4):
                        value = i * 16 + j * 4 + k
                        expected = value * 2.0 + value * 3.0
                        self.assertAlmostEqual(expected,
                                               result_add_3d[i, j, k])

            result_sub_3d = array1_3d.sub_simd(array2_3d)
            self.assertEqual(0, result_sub_3d.alignment)
            self.assertEqual((2, 4, 4), result_sub_3d.shape)
            for i in range(2):
                for j in range(4):
                    for k in range(4):
                        value = i * 16 + j * 4 + k
                        expected = value * 2.0 - value * 3.0
                        self.assertAlmostEqual(expected,
                                               result_sub_3d[i, j, k])

            result_mul_3d = array1_3d.mul_simd(array2_3d)
            self.assertEqual(0, result_mul_3d.alignment)
            self.assertEqual((2, 4, 4), result_mul_3d.shape)
            for i in range(2):
                for j in range(4):
                    for k in range(4):
                        value = i * 16 + j * 4 + k
                        expected = value * 2.0 * value * 3.0
                        self.assertAlmostEqual(expected,
                                               result_mul_3d[i, j, k])

            result_div_3d = array2_3d.div_simd(array1_3d)
            self.assertEqual(0, result_div_3d.alignment)
            self.assertEqual((2, 4, 4), result_div_3d.shape)
            for i in range(2):
                for j in range(4):
                    for k in range(4):
                        value = i * 16 + j * 4 + k
                        if value > 0:
                            expected = value * 3.0 / (value * 2.0)
                            self.assertAlmostEqual(expected,
                                                   result_div_3d[i, j, k])

    def test_alignment_size_validation_multidimensional(self):
        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((1, 3), 16)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((1, 3), 32)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 64"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((3, 3), 64)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((1, 1, 1), 16)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((1, 1, 1), 32)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: size .* must be a multiple of alignment 64"  # noqa E501
        ):
            solvcon.SimpleArrayFloat64((2, 3, 5), 64)

    def test_alignment_with_unaligned_rows(self):
        # 2D arrays that row is not aligned
        array1_2d = solvcon.SimpleArrayFloat64((2, 3), 16)
        array2_2d = solvcon.SimpleArrayFloat64((2, 3), 16)

        self.assertEqual(16, array1_2d.alignment)
        self.assertEqual(16, array2_2d.alignment)
        self.assertEqual((2, 3), array1_2d.shape)

        for i in range(2):
            for j in range(3):
                array1_2d[i, j] = (i * 3 + j) * 2.0
                array2_2d[i, j] = (i * 3 + j) * 3.0

        # SIMD ops must tolerate the unaligned row stride and still yield exact math.  # noqa: E501
        result_add = array1_2d.add_simd(array2_2d)
        result_sub = array1_2d.sub_simd(array2_2d)
        result_mul = array1_2d.mul_simd(array2_2d)

        for i in range(2):
            for j in range(3):
                value = i * 3 + j
                self.assertAlmostEqual(value * 5.0, result_add[i, j])
                self.assertAlmostEqual(value * -1.0, result_sub[i, j])
                self.assertAlmostEqual(value * value * 6.0, result_mul[i, j])

        # Repeat with 3D data that the innermost dimension is unaligned.
        array1_3d = solvcon.SimpleArrayFloat64((2, 2, 2), 32)
        array2_3d = solvcon.SimpleArrayFloat64((2, 2, 2), 32)

        self.assertEqual(32, array1_3d.alignment)
        self.assertEqual(32, array2_3d.alignment)

        for i in range(2):
            for j in range(2):
                for k in range(2):
                    array1_3d[i, j, k] = (i * 4 + j * 2 + k) * 2.0
                    array2_3d[i, j, k] = (i * 4 + j * 2 + k) * 3.0

        result_add_3d = array1_3d.add_simd(array2_3d)
        result_sub_3d = array1_3d.sub_simd(array2_3d)
        result_mul_3d = array1_3d.mul_simd(array2_3d)

        for i in range(2):
            for j in range(2):
                for k in range(2):
                    value = i * 4 + j * 2 + k
                    self.assertAlmostEqual(value * 5.0,
                                           result_add_3d[i, j, k])
                    self.assertAlmostEqual(value * -1.0,
                                           result_sub_3d[i, j, k])
                    self.assertAlmostEqual(value * value * 6.0,
                                           result_mul_3d[i, j, k])


class SimpleArrayCalculatorsTC(unittest.TestCase):

    FLOAT_DTYPES = ('float16', 'float32', 'float64')

    def test_float_dtypes(self):
        for dtype in self.FLOAT_DTYPES:
            with self.subTest(dtype=dtype):
                cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
                # Small values isolate API parity from dtype-specific overflow.
                data = np.array([[1, 2, 3, 4]], dtype=dtype)
                array = cls(array=data)

                np.testing.assert_array_equal(
                    array.add(array).ndarray, data + data)
                np.testing.assert_array_equal(
                    (array == array).ndarray, data == data)
                np.testing.assert_array_equal((array != 3).ndarray, data != 3)
                negative = cls(array=-data)
                np.testing.assert_array_equal(negative.abs().ndarray, data)
                self.assertEqual(array.min(), np.min(data))
                self.assertEqual(negative.max(), np.max(-data))
                self.assertEqual(array.sum(), np.sum(data))

                for name in ('mean', 'var', 'std', 'median'):
                    method = getattr(array, name)
                    self.assertEqual(method(), getattr(np, name)(data))
                    np.testing.assert_array_equal(
                        method(axis=1).ndarray,
                        getattr(np, name)(data, axis=1))

                strided = np.arange(1, 9, dtype=dtype)[::2]
                self.assertEqual(cls(array=strided).sum(), np.sum(strided))

                weight_data = np.array([[4, 3, 2, 1]], dtype=dtype)
                weight = cls(array=weight_data)
                self.assertEqual(
                    array.average(weight),
                    np.average(data, weights=weight_data))
                np.testing.assert_array_equal(
                    array.average(1, weight).ndarray,
                    np.average(data, axis=1, weights=weight_data[0]))

    def test_minmaxsum(self):
        sarr = solvcon.SimpleArrayFloat64(shape=(2, 4), value=10.0)

        self.assertEqual(sarr.sum(), 10.0 * 2 * 4)
        self.assertEqual(sarr.min(), 10.0)
        self.assertEqual(sarr.max(), 10.0)
        sarr.fill(1.0)
        self.assertEqual(sarr.sum(), 1.0 * 2 * 4)
        self.assertEqual(sarr.min(), 1.0)
        self.assertEqual(sarr.max(), 1.0)
        sarr[1, 0] = 9.2
        sarr[0, 3] = -2.3
        self.assertEqual(sarr.min(), -2.3)
        self.assertEqual(sarr.max(), 9.2)

    def test_sum_contiguous(self):
        # 1D contiguous: exercises the straight pointer loop in
        # sum_contiguous() with no shape/stride arithmetic involved.
        nparr = np.arange(1, 101, dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        self.assertEqual(sarr.sum(), np.sum(nparr))

        # Multi-dim C-contiguous: still a single dense block, so sum()
        # takes the contiguous path even though shape is multi-dim.
        nparr = np.arange(60, dtype='float64').reshape((3, 4, 5))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        self.assertEqual(sarr.sum(), np.sum(nparr))

        # Multi-dim F-contiguous: dense block but with column-major
        # strides; sum_contiguous() walks the buffer in F order, which
        # still hits every element exactly once.
        nparr = np.asfortranarray(
            np.arange(60, dtype='float64').reshape((3, 4, 5)))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        self.assertEqual(sarr.sum(), np.sum(nparr))

    def test_sum_non_contiguous(self):
        # Strided slice that fails both C- and F-contiguity checks, so
        # sum() must take the sum_strided path. Distinct integer values
        # mean any indexing bug shifts the result.
        nparr = np.arange(625, dtype='float64').reshape((5, 5, 5, 5))
        nparr = nparr[:3:2, 1:4:2, :3:3, 3:4:2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        self.assertEqual(sarr.sum(), np.sum(nparr))

    def test_sum_empty_non_contiguous(self):
        # Empty and non-contiguous: shape (3, 0, 4) with strides
        # (0, 1, 0) is neither C- nor F-contiguous, so sum() must
        # short-circuit on n == 0 instead of falling into the strided
        # path and reading from an empty buffer.
        sarr = solvcon.SimpleArrayFloat64(shape=(3, 4, 0), value=0.0)
        sarr = sarr.transpose(axis=[0, 2, 1])
        self.assertEqual(sarr.sum(), 0.0)

    def test_mean_empty_raises(self):
        sarr = solvcon.SimpleArrayFloat64(shape=(0, 3), value=0.0)
        with self.assertRaisesRegex(RuntimeError, "empty array"):
            sarr.mean()

    def test_abs(self):
        sarr = solvcon.SimpleArrayInt64(shape=(3, 2), value=-2)
        self.assertEqual(sarr.sum(), -2 * 3 * 2)
        sarr = sarr.abs()
        self.assertEqual(sarr.sum(), 2 * 3 * 2)

        # Taking absolute value of unsigned type simply copies the data.
        sarr = solvcon.SimpleArrayInt8(shape=(3, 2), value=2)
        self.assertEqual(sarr.sum(), 2 * 3 * 2)
        sarr = sarr.abs()
        self.assertEqual(sarr.sum(), 2 * 3 * 2)

        # Absolute value of Boolean is special.
        sarr = solvcon.SimpleArrayBool(shape=(3, 2), value=1)
        self.assertEqual(sarr.sum(), True)
        sarr = sarr.abs()
        self.assertEqual(sarr.sum(), True)

    def test_abs_strided(self):
        base = np.array([-1, -99, -2, -99, -3], dtype='float64')
        array = solvcon.SimpleArrayFloat64(array=base[::2])
        result = array.abs()
        self.assertEqual(result.tolist(), [1, 2, 3])

    def test_abs_ghost_multidimensional(self):
        source = np.array(
            [[-1, -99, -2], [-3, -99, -4]],
            dtype='float64')[:, ::2]
        array = solvcon.SimpleArrayFloat64(array=source)
        array.nghost = 1

        result = array.abs()

        self.assertEqual(source.tolist(), [[-1, -2], [-3, -4]])
        self.assertEqual(result.tolist(), [[1, 2], [3, 4]])
        self.assertEqual(result.nghost, 1)

    SCAN_DTYPES = (
        'int8', 'int16', 'int32', 'int64',
        'uint8', 'uint16', 'uint32', 'uint64',
        'float16', 'float32', 'float64', 'complex64', 'complex128',
    )

    def test_diff_every_dtype(self):
        rng = np.random.default_rng(20260811)

        for dtype in self.SCAN_DTYPES:
            cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
            ndata = dtype_sample(rng, dtype, 40)
            sarr = cls(array=ndata)
            sres = sarr.diff()

            self.assertIs(type(sres), cls)
            np.testing.assert_array_equal(sres.ndarray, np.diff(ndata),
                                          err_msg=dtype)

    def test_cumsum_every_dtype(self):
        rng = np.random.default_rng(20260811)

        for dtype in self.SCAN_DTYPES:
            cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
            ndata = dtype_sample(rng, dtype, 40)
            sarr = cls(array=ndata)
            sres = sarr.cumsum()

            self.assertIs(type(sres), cls)
            # numpy accumulates a narrow integer array in the platform
            # integer, so it is asked for the element type kept here.
            np.testing.assert_array_equal(sres.ndarray,
                                          np.cumsum(ndata, dtype=dtype),
                                          err_msg=dtype)

    def test_diff_length_edges(self):
        for data in ([], [3.0], [3.0, 5.0]):
            ndata = np.array(data, dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=ndata)
            np.testing.assert_array_equal(sarr.diff().ndarray,
                                          np.diff(ndata))

    def test_cumsum_length_edges(self):
        for data in ([], [3.0], [3.0, 5.0]):
            ndata = np.array(data, dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=ndata)
            np.testing.assert_array_equal(sarr.cumsum().ndarray,
                                          np.cumsum(ndata))

    def test_diff_unsigned_wraps(self):
        # A difference is taken in the element type, so a falling unsigned
        # signal wraps instead of going negative, as numpy wraps it. A
        # difference that must stay negative needs a signed receiver.
        ndata = np.array([5, 3, 9], dtype='uint64')
        sarr = solvcon.SimpleArrayUint64(array=ndata)
        self.assertEqual(sarr.diff().ndarray.tolist(), [2**64 - 2, 6])
        np.testing.assert_array_equal(sarr.diff().ndarray, np.diff(ndata))

    def test_diff_signed_wraps_at_the_boundary(self):
        # The difference of the two extremes does not fit the element type.
        # It is taken through the unsigned counterpart, where the wrap is
        # defined, instead of overflowing a signed integer, which C++ leaves
        # undefined.
        ndata = np.array([-2**63, 2**63 - 1], dtype='int64')
        sarr = solvcon.SimpleArrayInt64(array=ndata)
        self.assertEqual(sarr.diff().ndarray.tolist(), [-1])

    def test_cumsum_signed_wraps_at_the_boundary(self):
        ndata = np.array([2**63 - 1, 1], dtype='int64')
        sarr = solvcon.SimpleArrayInt64(array=ndata)
        self.assertEqual(sarr.cumsum().ndarray.tolist(),
                         [2**63 - 1, -2**63])

    def test_cumsum_unsigned_wraps(self):
        # The running total is accumulated in the element type and wraps
        # where it exceeds the type. numpy would promote a narrow integer
        # array to the platform integer and answer 300 here.
        ndata = np.array([200, 100], dtype='uint8')
        sarr = solvcon.SimpleArrayUint8(array=ndata)
        self.assertEqual(sarr.cumsum().ndarray.tolist(), [200, 44])
        np.testing.assert_array_equal(sarr.cumsum().ndarray,
                                      np.cumsum(ndata, dtype='uint8'))

    def test_diff_bool_raises(self):
        sarr = solvcon.SimpleArrayBool(
            array=np.array([False, True], dtype='bool'))

        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::diff\(\): "
            "boolean value doesn't support this operation"
        ):
            sarr.diff()

    def test_cumsum_bool_accumulates_with_or(self):
        # sum() on SimpleArrayBool accumulates with logical or, so the
        # running total answers whether any element up to here is true.
        # numpy would count the true elements instead.
        ndata = np.array([False, True, False, False], dtype='bool')
        sarr = solvcon.SimpleArrayBool(array=ndata)
        self.assertEqual(sarr.cumsum().ndarray.tolist(),
                         [False, True, True, True])

    def test_diff_cumsum_reject_multi_dimension(self):
        sarr = solvcon.SimpleArrayFloat64(
            array=np.arange(6, dtype='float64').reshape((2, 3)))

        for op in ('diff', 'cumsum'):
            with self.assertRaisesRegex(
                RuntimeError,
                r"SimpleArray::%s\(\): currently only support 1D "
                "array but the array is 2 dimension" % op
            ):
                getattr(sarr, op)()

    def test_diff_cumsum_strided(self):
        # A strided view is read in array order, so the result follows the
        # logical elements and not the buffer they sit in.
        ndata = np.arange(10, dtype='float64')[::3]
        sarr = solvcon.SimpleArrayFloat64(array=ndata)
        np.testing.assert_array_equal(sarr.diff().ndarray, np.diff(ndata))
        np.testing.assert_array_equal(sarr.cumsum().ndarray,
                                      np.cumsum(ndata))

    def test_diff_cumsum_ghost(self):
        # The ghost part is read too, as argsort() and searchsorted() read
        # it, so the result counts from the first ghost element.
        ndata = np.array([1.0, 2.0, 4.0, 8.0], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=ndata)
        sarr.nghost = 2
        self.assertEqual(sarr.diff().ndarray.tolist(), [1.0, 2.0, 4.0])
        self.assertEqual(sarr.cumsum().ndarray.tolist(),
                         [1.0, 3.0, 7.0, 15.0])

    def test_cumsum_of_diff_rebuilds_the_signal(self):
        # The two are inverse, which is what lets a time-series kernel
        # difference a signal and integrate it back.
        ndata = np.array([1.5, 2.5, 2.0, 7.0], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=ndata)
        rebuilt = sarr.diff().cumsum().add(ndata[0])
        np.testing.assert_array_equal(rebuilt.ndarray, ndata[1:])

    def test_median(self):
        nparr = np.arange(24, dtype='float64')
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr)
        smed = sarr.median()
        self.assertEqual(npmed, smed)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr)
        smed = sarr.median()
        self.assertEqual(npmed, smed)

        nparr = np.arange(81, dtype='float64').reshape((3, 3, 3, 3))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr)
        smed = sarr.median()
        self.assertEqual(npmed, smed)

        nparr = np.arange(24, dtype='complex128').reshape((2, 3, 4))
        npimg = nparr.copy()
        np.random.shuffle(nparr)
        np.random.shuffle(npimg)
        nparr = nparr + 1j * npimg
        sarr = solvcon.SimpleArrayComplex128(array=nparr)
        npmed = np.median(nparr)
        smed = sarr.median()
        self.assertEqual(npmed.real, smed.real)
        self.assertEqual(npmed.imag, smed.imag)

        # Reference: https://github.com/numpy/numpy/issues/12943
        nparr = np.array([1 + 10j, 2 + 1j, 3 + 0j, 0 + 3j], dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=nparr)
        npmed = np.median(nparr)
        smed = sarr.median()
        self.assertEqual(npmed.real, smed.real)
        self.assertEqual(npmed.imag, smed.imag)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        nparr = nparr[::2, ::2, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.median(nparr)
        savg = sarr.median()
        self.assertEqual(npavg, savg)

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        self.assertEqual(np.median(nparr), sarr.median())

    def test_median_with_axis(self):
        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=0)
        smed = sarr.median(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=1)
        smed = sarr.median(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=2)
        smed = sarr.median(axis=2)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=(0, 1))
        smed = sarr.median(axis=[0, 1])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=(1, 2))
        smed = sarr.median(axis=[1, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.median(nparr, axis=(0, 2))
        smed = sarr.median(axis=[0, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npmed = np.median(nparr, axis=1)
        smed = sarr.median(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npmed = np.median(nparr, axis=0)
        smed = sarr.median(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

    def test_median_freq(self):
        bool_data_odd = np.array([True, False, True, False, True], dtype=bool)
        sarr_bool_odd = solvcon.SimpleArrayBool(array=bool_data_odd)
        expected_bool_odd = np.median(bool_data_odd)
        result_bool_odd = sarr_bool_odd.median()
        self.assertEqual(bool(expected_bool_odd), bool(result_bool_odd))

        bool_data_even = np.array([True, False, True, False], dtype=bool)
        sarr_bool_even = solvcon.SimpleArrayBool(array=bool_data_even)
        expected_bool_even = np.median(bool_data_even)
        result_bool_even = sarr_bool_even.median()
        self.assertEqual(bool(expected_bool_even), bool(result_bool_even))

        bool_data_all_true = np.array([True, True, True], dtype=bool)
        sarr_bool_all_true = solvcon.SimpleArrayBool(array=bool_data_all_true)
        expected_bool_all_true = np.median(bool_data_all_true)
        result_bool_all_true = sarr_bool_all_true.median()
        self.assertEqual(bool(expected_bool_all_true),
                         bool(result_bool_all_true))

        bool_data_all_false = np.array([False, False, False, False],
                                       dtype=bool)
        sarr_bool_all_false = solvcon.SimpleArrayBool(
            array=bool_data_all_false)
        expected_bool_all_false = np.median(bool_data_all_false)
        result_bool_all_false = sarr_bool_all_false.median()
        self.assertEqual(bool(expected_bool_all_false),
                         bool(result_bool_all_false))

        uint8_data_odd = np.array([10, 5, 20, 15, 25], dtype=np.uint8)
        sarr_uint8_odd = solvcon.SimpleArrayUint8(array=uint8_data_odd)
        expected_uint8_odd = np.median(uint8_data_odd)
        result_uint8_odd = sarr_uint8_odd.median()
        self.assertEqual(int(expected_uint8_odd), int(result_uint8_odd))

        uint8_data_even = np.array([10, 5, 20, 15], dtype=np.uint8)
        sarr_uint8_even = solvcon.SimpleArrayUint8(array=uint8_data_even)
        expected_uint8_even = np.median(uint8_data_even)
        result_uint8_even = sarr_uint8_even.median()
        self.assertEqual(int(expected_uint8_even), int(result_uint8_even))

        uint8_data_dup_odd = np.array([0, 0, 0, 0, 0], dtype=np.uint8)
        sarr_uint8_dup_odd = solvcon.SimpleArrayUint8(
            array=uint8_data_dup_odd)
        expected_uint8_dup_odd = np.median(uint8_data_dup_odd)
        result_uint8_dup_odd = sarr_uint8_dup_odd.median()
        self.assertEqual(int(expected_uint8_dup_odd),
                         int(result_uint8_dup_odd))

        uint8_data_dup_even = np.array([255, 255, 255, 255], dtype=np.uint8)
        sarr_uint8_dup_even = solvcon.SimpleArrayUint8(
            array=uint8_data_dup_even)
        expected_uint8_dup_even = np.median(uint8_data_dup_even)
        result_uint8_dup_even = sarr_uint8_dup_even.median()
        self.assertEqual(int(expected_uint8_dup_even),
                         int(result_uint8_dup_even))

        int8_data_odd_pos = np.array([10, 5, 20, 15, 25], dtype=np.int8)
        sarr_int8_odd_pos = solvcon.SimpleArrayInt8(array=int8_data_odd_pos)
        expected_int8_odd_pos = np.median(int8_data_odd_pos)
        result_int8_odd_pos = sarr_int8_odd_pos.median()
        self.assertEqual(int(expected_int8_odd_pos),
                         int(result_int8_odd_pos))

        int8_data_even_pos = np.array([10, 5, 20, 15], dtype=np.int8)
        sarr_int8_even_pos = solvcon.SimpleArrayInt8(array=int8_data_even_pos)
        expected_int8_even_pos = np.median(int8_data_even_pos)
        result_int8_even_pos = sarr_int8_even_pos.median()
        self.assertEqual(int(expected_int8_even_pos),
                         int(result_int8_even_pos))

        int8_data_odd_neg = np.array([-10, -5, -20, -15, -25], dtype=np.int8)
        sarr_int8_odd_neg = solvcon.SimpleArrayInt8(array=int8_data_odd_neg)
        expected_int8_odd_neg = np.median(int8_data_odd_neg)
        result_int8_odd_neg = sarr_int8_odd_neg.median()
        self.assertEqual(int(expected_int8_odd_neg),
                         int(result_int8_odd_neg))

        int8_data_even_neg = np.array([-10, -5, -20, -15], dtype=np.int8)
        sarr_int8_even_neg = solvcon.SimpleArrayInt8(array=int8_data_even_neg)
        expected_int8_even_neg = np.median(int8_data_even_neg)
        result_int8_even_neg = sarr_int8_even_neg.median()
        self.assertEqual(int(expected_int8_even_neg),
                         int(result_int8_even_neg))

        int8_data_edge = np.array([-128, -128, -128, -128], dtype=np.int8)
        sarr_int8_edge = solvcon.SimpleArrayInt8(array=int8_data_edge)
        expected_int8_edge = np.median(int8_data_edge)
        result_int8_edge = sarr_int8_edge.median()
        self.assertEqual(int(expected_int8_edge), int(result_int8_edge))

        int8_data_dup_even = np.array([127, 127, 127, 127], dtype=np.int8)
        sarr_int8_dup_even = solvcon.SimpleArrayInt8(array=int8_data_dup_even)
        expected_int8_dup_even = np.median(int8_data_dup_even)
        result_int8_dup_even = sarr_int8_dup_even.median()
        self.assertEqual(int(expected_int8_dup_even),
                         int(result_int8_dup_even))

    def test_average(self):
        nparr = np.arange(24, dtype='float64')
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.average(nparr)
        savg = sarr.average()
        self.assertEqual(npavg, savg)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.average(nparr)
        savg = sarr.average()
        self.assertEqual(npavg, savg)

        nparr = np.arange(81, dtype='float64').reshape((3, 3, 3, 3))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.average(nparr)
        savg = sarr.average()
        self.assertEqual(npavg, savg)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        nparr = nparr[::2, ::2, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.average(nparr)
        savg = sarr.average()
        self.assertEqual(npavg, savg)

        nparr = np.array([1, 2, 3, 4, 5], dtype='float64')
        weights = np.array([0.1, 0.2, 0.3, 0.2, 0.2], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npavg = np.average(nparr, weights=weights)
        savg = sarr.average(weight=sweights)
        self.assertEqual(npavg, savg)

        nparr = np.arange(6, dtype='float64').reshape((2, 3))
        weights = np.array([0.5, 0.3, 0.2], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npavg = np.average(nparr, weights=weights, axis=1)
        savg = sarr.average(axis=1, weight=sweights)
        savg = savg.ndarray
        self.assertTrue(np.allclose(npavg, savg))

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        weights = np.array([0.25, 0.25, 0.25, 0.25], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npavg = np.average(nparr, weights=weights, axis=2)
        savg = sarr.average(axis=2, weight=sweights)
        savg = savg.ndarray
        self.assertTrue(np.allclose(npavg, savg))

        nparr = np.arange(12, dtype='float64').reshape((3, 4))
        weights = np.array([0.5, 0.3, 0.2], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npavg = np.average(nparr, weights=weights, axis=0)
        savg = sarr.average(axis=0, weight=sweights)
        savg = savg.ndarray
        self.assertTrue(np.allclose(npavg, savg))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npavg = np.average(nparr)
        savg = sarr.average()
        self.assertEqual(npavg, savg)

        weights = np.arange(1, 4 * 3 * 2 + 1, dtype='float64')
        weights = weights.reshape((4, 3, 2))
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        sweights.nghost = 1
        npavg = np.average(nparr, weights=weights)
        savg = sarr.average(weight=sweights)
        self.assertEqual(npavg, savg)

    def test_average_weight_ranks(self):
        for rank in range(1, 6):
            nparr = np.arange(1, 2 ** rank + 1, dtype='float64')
            nparr = nparr.reshape((2,) * rank)
            sarr = solvcon.SimpleArrayFloat64(array=nparr)
            for weight_rank in range(1, 6):
                with self.subTest(rank=rank, weight_rank=weight_rank):
                    weights = np.arange(2 ** weight_rank, 0, -1,
                                        dtype='float64')
                    weights = weights.reshape((2,) * weight_rank)
                    sweights = solvcon.SimpleArrayFloat64(array=weights)
                    if rank == weight_rank:
                        self.assertAlmostEqual(
                            np.average(nparr, weights=weights),
                            sarr.average(weight=sweights))
                    else:
                        with self.assertRaisesRegex(
                                RuntimeError,
                                r'SimpleArray::average\(\): weight shape '
                                r'does not match array shape'):
                            sarr.average(weight=sweights)

    def test_average_weight_shape_mismatch(self):
        shapes = (
            ((2,), (3,)),
            ((2, 3), (3, 2)),
            ((2, 3, 4), (2, 4, 3)),
            ((2, 3, 4, 5), (2, 3, 5, 4)),
            ((2, 3, 4, 5, 6), (2, 3, 4, 6, 5)),
        )
        for shape, weight_shape in shapes:
            with self.subTest(shape=shape, weight_shape=weight_shape):
                nparr = np.ones(shape, dtype='float64')
                sarr = solvcon.SimpleArrayFloat64(array=nparr)
                weights = np.ones(weight_shape, dtype='float64')
                sweights = solvcon.SimpleArrayFloat64(array=weights)
                with self.assertRaisesRegex(
                        RuntimeError,
                        r'SimpleArray::average\(\): weight shape does not '
                        r'match array shape'):
                    sarr.average(weight=sweights)

    def test_average_with_axis(self):
        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=0)
        smed = sarr.average(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=1)
        smed = sarr.average(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=2)
        smed = sarr.average(axis=2)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=(0, 1))
        smed = sarr.average(axis=[0, 1])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=(1, 2))
        smed = sarr.average(axis=[1, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.average(nparr, axis=(0, 2))
        smed = sarr.average(axis=[0, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        weights = np.array([0.1, 0.2, 0.3, 0.2, 0.2], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npmed = np.average(nparr, weights=weights, axis=1)
        smed = sarr.average(axis=1, weight=sweights)
        smed = smed.ndarray
        self.assertTrue(np.allclose(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        weights = np.array([
            [0.2, 0.25, 0.25, 0.25, 0.25, 0.25],
            [0.25, 0.2, 0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.2, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.2, 0.25, 0.25]
        ], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npmed = np.average(nparr, weights=weights, axis=(0, 2))
        smed = sarr.average(axis=[0, 2], weight=sweights)
        smed = smed.ndarray
        self.assertTrue(np.allclose(npmed, smed))

        nparr = np.arange(60, dtype='float64').reshape((3, 4, 5))
        weights_axis0 = np.array([0.4, 0.3, 0.3], dtype='float64')
        weights_axis2 = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights_axis0 = solvcon.SimpleArrayFloat64(array=weights_axis0)
        sweights_axis2 = solvcon.SimpleArrayFloat64(array=weights_axis2)

        npmed = np.average(nparr, weights=weights_axis0, axis=0)
        smed = sarr.average(axis=0, weight=sweights_axis0)
        smed = smed.ndarray
        self.assertTrue(np.allclose(npmed, smed))

        npmed = np.average(nparr, weights=weights_axis2, axis=2)
        smed = sarr.average(axis=2, weight=sweights_axis2)
        smed = smed.ndarray
        self.assertTrue(np.allclose(npmed, smed))

        nparr = np.array([[1, 2], [3, 4]], dtype='float64')
        weights = np.array([0.6, 0.4], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npmed = np.average(nparr, weights=weights, axis=1)
        smed = sarr.average(axis=1, weight=sweights)
        smed = smed.ndarray
        self.assertTrue(np.allclose(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npavg = np.average(nparr, axis=0)
        savg = sarr.average(axis=0)
        savg = savg.ndarray
        self.assertTrue(np.array_equal(npavg, savg))

        weights = np.array([0.5, 0.3, 0.2], dtype='float64')
        sweights = solvcon.SimpleArrayFloat64(array=weights)
        npavg = np.average(nparr, weights=weights, axis=1)
        savg = sarr.average(axis=1, weight=sweights)
        savg = savg.ndarray
        self.assertTrue(np.allclose(npavg, savg))

    def test_mean(self):
        nparr = np.arange(24, dtype='float64')
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.mean(nparr)
        savg = sarr.mean()
        self.assertEqual(npavg, savg)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmean = np.mean(nparr)
        smean = sarr.mean()
        self.assertEqual(npmean, smean)

        nparr = np.arange(81, dtype='float64').reshape((3, 3, 3, 3))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmean = np.mean(nparr)
        smean = sarr.mean()
        self.assertEqual(npmean, smean)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        nparr = nparr[::2, ::2, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmean = np.mean(nparr)
        smean = sarr.mean()
        self.assertEqual(npmean, smean)

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        self.assertEqual(np.mean(nparr), sarr.mean())

    def test_mean_with_axis(self):
        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=0)
        smed = sarr.mean(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=1)
        smed = sarr.mean(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=2)
        smed = sarr.mean(axis=2)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=(0, 1))
        smed = sarr.mean(axis=[0, 1])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=(1, 2))
        smed = sarr.mean(axis=[1, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.mean(nparr, axis=(0, 2))
        smed = sarr.mean(axis=[0, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npmean = np.mean(nparr, axis=0)
        smean = sarr.mean(axis=0)
        smean = smean.ndarray
        self.assertTrue(np.array_equal(npmean, smean))

    def test_var(self):
        nparr = np.arange(24, dtype='float64')
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.var(nparr)
        savg = sarr.var()
        self.assertEqual(npavg, savg)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npvar = np.var(nparr)
        svar = sarr.var()
        self.assertEqual(npvar, svar)

        nparr = np.arange(24, dtype='complex128').reshape((2, 3, 4))
        npimg = nparr.copy()
        np.random.shuffle(nparr)
        np.random.shuffle(npimg)
        nparr = npimg + 1j * npimg
        sarr = solvcon.SimpleArrayComplex128(array=nparr)
        npvar = np.var(nparr)
        svar = sarr.var()
        self.assertEqual(npvar, svar)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        nparr = nparr[::2, ::2, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npvar = np.var(nparr)
        svar = sarr.var()
        self.assertEqual(npvar, svar)

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        self.assertEqual(np.var(nparr), sarr.var())

    def test_var_with_axis(self):
        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=0)
        smed = sarr.var(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=1)
        smed = sarr.var(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=2)
        smed = sarr.var(axis=2)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=(0, 1))
        smed = sarr.var(axis=[0, 1])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=(1, 2))
        smed = sarr.var(axis=[1, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.var(nparr, axis=(0, 2))
        smed = sarr.var(axis=[0, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npvar = np.var(nparr, axis=1)
        svar = sarr.var(axis=1)
        svar = svar.ndarray
        self.assertTrue(np.allclose(npvar, svar))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npvar = np.var(nparr, axis=0)
        svar = sarr.var(axis=0)
        svar = svar.ndarray
        self.assertTrue(np.allclose(npvar, svar))

    def test_std(self):
        nparr = np.arange(24, dtype='float64')
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npavg = np.std(nparr)
        savg = sarr.std()
        self.assertEqual(npavg, savg)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        np.random.shuffle(nparr)
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npstd = np.std(nparr)
        sstd = sarr.std()
        self.assertEqual(npstd, sstd)

        nparr = np.arange(24, dtype='complex128').reshape((2, 3, 4))
        npimg = nparr.copy()
        np.random.shuffle(nparr)
        np.random.shuffle(npimg)
        nparr = npimg + 1j * npimg
        sarr = solvcon.SimpleArrayComplex128(array=nparr)
        npstd = np.std(nparr)
        sstd = sarr.std()
        self.assertEqual(npstd, sstd)

        nparr = np.arange(24, dtype='float64').reshape((2, 3, 4))
        nparr = nparr[::2, ::2, ::2]
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npstd = np.std(nparr)
        sstd = sarr.std()
        self.assertEqual(npstd, sstd)

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        self.assertEqual(np.std(nparr), sarr.std())

    def test_std_population_is_the_default(self):
        # ddof=0 divides by N, so a single sample has a spread of 0.
        nparr = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0],
                         dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        self.assertEqual(sarr.std(ddof=0), 2.0)
        self.assertEqual(sarr.std(), np.std(nparr, ddof=0))
        self.assertEqual(sarr.std(ddof=1), np.std(nparr, ddof=1))
        self.assertEqual(solvcon.SimpleArrayFloat64(array=nparr[:1]).std(),
                         0.0)

    def test_std_with_axis(self):
        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=0)
        smed = sarr.std(axis=0)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=1)
        smed = sarr.std(axis=1)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=2)
        smed = sarr.std(axis=2)
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=(0, 1))
        smed = sarr.std(axis=[0, 1])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=(1, 2))
        smed = sarr.std(axis=[1, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(120, dtype='float64').reshape((4, 5, 6))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        npmed = np.std(nparr, axis=(0, 2))
        smed = sarr.std(axis=[0, 2])
        smed = smed.ndarray
        self.assertTrue(np.array_equal(npmed, smed))

        nparr = np.arange(4 * 3 * 2, dtype='float64').reshape((4, 3, 2))
        sarr = solvcon.SimpleArrayFloat64(array=nparr)
        sarr.nghost = 1
        npstd = np.std(nparr, axis=0)
        sstd = sarr.std(axis=0)
        sstd = sstd.ndarray
        self.assertTrue(np.allclose(npstd, sstd))

    def type_convertor(self, dtype):
        return {
            'int8': solvcon.SimpleArrayInt8,
            'int16': solvcon.SimpleArrayInt16,
            'int32': solvcon.SimpleArrayInt32,
            'int64': solvcon.SimpleArrayInt64,
            'uint8': solvcon.SimpleArrayUint8,
            'uint16': solvcon.SimpleArrayUint16,
            'uint32': solvcon.SimpleArrayUint32,
            'uint64': solvcon.SimpleArrayUint64,
            'float32': solvcon.SimpleArrayFloat32,
            'float64': solvcon.SimpleArrayFloat64,
        }[dtype]

    def test_binary_arithmetic_shape_mismatch(self):
        operations = (
            'add', 'sub', 'mul', 'div',
            'iadd', 'isub', 'imul', 'idiv',
            'add_simd', 'sub_simd', 'mul_simd', 'div_simd',
            'iadd_simd', 'isub_simd', 'imul_simd', 'idiv_simd',
        )

        for other_shape in ((3, 2), (2, 2)):
            other_shape_text = ", ".join(str(dim) for dim in other_shape)
            for operation in operations:
                with self.subTest(
                        operation=operation, other_shape=other_shape):
                    lhs = solvcon.SimpleArrayFloat64((2, 3), value=1)
                    rhs = solvcon.SimpleArrayFloat64(other_shape, value=2)
                    expected = lhs.ndarray.copy()
                    message = (
                        rf"SimpleArray::{operation}\(\): shape mismatch: "
                        rf"this=\(2, 3\) other=\({other_shape_text}\)"
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        getattr(lhs, operation)(rhs)
                    np.testing.assert_array_equal(expected, lhs.ndarray)

    def test_inplace_arithmetic_returns_self(self):
        # In-place methods must return the same Python object as the
        # receiver (not a copy) so that calls can be chained fluently.
        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        sarr2 = solvcon.SimpleArrayFloat64((3,), value=2)
        self.assertIs(sarr1.iadd(sarr2), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        sarr2 = solvcon.SimpleArrayFloat64((3,), value=2)
        self.assertIs(sarr1.isub(sarr2), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        sarr2 = solvcon.SimpleArrayFloat64((3,), value=2)
        self.assertIs(sarr1.imul(sarr2), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        sarr2 = solvcon.SimpleArrayFloat64((3,), value=2)
        self.assertIs(sarr1.idiv(sarr2), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        self.assertIs(sarr1.iadd(2.0), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        self.assertIs(sarr1.isub(2.0), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        self.assertIs(sarr1.imul(2.0), sarr1)

        sarr1 = solvcon.SimpleArrayFloat64((3,), value=4)
        self.assertIs(sarr1.idiv(2.0), sarr1)

    def test_inplace_arithmetic_fluent_chaining(self):
        # Chaining relies on each in-place call returning self, so the
        # chained result must equal applying the operations sequentially.
        narr1 = np.array([8.0, 12.0, 16.0], dtype='float64')
        narr2 = np.array([2.0, 3.0, 4.0], dtype='float64')
        sarr1 = solvcon.SimpleArrayFloat64(array=narr1.copy())
        sarr2 = solvcon.SimpleArrayFloat64(array=narr2.copy())

        chained = sarr1.iadd(sarr2).isub(sarr2).imul(sarr2).idiv(sarr2)

        expected = narr1.copy()
        expected = expected + narr2
        expected = expected - narr2
        expected = expected * narr2
        expected = expected / narr2

        self.assertIs(chained, sarr1)
        np.testing.assert_array_equal(sarr1.ndarray, expected)

        sarr3 = solvcon.SimpleArrayFloat64(array=narr1.copy())
        chained_scalar = sarr3.iadd(1.0).imul(2.0).isub(3.0)
        expected_scalar = ((narr1.copy() + 1.0) * 2.0) - 3.0
        self.assertIs(chained_scalar, sarr3)
        np.testing.assert_array_equal(sarr3.ndarray, expected_scalar)

    def test_add(self):
        # test integer
        def _check_add_type(type):
            arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            arr2 = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
            res = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
            narr1 = np.array(arr1, dtype=type)
            narr2 = np.array(arr2, dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.add(narr1, narr2)
            sres = sarr1.add(sarr2)
            simdres = sarr1.add_simd(sarr2)
            sarr1.iadd(sarr2)
            for i in range(len(res)):
                self.assertEqual(sres[i], res[i])
                self.assertEqual(sarr1[i], res[i])
                self.assertEqual(simdres[i], res[i])
                self.assertEqual(sres[i], nres[i])

        _check_add_type('int8')
        _check_add_type('int16')
        _check_add_type('int32')
        _check_add_type('int64')
        _check_add_type('uint8')
        _check_add_type('uint16')
        _check_add_type('uint32')
        _check_add_type('uint64')
        _check_add_type('float32')
        _check_add_type('float64')

        # test boolean
        arr1 = [True, True, True, False, False, False]
        arr2 = [True, False, True, False, True, False]
        res = [True, True, True, False, True, False]
        narr1 = np.array(arr1, dtype='bool')
        narr2 = np.array(arr2, dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        nres = np.add(narr1, narr2)
        sres = sarr1.add(sarr2)
        sarr1.iadd(sarr2)
        for i in range(len(res)):
            self.assertEqual(sres[i], res[i])
            self.assertEqual(sarr1[i], res[i])
            self.assertEqual(sres[i], nres[i])

    def test_add_1d(self):
        def _check_add_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.add(narr1, narr2)
            sres = sarr1.add(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.iadd(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_add_1d_type('int8')
        _check_add_1d_type('int16')
        _check_add_1d_type('int32')
        _check_add_1d_type('int64')
        _check_add_1d_type('uint8')
        _check_add_1d_type('uint16')
        _check_add_1d_type('uint32')
        _check_add_1d_type('uint64')
        _check_add_1d_type('float32')
        _check_add_1d_type('float64')

        # bool
        narr1 = np.array([True, True, False, False, True, False, True, False],
                         dtype='bool')
        narr2 = np.array([True, False, True, False, True, False, True, False],
                         dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        nres = np.add(narr1, narr2)
        sres = sarr1.add(sarr2)
        for i in range(len(narr1)):
            self.assertEqual(sres[i], nres[i])
        sarr1.iadd(sarr2)
        for i in range(len(narr1)):
            self.assertEqual(sarr1[i], nres[i])

    def test_add_2d(self):
        def _check_add_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[2, 2, 2, 2],
                              [3, 3, 3, 3],
                              [4, 4, 4, 4]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.add(narr1, narr2)
            sres = sarr1.add(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.iadd(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_add_2d_type('int8')
        _check_add_2d_type('int16')
        _check_add_2d_type('int32')
        _check_add_2d_type('int64')
        _check_add_2d_type('uint8')
        _check_add_2d_type('uint16')
        _check_add_2d_type('uint32')
        _check_add_2d_type('uint64')
        _check_add_2d_type('float32')
        _check_add_2d_type('float64')

        # bool
        narr1 = np.array([[True, False, True, False],
                          [False, True, False, True],
                          [True, True, False, False]], dtype='bool')
        narr2 = np.array([[True, True, False, False],
                          [False, False, True, True],
                          [True, False, True, False]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        nres = np.add(narr1, narr2)
        sres = sarr1.add(sarr2)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                self.assertEqual(sres[i, j], nres[i, j])
        sarr1.iadd(sarr2)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                self.assertEqual(sarr1[i, j], nres[i, j])

    def test_add_3d(self):
        def _check_add_3d_type(type):
            narr1 = np.array([[[1, 2],
                               [3, 4]],
                              [[5, 6],
                               [7, 8]]], dtype=type)
            narr2 = np.array([[[2, 2],
                               [2, 2]],
                              [[3, 3],
                               [3, 3]]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.add(narr1, narr2)
            sres = sarr1.add(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.iadd(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_add_3d_type('int8')
        _check_add_3d_type('int16')
        _check_add_3d_type('int32')
        _check_add_3d_type('int64')
        _check_add_3d_type('uint8')
        _check_add_3d_type('uint16')
        _check_add_3d_type('uint32')
        _check_add_3d_type('uint64')
        _check_add_3d_type('float32')
        _check_add_3d_type('float64')

        # bool
        narr1 = np.array([[[True, False],
                           [False, True]],
                          [[True, True],
                           [False, False]]], dtype='bool')
        narr2 = np.array([[[False, True],
                           [True, False]],
                          [[True, False],
                           [True, False]]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        nres = np.add(narr1, narr2)
        sres = sarr1.add(sarr2)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                for k in range(narr1.shape[2]):
                    self.assertEqual(sres[i, j, k], nres[i, j, k])
        sarr1.iadd(sarr2)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                for k in range(narr1.shape[2]):
                    self.assertEqual(sarr1[i, j, k], nres[i, j, k])

    def test_add_scalar_1d(self):
        def _check_add_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.add(narr1, scalar)
            sres = sarr1.add(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.iadd(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_add_scalar_1d_type('int8')
        _check_add_scalar_1d_type('int16')
        _check_add_scalar_1d_type('int32')
        _check_add_scalar_1d_type('int64')
        _check_add_scalar_1d_type('uint8')
        _check_add_scalar_1d_type('uint16')
        _check_add_scalar_1d_type('uint32')
        _check_add_scalar_1d_type('uint64')
        _check_add_scalar_1d_type('float32')
        _check_add_scalar_1d_type('float64')

        # bool
        narr1 = np.array([True, False, True, False, True, False, True, False],
                         dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        nres = np.add(narr1, scalar)
        sres = sarr1.add(scalar)
        for i in range(len(narr1)):
            self.assertEqual(sres[i], nres[i])
        sarr1.iadd(scalar)
        for i in range(len(narr1)):
            self.assertEqual(sarr1[i], nres[i])

    def test_add_scalar_2d(self):
        def _check_add_scalar_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.add(narr1, scalar)
            sres = sarr1.add(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.iadd(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_add_scalar_2d_type('int8')
        _check_add_scalar_2d_type('int16')
        _check_add_scalar_2d_type('int32')
        _check_add_scalar_2d_type('int64')
        _check_add_scalar_2d_type('uint8')
        _check_add_scalar_2d_type('uint16')
        _check_add_scalar_2d_type('uint32')
        _check_add_scalar_2d_type('uint64')
        _check_add_scalar_2d_type('float32')
        _check_add_scalar_2d_type('float64')

        # bool
        narr1 = np.array([[True, False, True, False],
                          [False, True, False, True],
                          [True, True, False, False]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        nres = np.add(narr1, scalar)
        sres = sarr1.add(scalar)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                self.assertEqual(sres[i, j], nres[i, j])
        sarr1.iadd(scalar)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                self.assertEqual(sarr1[i, j], nres[i, j])

    def test_add_scalar_3d(self):
        def _check_add_scalar_3d_type(type):
            narr1 = np.array([[[1, 2],
                               [3, 4]],
                              [[5, 6],
                               [7, 8]]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.add(narr1, scalar)
            sres = sarr1.add(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.iadd(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_add_scalar_3d_type('int8')
        _check_add_scalar_3d_type('int16')
        _check_add_scalar_3d_type('int32')
        _check_add_scalar_3d_type('int64')
        _check_add_scalar_3d_type('uint8')
        _check_add_scalar_3d_type('uint16')
        _check_add_scalar_3d_type('uint32')
        _check_add_scalar_3d_type('uint64')
        _check_add_scalar_3d_type('float32')
        _check_add_scalar_3d_type('float64')

        # bool
        narr1 = np.array([[[True, False],
                           [False, True]],
                          [[True, True],
                           [False, False]]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        nres = np.add(narr1, scalar)
        sres = sarr1.add(scalar)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                for k in range(narr1.shape[2]):
                    self.assertEqual(sres[i, j, k], nres[i, j, k])
        sarr1.iadd(scalar)
        for i in range(narr1.shape[0]):
            for j in range(narr1.shape[1]):
                for k in range(narr1.shape[2]):
                    self.assertEqual(sarr1[i, j, k], nres[i, j, k])

    def test_sub(self):
        # test integer
        def _check_sub_type(type):
            arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            arr2 = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
            narr1 = np.array(arr1, dtype=type)
            narr2 = np.array(arr2, dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.subtract(narr2, narr1)
            sres = sarr2.sub(sarr1)
            simdres = sarr2.sub_simd(sarr1)
            sarr2.isub(sarr1)
            for i in range(len(arr1)):
                self.assertEqual(sres[i], arr1[i])
                self.assertEqual(sarr2[i], arr1[i])
                self.assertEqual(simdres[i], arr1[i])
                self.assertEqual(sres[i], nres[i])

        _check_sub_type('int8')
        _check_sub_type('int16')
        _check_sub_type('int32')
        _check_sub_type('int64')
        _check_sub_type('uint8')
        _check_sub_type('uint16')
        _check_sub_type('uint32')
        _check_sub_type('uint64')
        _check_sub_type('float32')
        _check_sub_type('float64')

        # test boolean
        arr1 = [True, True, True, False, False, False]
        arr2 = [True, False, True, False, True, False]
        narr1 = np.array(arr1, dtype='bool')
        narr2 = np.array(arr2, dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr2.sub(sarr1)

        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr2.isub(sarr1)

    def test_sub_1d(self):
        def _check_sub_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.subtract(narr1, narr2)
            sres = sarr1.sub(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.isub(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_sub_1d_type('int8')
        _check_sub_1d_type('int16')
        _check_sub_1d_type('int32')
        _check_sub_1d_type('int64')
        _check_sub_1d_type('uint8')
        _check_sub_1d_type('uint16')
        _check_sub_1d_type('uint32')
        _check_sub_1d_type('uint64')
        _check_sub_1d_type('float32')
        _check_sub_1d_type('float64')

        # bool
        narr1 = np.array([True, True, False, False, True, False, True, False],
                         dtype='bool')
        narr2 = np.array([True, False, True, False, True, False, True, False],
                         dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(sarr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(sarr2)

    def test_sub_2d(self):
        def _check_sub_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[2, 2, 2, 2],
                              [3, 3, 3, 3],
                              [4, 4, 4, 4]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.subtract(narr1, narr2)
            sres = sarr1.sub(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.isub(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_sub_2d_type('int8')
        _check_sub_2d_type('int16')
        _check_sub_2d_type('int32')
        _check_sub_2d_type('int64')
        _check_sub_2d_type('uint8')
        _check_sub_2d_type('uint16')
        _check_sub_2d_type('uint32')
        _check_sub_2d_type('uint64')
        _check_sub_2d_type('float32')
        _check_sub_2d_type('float64')

        # bool
        narr1 = np.array([[True, False, True, False],
                          [False, True, False, True],
                          [True, True, False, False]], dtype='bool')
        narr2 = np.array([[True, True, False, False],
                          [False, False, True, True],
                          [True, False, True, False]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(sarr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(sarr2)

    def test_sub_3d(self):
        def _check_sub_3d_type(type):
            narr1 = np.array([[[1, 2],
                               [3, 4]],
                              [[5, 6],
                               [7, 8]]], dtype=type)
            narr2 = np.array([[[2, 2],
                               [2, 2]],
                              [[3, 3],
                               [3, 3]]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.subtract(narr1, narr2)
            sres = sarr1.sub(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.isub(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_sub_3d_type('int8')
        _check_sub_3d_type('int16')
        _check_sub_3d_type('int32')
        _check_sub_3d_type('int64')
        _check_sub_3d_type('uint8')
        _check_sub_3d_type('uint16')
        _check_sub_3d_type('uint32')
        _check_sub_3d_type('uint64')
        _check_sub_3d_type('float32')
        _check_sub_3d_type('float64')

        # bool
        narr1 = np.array([[[True, False],
                           [False, True]],
                          [[True, True],
                           [False, False]]], dtype='bool')
        narr2 = np.array([[[False, True],
                           [True, False]],
                          [[True, False],
                           [True, False]]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(sarr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(sarr2)

    def test_sub_scalar_1d(self):
        def _check_sub_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.subtract(narr1, scalar)
            sres = sarr1.sub(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.isub(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_sub_scalar_1d_type('int8')
        _check_sub_scalar_1d_type('int16')
        _check_sub_scalar_1d_type('int32')
        _check_sub_scalar_1d_type('int64')
        _check_sub_scalar_1d_type('uint8')
        _check_sub_scalar_1d_type('uint16')
        _check_sub_scalar_1d_type('uint32')
        _check_sub_scalar_1d_type('uint64')
        _check_sub_scalar_1d_type('float32')
        _check_sub_scalar_1d_type('float64')

        # bool
        narr1 = np.array([True, False, True, False, True, False, True, False],
                         dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(scalar)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(scalar)

    def test_sub_scalar_2d(self):
        def _check_sub_scalar_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.subtract(narr1, scalar)
            sres = sarr1.sub(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.isub(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_sub_scalar_2d_type('int8')
        _check_sub_scalar_2d_type('int16')
        _check_sub_scalar_2d_type('int32')
        _check_sub_scalar_2d_type('int64')
        _check_sub_scalar_2d_type('uint8')
        _check_sub_scalar_2d_type('uint16')
        _check_sub_scalar_2d_type('uint32')
        _check_sub_scalar_2d_type('uint64')
        _check_sub_scalar_2d_type('float32')
        _check_sub_scalar_2d_type('float64')

        # bool
        narr1 = np.array([[True, False, True, False],
                          [False, True, False, True],
                          [True, True, False, False]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(scalar)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(scalar)

    def test_sub_scalar_3d(self):
        def _check_sub_scalar_3d_type(type):
            narr1 = np.array([[[1, 2],
                               [3, 4]],
                              [[5, 6],
                               [7, 8]]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.subtract(narr1, scalar)
            sres = sarr1.sub(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.isub(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_sub_scalar_3d_type('int8')
        _check_sub_scalar_3d_type('int16')
        _check_sub_scalar_3d_type('int32')
        _check_sub_scalar_3d_type('int64')
        _check_sub_scalar_3d_type('uint8')
        _check_sub_scalar_3d_type('uint16')
        _check_sub_scalar_3d_type('uint32')
        _check_sub_scalar_3d_type('uint64')
        _check_sub_scalar_3d_type('float32')
        _check_sub_scalar_3d_type('float64')

        # bool
        narr1 = np.array([[[True, False],
                           [False, True]],
                          [[True, True],
                           [False, False]]], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        scalar = True
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.sub(scalar)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::isub\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr1.isub(scalar)

    def test_mul(self):
        def _check_mul_type(type):
            arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            arr2 = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
            res = [2, 8, 18, 32, 50, 72, 98, 128, 162, 200]
            narr1 = np.array(arr1, dtype=type)
            narr2 = np.array(arr2, dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.multiply(narr2, narr1)
            sres = sarr1.mul(sarr2)
            simdres = sarr1.mul_simd(sarr2)
            sarr1.imul(sarr2)
            for i in range(len(res)):
                self.assertEqual(sres[i], res[i])
                self.assertEqual(sarr1[i], res[i])
                self.assertEqual(simdres[i], res[i])
                self.assertEqual(sres[i], nres[i])

        _check_mul_type('int16')
        _check_mul_type('int32')
        _check_mul_type('int64')
        _check_mul_type('uint8')
        _check_mul_type('uint16')
        _check_mul_type('uint32')
        _check_mul_type('uint64')
        _check_mul_type('float32')
        _check_mul_type('float64')

        # test boolean
        arr1 = [True, True, True, False, False, False]
        arr2 = [True, False, True, False, True, False]
        res = [True, False, True, False, False, False]
        narr1 = np.array(arr1, dtype='bool')
        narr2 = np.array(arr2, dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        nres = np.multiply(narr2, narr1)
        sres = sarr1.mul(sarr2)
        sarr1.imul(sarr2)
        for i in range(len(res)):
            self.assertEqual(sres[i], res[i])
            self.assertEqual(sarr1[i], res[i])
            self.assertEqual(sres[i], nres[i])

    def test_mul_1d(self):
        def _check_mul_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.multiply(narr1, narr2)
            sres = sarr1.mul(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.imul(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_mul_1d_type('int32')
        _check_mul_1d_type('int64')
        _check_mul_1d_type('float32')
        _check_mul_1d_type('float64')

    def test_mul_2d(self):
        def _check_mul_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[2, 2, 2, 2],
                              [3, 3, 3, 3],
                              [4, 4, 4, 4]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.multiply(narr1, narr2)
            sres = sarr1.mul(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.imul(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_mul_2d_type('int32')
        _check_mul_2d_type('int64')
        _check_mul_2d_type('float32')
        _check_mul_2d_type('float64')

    def test_mul_3d(self):
        def _check_mul_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape((2, 3, 4))
            narr2 = np.arange(1, 25, dtype=type).reshape((2, 3, 4))
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            nres = np.multiply(narr1, narr2)
            sres = sarr1.mul(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.imul(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_mul_3d_type('int32')
        _check_mul_3d_type('int64')
        _check_mul_3d_type('float32')
        _check_mul_3d_type('float64')

    def test_mul_scalar_1d(self):
        """Test 1D array scalar multiplication"""
        def _check_mul_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            nres = np.multiply(narr1, scalar)
            sres = sarr1.mul(scalar)

            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.imul(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_mul_scalar_1d_type('int32')
        _check_mul_scalar_1d_type('int64')
        _check_mul_scalar_1d_type('float32')
        _check_mul_scalar_1d_type('float64')

    def test_mul_scalar_2d(self):
        """Test 2D array (matrix) scalar multiplication"""
        def _check_mul_scalar_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 2

            nres = np.multiply(narr1, scalar)
            sres = sarr1.mul(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.imul(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_mul_scalar_2d_type('int32')
        _check_mul_scalar_2d_type('int64')
        _check_mul_scalar_2d_type('float32')
        _check_mul_scalar_2d_type('float64')

    def test_mul_scalar_3d(self):
        """Test 3D array scalar multiplication"""
        def _check_mul_scalar_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape((2, 3, 4))
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 5

            nres = np.multiply(narr1, scalar)
            sres = sarr1.mul(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.imul(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_mul_scalar_3d_type('int32')
        _check_mul_scalar_3d_type('int64')
        _check_mul_scalar_3d_type('float32')
        _check_mul_scalar_3d_type('float64')

    def test_div(self):
        arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        arr2 = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

        def _check_div_type(type):
            res = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
            narr1 = np.array(arr1, dtype=type)
            narr2 = np.array(arr2, dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.divide(narr2, narr1)
            sres = sarr2.div(sarr1)
            simdres = sarr2.div_simd(sarr1)
            sarr2.idiv(sarr1)
            for i in range(len(res)):
                self.assertEqual(sres[i], res[i])
                self.assertEqual(sarr2[i], res[i])
                self.assertEqual(simdres[i], res[i])
                self.assertEqual(sres[i], nres[i])

        _check_div_type('int8')
        _check_div_type('int16')
        _check_div_type('int32')
        _check_div_type('int64')
        _check_div_type('uint8')
        _check_div_type('uint16')
        _check_div_type('uint32')
        _check_div_type('uint64')

        # test float
        res = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
        narr1 = np.array(arr1, dtype='float64') / 5
        narr2 = np.array(arr2, dtype='float64') / 2
        sarr1 = solvcon.SimpleArrayFloat64(array=narr1)
        sarr2 = solvcon.SimpleArrayFloat64(array=narr2)
        nres = np.divide(narr2, narr1)
        sres = sarr2.div(sarr1)
        simdres = sarr2.div_simd(sarr1)
        sarr2.idiv(sarr1)
        for i in range(len(res)):
            self.assertEqual(sres[i], res[i])
            self.assertEqual(sarr2[i], res[i])
            self.assertEqual(simdres[i], res[i])
            self.assertEqual(sres[i], nres[i])

        # test boolean
        arr1 = [True, True, True, False, False, False]
        arr2 = [True, False, True, False, True, False]
        res = [True, True, True, False, True, False]
        narr1 = np.array(arr1, dtype='bool')
        narr2 = np.array(arr2, dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::idiv\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr2.div(sarr1)

        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray<bool>::idiv\(\): "
            r"boolean value doesn't support this operation"
        ):
            sarr2.idiv(sarr1)

    def test_div_1d(self):
        def _check_div_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, narr2).astype(type)
            sres = sarr1.div(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.idiv(sarr2)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_div_1d_type('int32')
        _check_div_1d_type('int64')
        _check_div_1d_type('float32')
        _check_div_1d_type('float64')

    def test_div_2d(self):
        def _check_div_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[2, 2, 2, 2],
                              [3, 3, 3, 3],
                              [4, 4, 4, 4]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, narr2).astype(type)
            sres = sarr1.div(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.idiv(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_div_2d_type('int32')
        _check_div_2d_type('int64')
        _check_div_2d_type('float32')
        _check_div_2d_type('float64')

    def test_div_3d(self):
        def _check_div_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape((2, 3, 4))
            narr2 = np.arange(1, 25, dtype=type).reshape((2, 3, 4))
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, narr2).astype(type)
            sres = sarr1.div(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.idiv(sarr2)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_div_3d_type('int32')
        _check_div_3d_type('int64')
        _check_div_3d_type('float32')
        _check_div_3d_type('float64')

    def test_div_scalar_1d(self):
        """Test 1D array scalar divtiplication"""
        def _check_div_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 3

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, scalar).astype(type)
            sres = sarr1.div(scalar)

            for i in range(len(narr1)):
                self.assertEqual(sres[i], nres[i])

            sarr1.idiv(scalar)
            for i in range(len(narr1)):
                self.assertEqual(sarr1[i], nres[i])

        _check_div_scalar_1d_type('int32')
        _check_div_scalar_1d_type('int64')
        _check_div_scalar_1d_type('float32')
        _check_div_scalar_1d_type('float64')

    def test_div_scalar_2d(self):
        """Test 2D array (matrix) scalar divtiplication"""
        def _check_div_scalar_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 2

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, scalar).astype(type)
            sres = sarr1.div(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], nres[i, j])

            sarr1.idiv(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sarr1[i, j], nres[i, j])

        _check_div_scalar_2d_type('int32')
        _check_div_scalar_2d_type('int64')
        _check_div_scalar_2d_type('float32')
        _check_div_scalar_2d_type('float64')

    def test_div_scalar_3d(self):
        """Test 3D array scalar divtiplication"""
        def _check_div_scalar_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape((2, 3, 4))
            sarr1 = self.type_convertor(type)(array=narr1)
            scalar = 5

            # cast the result array back to the tested data type
            # Numpy promotes any numerical types to floating point number when
            # performing division
            # ref: https://numpy.org/doc/stable/reference/arrays.promotion.html
            nres = np.divide(narr1, scalar).astype(type)
            sres = sarr1.div(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

            sarr1.idiv(scalar)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sarr1[i, j, k], nres[i, j, k])

        _check_div_scalar_3d_type('int32')
        _check_div_scalar_3d_type('int64')
        _check_div_scalar_3d_type('float32')
        _check_div_scalar_3d_type('float64')

    def test_eq_1d(self):
        """Test 1D array element-wise equality"""
        def _check_eq_1d_type(type):
            arr1 = [1, 2, 3, 4, 5, 6, 7, 8]
            arr2 = [1, 0, 3, 0, 5, 0, 7, 0]
            res = [True, False, True, False, True, False, True, False]
            narr1 = np.array(arr1, dtype=type)
            narr2 = np.array(arr2, dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.equal(narr1, narr2)
            sres = sarr1.eq(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            for i in range(len(res)):
                self.assertEqual(sres[i], res[i])
                self.assertEqual(sres[i], nres[i])

        _check_eq_1d_type('int8')
        _check_eq_1d_type('int16')
        _check_eq_1d_type('int32')
        _check_eq_1d_type('int64')
        _check_eq_1d_type('uint8')
        _check_eq_1d_type('uint16')
        _check_eq_1d_type('uint32')
        _check_eq_1d_type('uint64')
        _check_eq_1d_type('float32')
        _check_eq_1d_type('float64')

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::eq\(\): shape mismatch: "
            r"this=\(8\) other=\(3\)"
        ):
            sarr1 = solvcon.SimpleArrayInt32(array=np.arange(8, dtype='int32'))
            sarr2 = solvcon.SimpleArrayInt32(array=np.arange(3, dtype='int32'))
            sarr1.eq(sarr2)

    def test_eq_2d(self):
        """Test 2D array element-wise equality"""
        def _check_eq_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[1, 0, 3, 0],
                              [5, 0, 7, 0],
                              [9, 0, 11, 0]], dtype=type)
            res = [[True, False, True, False],
                   [True, False, True, False],
                   [True, False, True, False]]
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.equal(narr1, narr2)
            sres = sarr1.eq(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], res[i][j])
                    self.assertEqual(sres[i, j], nres[i, j])

        _check_eq_2d_type('int8')
        _check_eq_2d_type('int16')
        _check_eq_2d_type('int32')
        _check_eq_2d_type('int64')
        _check_eq_2d_type('uint8')
        _check_eq_2d_type('uint16')
        _check_eq_2d_type('uint32')
        _check_eq_2d_type('uint64')
        _check_eq_2d_type('float32')
        _check_eq_2d_type('float64')

    def test_eq_scalar_1d(self):
        """Test 1D array element-wise equality against a scalar"""
        def _check_eq_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 3, 7, 3], dtype=type)
            scalar = 3
            res = [False, False, True, False, False, True, False, True]
            sarr1 = self.type_convertor(type)(array=narr1)
            nres = np.equal(narr1, scalar)
            sres = sarr1.eq(scalar)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            for i in range(len(res)):
                self.assertEqual(sres[i], res[i])
                self.assertEqual(sres[i], nres[i])

        _check_eq_scalar_1d_type('int8')
        _check_eq_scalar_1d_type('int16')
        _check_eq_scalar_1d_type('int32')
        _check_eq_scalar_1d_type('int64')
        _check_eq_scalar_1d_type('uint8')
        _check_eq_scalar_1d_type('uint16')
        _check_eq_scalar_1d_type('uint32')
        _check_eq_scalar_1d_type('uint64')
        _check_eq_scalar_1d_type('float32')
        _check_eq_scalar_1d_type('float64')

    def test_eq_scalar_2d(self):
        """Test 2D array element-wise equality against a scalar"""
        def _check_eq_scalar_2d_type(type):
            narr1 = np.array([[1, 5, 3, 5],
                              [5, 6, 7, 5],
                              [9, 5, 11, 12]], dtype=type)
            scalar = 5
            res = [[False, True, False, True],
                   [True, False, False, True],
                   [False, True, False, False]]
            sarr1 = self.type_convertor(type)(array=narr1)
            nres = np.equal(narr1, scalar)
            sres = sarr1.eq(scalar)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    self.assertEqual(sres[i, j], res[i][j])
                    self.assertEqual(sres[i, j], nres[i, j])

        _check_eq_scalar_2d_type('int8')
        _check_eq_scalar_2d_type('int16')
        _check_eq_scalar_2d_type('int32')
        _check_eq_scalar_2d_type('int64')
        _check_eq_scalar_2d_type('uint8')
        _check_eq_scalar_2d_type('uint16')
        _check_eq_scalar_2d_type('uint32')
        _check_eq_scalar_2d_type('uint64')
        _check_eq_scalar_2d_type('float32')
        _check_eq_scalar_2d_type('float64')

    def test_eq_3d(self):
        """Test 3D array element-wise equality preserves shape"""
        def _check_eq_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape(2, 3, 4)
            narr2 = narr1.copy()
            narr2[0, 1, 2] = 0
            narr2[1, 2, 3] = 0
            res = [[[True, True, True, True],
                    [True, True, False, True],
                    [True, True, True, True]],
                   [[True, True, True, True],
                    [True, True, True, True],
                    [True, True, True, False]]]
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.equal(narr1, narr2)
            sres = sarr1.eq(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            self.assertEqual(list(sres.ndarray.shape), [2, 3, 4])
            for i in range(narr1.shape[0]):
                for j in range(narr1.shape[1]):
                    for k in range(narr1.shape[2]):
                        self.assertEqual(sres[i, j, k], res[i][j][k])
                        self.assertEqual(sres[i, j, k], nres[i, j, k])

        _check_eq_3d_type('int32')
        _check_eq_3d_type('uint8')
        _check_eq_3d_type('float64')

    def test_eq_bool(self):
        """eq() on boolean source arrays still yields a boolean array"""
        narr1 = np.array([True, True, False, False], dtype='bool')
        narr2 = np.array([True, False, True, False], dtype='bool')
        res = [True, False, False, True]
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)

        nres = np.equal(narr1, narr2)
        sres = sarr1.eq(sarr2)
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        for i in range(len(res)):
            self.assertEqual(sres[i], res[i])
            self.assertEqual(sres[i], nres[i])

        res_scalar = [True, True, False, False]
        nres_scalar = np.equal(narr1, True)
        sres_scalar = sarr1.eq(True)
        self.assertEqual(sres_scalar.ndarray.dtype, np.bool_)
        for i in range(len(res_scalar)):
            self.assertEqual(sres_scalar[i], res_scalar[i])
            self.assertEqual(sres_scalar[i], nres_scalar[i])

    def test_ne_1d(self):
        """Test 1D array element-wise inequality"""
        def _check_ne_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([1, 0, 3, 0, 5, 0, 7, 0], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.not_equal(narr1, narr2)
            sres = sarr1.ne(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        _check_ne_1d_type('int8')
        _check_ne_1d_type('int16')
        _check_ne_1d_type('int32')
        _check_ne_1d_type('int64')
        _check_ne_1d_type('uint8')
        _check_ne_1d_type('uint16')
        _check_ne_1d_type('uint32')
        _check_ne_1d_type('uint64')
        _check_ne_1d_type('float32')
        _check_ne_1d_type('float64')

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::ne\(\): shape mismatch: "
            r"this=\(8\) other=\(3\)"
        ):
            sarr1 = solvcon.SimpleArrayInt32(array=np.arange(8, dtype='int32'))
            sarr2 = solvcon.SimpleArrayInt32(array=np.arange(3, dtype='int32'))
            sarr1.ne(sarr2)

    def test_ne_2d(self):
        """Test 2D array element-wise inequality"""
        def _check_ne_2d_type(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[1, 0, 3, 0],
                              [5, 0, 7, 0],
                              [9, 0, 11, 0]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.not_equal(narr1, narr2)
            sres = sarr1.ne(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        _check_ne_2d_type('int8')
        _check_ne_2d_type('int16')
        _check_ne_2d_type('int32')
        _check_ne_2d_type('int64')
        _check_ne_2d_type('uint8')
        _check_ne_2d_type('uint16')
        _check_ne_2d_type('uint32')
        _check_ne_2d_type('uint64')
        _check_ne_2d_type('float32')
        _check_ne_2d_type('float64')

    def test_ne_scalar_1d(self):
        """Test 1D array element-wise inequality against a scalar"""
        def _check_ne_scalar_1d_type(type):
            narr1 = np.array([1, 2, 3, 4, 5, 3, 7, 3], dtype=type)
            scalar = 3
            sarr1 = self.type_convertor(type)(array=narr1)
            nres = np.not_equal(narr1, scalar)
            sres = sarr1.ne(scalar)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        _check_ne_scalar_1d_type('int8')
        _check_ne_scalar_1d_type('int16')
        _check_ne_scalar_1d_type('int32')
        _check_ne_scalar_1d_type('int64')
        _check_ne_scalar_1d_type('uint8')
        _check_ne_scalar_1d_type('uint16')
        _check_ne_scalar_1d_type('uint32')
        _check_ne_scalar_1d_type('uint64')
        _check_ne_scalar_1d_type('float32')
        _check_ne_scalar_1d_type('float64')

    def test_ne_scalar_2d(self):
        """Test 2D array element-wise inequality against a scalar"""
        def _check_ne_scalar_2d_type(type):
            narr1 = np.array([[1, 5, 3, 5],
                              [5, 6, 7, 5],
                              [9, 5, 11, 12]], dtype=type)
            scalar = 5
            sarr1 = self.type_convertor(type)(array=narr1)
            nres = np.not_equal(narr1, scalar)
            sres = sarr1.ne(scalar)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        _check_ne_scalar_2d_type('int8')
        _check_ne_scalar_2d_type('int16')
        _check_ne_scalar_2d_type('int32')
        _check_ne_scalar_2d_type('int64')
        _check_ne_scalar_2d_type('uint8')
        _check_ne_scalar_2d_type('uint16')
        _check_ne_scalar_2d_type('uint32')
        _check_ne_scalar_2d_type('uint64')
        _check_ne_scalar_2d_type('float32')
        _check_ne_scalar_2d_type('float64')

    def test_ne_3d(self):
        """Test 3D array element-wise inequality preserves shape"""
        def _check_ne_3d_type(type):
            narr1 = np.arange(24, dtype=type).reshape(2, 3, 4)
            narr2 = narr1.copy()
            narr2[0, 1, 2] = 0
            narr2[1, 2, 3] = 0
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = np.not_equal(narr1, narr2)
            sres = sarr1.ne(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            self.assertEqual(list(sres.ndarray.shape), [2, 3, 4])
            np.testing.assert_array_equal(sres.ndarray, nres)

        _check_ne_3d_type('int32')
        _check_ne_3d_type('uint8')
        _check_ne_3d_type('float64')

    def test_ne_bool(self):
        """ne() on boolean source arrays still yields a boolean array"""
        narr1 = np.array([True, True, False, False], dtype='bool')
        narr2 = np.array([True, False, True, False], dtype='bool')
        sarr1 = solvcon.SimpleArrayBool(array=narr1)
        sarr2 = solvcon.SimpleArrayBool(array=narr2)

        nres = np.not_equal(narr1, narr2)
        sres = sarr1.ne(sarr2)
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres.ndarray, nres)

        nres_scalar = np.not_equal(narr1, True)
        sres_scalar = sarr1.ne(True)
        self.assertEqual(sres_scalar.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres_scalar.ndarray, nres_scalar)

    def test_eq_operator(self):
        """== performs element-wise comparison like numpy (issue #1034).

        __eq__ maps to eq(), so == returns a boolean SimpleArray rather
        than the default object-identity bool.
        """
        narr1 = np.array([1, 2, 3, 3], dtype='int32')
        narr2 = np.array([1, 0, 3, 9], dtype='int32')
        sarr1 = solvcon.SimpleArrayInt32(array=narr1)
        sarr2 = solvcon.SimpleArrayInt32(array=narr2)

        sres = sarr1 == sarr2
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres.ndarray, np.equal(narr1, narr2))

        sres_scalar = sarr1 == 3
        self.assertEqual(sres_scalar.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres_scalar.ndarray, np.equal(narr1, 3))

    def test_ne_operator(self):
        """!= performs element-wise comparison like numpy (issue #1034)."""
        narr1 = np.array([1, 2, 3, 3], dtype='int32')
        narr2 = np.array([1, 0, 3, 9], dtype='int32')
        sarr1 = solvcon.SimpleArrayInt32(array=narr1)
        sarr2 = solvcon.SimpleArrayInt32(array=narr2)

        sres = sarr1 != sarr2
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(
            sres.ndarray, np.not_equal(narr1, narr2))

        sres_scalar = sarr1 != 3
        self.assertEqual(sres_scalar.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(
            sres_scalar.ndarray, np.not_equal(narr1, 3))

    def test_eq_ne_operator_incompatible_operand(self):
        """Comparison against an unsupported operand falls back to identity.

        Like numpy returning NotImplemented, == and != against an object
        that is neither a matching SimpleArray nor a scalar leave Python's
        default identity semantics in place instead of raising TypeError.
        """
        sarr = solvcon.SimpleArrayInt32(array=np.arange(3, dtype='int32'))
        self.assertFalse(sarr == None)  # noqa: E711
        self.assertTrue(sarr != None)  # noqa: E711
        self.assertFalse(sarr == "not an array")
        self.assertTrue(sarr != "not an array")

    def _check_order_method(self, op_name, nfunc):
        def _check_1d(type):
            narr1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=type)
            narr2 = np.array([1, 0, 3, 9, 5, 0, 9, 8], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = nfunc(narr1, narr2)
            sres = getattr(sarr1, op_name)(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        def _check_2d(type):
            narr1 = np.array([[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [9, 10, 11, 12]], dtype=type)
            narr2 = np.array([[1, 0, 3, 9],
                              [5, 0, 9, 8],
                              [9, 0, 11, 20]], dtype=type)
            sarr1 = self.type_convertor(type)(array=narr1)
            sarr2 = self.type_convertor(type)(array=narr2)
            nres = nfunc(narr1, narr2)
            sres = getattr(sarr1, op_name)(sarr2)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        def _check_scalar(type):
            narr1 = np.array([1, 2, 3, 4, 5, 3, 7, 3], dtype=type)
            scalar = 3
            sarr1 = self.type_convertor(type)(array=narr1)
            nres = nfunc(narr1, scalar)
            sres = getattr(sarr1, op_name)(scalar)
            self.assertEqual(sres.ndarray.dtype, np.bool_)
            np.testing.assert_array_equal(sres.ndarray, nres)

        types = ('int8', 'int16', 'int32', 'int64', 'uint8', 'uint16',
                 'uint32', 'uint64', 'float32', 'float64')

        for type in types:
            _check_1d(type)
            _check_2d(type)
            _check_scalar(type)

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::" + op_name + r"\(\): shape mismatch: "
            r"this=\(8\) other=\(3\)"
        ):
            sarr1 = solvcon.SimpleArrayInt32(array=np.arange(8, dtype='int32'))
            sarr2 = solvcon.SimpleArrayInt32(array=np.arange(3, dtype='int32'))
            getattr(sarr1, op_name)(sarr2)

    def test_lt(self):
        """Test element-wise less-than like numpy"""
        self._check_order_method('lt', np.less)

    def test_le(self):
        """Test element-wise less-than-or-equal like numpy"""
        self._check_order_method('le', np.less_equal)

    def test_gt(self):
        """Test element-wise greater-than like numpy"""
        self._check_order_method('gt', np.greater)

    def test_ge(self):
        """Test element-wise greater-than-or-equal like numpy"""
        self._check_order_method('ge', np.greater_equal)

    def _check_order_operator(self, pyop, nfunc):
        narr1 = np.array([1, 2, 3, 3], dtype='int32')
        narr2 = np.array([1, 0, 3, 9], dtype='int32')
        sarr1 = solvcon.SimpleArrayInt32(array=narr1)
        sarr2 = solvcon.SimpleArrayInt32(array=narr2)

        sres = pyop(sarr1, sarr2)
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres.ndarray, nfunc(narr1, narr2))

        sres_scalar = pyop(sarr1, 3)
        self.assertEqual(sres_scalar.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(
            sres_scalar.ndarray, nfunc(narr1, 3))

    def test_lt_operator(self):
        """< performs element-wise comparison like numpy"""
        self._check_order_operator(operator.lt, np.less)

    def test_le_operator(self):
        """<= performs element-wise comparison like numpy"""
        self._check_order_operator(operator.le, np.less_equal)

    def test_gt_operator(self):
        """> performs element-wise comparison like numpy"""
        self._check_order_operator(operator.gt, np.greater)

    def test_ge_operator(self):
        """>= performs element-wise comparison like numpy"""
        self._check_order_operator(operator.ge, np.greater_equal)

    def test_order_operator_float_nan(self):
        """NaN compares false in every direction, like numpy."""
        narr1 = np.array([1.0, np.nan, 3.0, np.nan], dtype='float64')
        narr2 = np.array([2.0, 1.0, 3.0, np.nan], dtype='float64')
        sarr1 = solvcon.SimpleArrayFloat64(array=narr1)
        sarr2 = solvcon.SimpleArrayFloat64(array=narr2)

        for pyop, nfunc in (
            (operator.lt, np.less),
            (operator.le, np.less_equal),
            (operator.gt, np.greater),
            (operator.ge, np.greater_equal),
        ):
            sres = pyop(sarr1, sarr2)
            np.testing.assert_array_equal(sres.ndarray, nfunc(narr1, narr2))

    def test_order_operator_complex_unsupported(self):
        """Ordering is undefined for complex, matching numpy

        numpy raises TypeError for <, <=, >, >= on complex arrays. Leaving
        those operators unbound makes SimpleArray behave the same way, while
        equality (== and !=) stays element-wise.
        """
        narr = np.array([1 + 2j, 3 + 4j], dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=narr)

        for pyop in (operator.lt, operator.le, operator.gt, operator.ge):
            with self.assertRaises(TypeError):
                pyop(sarr, sarr)

        self.assertFalse(hasattr(sarr, 'lt'))
        self.assertFalse(hasattr(sarr, 'ge'))

        sres = sarr == sarr
        self.assertEqual(sres.ndarray.dtype, np.bool_)
        np.testing.assert_array_equal(sres.ndarray, np.equal(narr, narr))

    def test_eye(self):
        """Test eye() static method for creating identity matrices"""
        eye2 = solvcon.SimpleArrayFloat64.eye(10)
        for i in range(10):
            for j in range(10):
                if i == j:
                    self.assertEqual(eye2[i, j], 1.0)
                else:
                    self.assertEqual(eye2[i, j], 0.0)

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::eye\(\): size must be greater than 0, but got 0"
        ):
            solvcon.SimpleArrayFloat64.eye(0)

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::eye\(\): size must be greater than 0, but got -1"
        ):
            solvcon.SimpleArrayFloat64.eye(-1)

    def test_scaled_eye(self):
        """Test scaled_eye() static method for creating scaled identity
        matrices"""
        scaled_eye = solvcon.SimpleArrayFloat64.scaled_eye(10, 3.5)
        for i in range(10):
            for j in range(10):
                if i == j:
                    self.assertEqual(scaled_eye[i, j], 3.5)
                else:
                    self.assertEqual(scaled_eye[i, j], 0.0)

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::scaled_eye\(\): size must be greater than 0, "
            r"but got 0"
        ):
            solvcon.SimpleArrayFloat64.scaled_eye(0, 2.0)

        with self.assertRaisesRegex(
            ValueError,
            r"SimpleArray::scaled_eye\(\): size must be greater than 0, "
            r"but got -1"
        ):
            solvcon.SimpleArrayFloat64.scaled_eye(-1, 2.0)

    def test_conjugate(self):
        for dtype in ('bool', 'int8', 'uint8', 'int16', 'uint16', 'int32',
                      'uint32', 'int64', 'uint64', 'float16', 'float32',
                      'float64', 'complex64', 'complex128'):
            array_type = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
            data = np.arange(60, dtype='int32').reshape((3, 4, 5))
            data = (data % 7 - 3).astype(dtype)
            if dtype.startswith('complex'):
                data += (data + 1) * 1j
            original = data.copy()
            cases = [('contiguous', data, 0)]
            if dtype in ('float64', 'complex128'):
                cases += [
                    ('scalar', data[1:2, 2:3, 3:4].reshape(()), 0),
                    ('vector', data.reshape(-1)[::-2], 0),
                    ('fortran', np.asfortranarray(data, dtype=dtype), 0),
                    ('stepped', data[::2, 1::2, ::-2], 0),
                    ('permuted', data.transpose(1, 2, 0), 0),
                    ('broadcast', np.lib.stride_tricks.as_strided(
                        data, shape=(2, 3, 5),
                        strides=(0, 0, data.strides[2])), 0),
                    ('empty', data[:0, :, :], 0),
                    ('ghost_contiguous', data, 1),
                    ('ghost_strided', data[::-1, ::2, ::-2], 1),
                ]
            for layout, view, nghost in cases:
                with self.subTest(dtype=dtype, layout=layout):
                    before = view.copy()
                    sarr = array_type(array=view)
                    sarr.nghost = nghost
                    out = sarr.conjugate()

                    self.assertEqual(out.shape, before.shape)
                    self.assertEqual(out.ndarray.dtype, before.dtype)
                    np.testing.assert_array_equal(out.ndarray, before.conj())
                    self.assertEqual(out.nghost, 0)
                    self.assertTrue(out.is_c_contiguous)
                    self.assertEqual(sarr.nghost, nghost)
                    np.testing.assert_array_equal(view, before)

                    out.ndarray[...] = 0
                    np.testing.assert_array_equal(view, before)
            np.testing.assert_array_equal(data, original)

    def test_hermitian(self):
        """Test hermitian() method for creating conjugate transpose"""
        ndarr = np.array([[1.0 + 2.0j, 3.0 + 4.0j, 5.0 + 6.0j],
                          [7.0 + 8.0j, 9.0 + 10.0j, 11.0 + 12.0j],
                          [13.0 + 14.0j, 15.0 + 16.0j, 17.0 + 18.0j]],
                         dtype='complex128')

        sarr = solvcon.SimpleArrayComplex128(array=ndarr)
        shermitian = sarr.hermitian()
        ndhermitian = ndarr.conj().T
        self.assertEqual(shermitian.shape, ndhermitian.shape)
        np.testing.assert_equal(shermitian.ndarray, ndhermitian)

        message = r"SimpleArray::hermitian\(\): operation requires 2D"
        for shape in ((), (5,), (2, 3, 4)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(RuntimeError, message):
                    solvcon.SimpleArrayFloat64(shape).hermitian()

        for dtype in ('float64', 'complex128'):
            array_type = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
            base = np.arange(1, 25, dtype=dtype).reshape((4, 6))
            if dtype.startswith('complex'):
                base += (base + 1) * 1j
            original = base.copy()
            for layout, view, nghost in (
                ('stepped', base[::2, 1::2], 0),
                ('reversed', base[::-1, ::-1], 0),
                ('transposed', base.T, 0),
                ('broadcast', np.lib.stride_tricks.as_strided(
                    base, shape=(2, 3), strides=(0, base.strides[1])), 0),
                ('overlapping', np.lib.stride_tricks.as_strided(
                    base, shape=(2, 3),
                    strides=(base.strides[1], base.strides[1])), 0),
                ('empty', base[:0, :], 0),
                ('ghost', base[::-1, ::2], 1),
            ):
                with self.subTest(dtype=dtype, layout=layout):
                    before = view.copy()
                    sarr = array_type(array=view)
                    sarr.nghost = nghost
                    out = sarr.hermitian()

                    np.testing.assert_array_equal(out.ndarray, before.conj().T)
                    self.assertTrue(out.is_f_contiguous)
                    self.assertEqual(out.nghost, 0)
                    self.assertEqual(sarr.nghost, nghost)
                    np.testing.assert_array_equal(view, before)

                    out.ndarray[...] = 0
                    np.testing.assert_array_equal(view, before)
            np.testing.assert_array_equal(base, original)

    def test_symmetrize(self):
        """Test symmetrize() method for creating symmetric matrices"""
        ndarr = np.array([[1.0 + 2.0j, 3.0 + 4.0j, 5.0 + 6.0j],
                         [7.0 + 8.0j, 9.0 + 10.0j, 11.0 + 12.0j],
                         [13.0 + 14.0j, 15.0 + 16.0j, 17.0 + 18.0j]],
                         dtype='complex128')
        sarr = solvcon.SimpleArrayComplex128(array=ndarr)
        symmetric = sarr.symmetrize()
        ndsymmetric = (ndarr + ndarr.conj().T) / 2.0
        self.assertEqual(symmetric.shape, ndsymmetric.shape)
        np.testing.assert_equal(symmetric.ndarray, ndsymmetric)

        ndarr_float16 = np.array([[1.0, 2.0], [4.0, 5.0]],
                                 dtype='float16')
        sarr_float16 = solvcon.SimpleArrayFloat16(array=ndarr_float16)
        np.testing.assert_array_equal(
            sarr_float16.symmetrize().ndarray,
            (ndarr_float16 + ndarr_float16.T) / np.float16(2))

        vector = solvcon.SimpleArrayFloat64(5)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::symmetrize\(\): operation requires 2D SimpleArray, "
            r"but got 1D SimpleArray"
        ):
            vector.symmetrize()

        non_square = solvcon.SimpleArrayFloat64((3, 4))
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::symmetrize\(\): operation requires square "
            r"SimpleArray, but got 3x4 shape"
        ):
            non_square.symmetrize()

    def test_trace(self):
        """Test trace() method for summing the diagonal of a matrix"""
        ndarr = np.array([[1.0, 2.0, 3.0],
                          [4.0, 5.0, 6.0],
                          [7.0, 8.0, 9.0]], dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=ndarr)
        self.assertEqual(sarr.trace(), 15.0)

        ndarr_int = np.array([[2, 0, 1],
                              [0, 3, 0],
                              [4, 0, 5]], dtype='int32')
        sarr_int = solvcon.SimpleArrayInt32(array=ndarr_int)
        self.assertEqual(sarr_int.trace(), 10)

        ndarr_cplx = np.array([[1.0 + 2.0j, 3.0 + 4.0j],
                               [5.0 + 6.0j, 7.0 + 8.0j]],
                              dtype='complex128')
        sarr_cplx = solvcon.SimpleArrayComplex128(array=ndarr_cplx)
        self.assertEqual(complex(sarr_cplx.trace()), 8.0 + 10.0j)

        ndarr_float16 = np.array([[1.0, 2.0], [4.0, 5.0]],
                                 dtype='float16')
        sarr_float16 = solvcon.SimpleArrayFloat16(array=ndarr_float16)
        self.assertEqual(sarr_float16.trace(), np.trace(ndarr_float16))

        vector = solvcon.SimpleArrayFloat64(5)
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::trace\(\): operation requires 2D SimpleArray, "
            r"but got 1D SimpleArray"
        ):
            vector.trace()

        non_square = solvcon.SimpleArrayFloat64((3, 4))
        with self.assertRaisesRegex(
            RuntimeError,
            r"SimpleArray::trace\(\): operation requires square "
            r"SimpleArray, but got 3x4 shape"
        ):
            non_square.trace()


class SimpleArraySearchTC(unittest.TestCase):

    def test_argminmax(self):
        # test 1-D data
        data = [1, 3, 5, 7, 9]
        narr = np.array(data, dtype='uint64')
        sarr = solvcon.SimpleArrayUint64(array=narr)

        self.assertEqual(sarr.argmin(), 0)
        self.assertEqual(sarr.argmax(), 4)
        self.assertEqual(narr.argmin(), sarr.argmin())
        self.assertEqual(narr.argmax(), sarr.argmax())

        # test N-D data
        data = [[1, 3, 5, 7, 9], [2, 4, 6, 8, 10], [1, 10, 1, 10, 1]]
        for dtype in ('float16', 'float64'):
            with self.subTest(dtype=dtype):
                cls = getattr(solvcon, 'SimpleArray' + dtype.capitalize())
                narr = np.array(data, dtype=dtype)
                sarr = cls(array=narr)
                self.assertEqual(narr.argmin(), sarr.argmin())
                self.assertEqual(narr.argmax(), sarr.argmax())

        with self.subTest(name='empty_array'):
            narr = np.array([], dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=narr)
            with self.assertRaises(ValueError):
                sarr.argmin()
            with self.assertRaises(ValueError):
                sarr.argmax()

        with self.subTest(name='non_contiguous'):
            data = np.zeros((4, 6), dtype='float64')
            data[0, 0] = -1
            data[0, 1] = 999
            data[0, 3] = -999
            data[2, 4] = 10
            narr = data[::2, ::2]
            sarr = solvcon.SimpleArrayFloat64(array=narr)
            self.assertEqual(sarr.argmin(), 0)
            self.assertEqual(sarr.argmax(), 5)
            self.assertEqual(narr.argmin(), sarr.argmin())
            self.assertEqual(narr.argmax(), sarr.argmax())

            narr_negative = data[::-1, ::-1]
            sarr_negative = solvcon.SimpleArrayFloat64(array=narr_negative)
            self.assertEqual(sarr_negative.argmin(), 20)
            self.assertEqual(sarr_negative.argmax(), 22)
            self.assertEqual(narr_negative.argmin(), sarr_negative.argmin())
            self.assertEqual(narr_negative.argmax(), sarr_negative.argmax())

        with self.subTest(name='nan_values'):
            narr = np.array([[1.0, np.nan, np.nan]], dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=narr)
            self.assertEqual(sarr.argmin(), 1)
            self.assertEqual(sarr.argmax(), 1)
            self.assertEqual(narr.argmin(), sarr.argmin())
            self.assertEqual(narr.argmax(), sarr.argmax())

            narr = narr[::-1, ::-1]
            sarr = solvcon.SimpleArrayFloat64(array=narr)
            self.assertEqual(sarr.argmin(), 0)
            self.assertEqual(sarr.argmax(), 0)
            self.assertEqual(narr.argmin(), sarr.argmin())
            self.assertEqual(narr.argmax(), sarr.argmax())

    def test_argminmax_axis(self):
        with self.subTest(name='1d_contiguous'):
            narr = np.arange(10, dtype='uint64')
            sarr = solvcon.SimpleArrayUint64(array=narr)
            self.assertEqual(sarr.argmin(axis=0), 0)
            self.assertEqual(sarr.argmax(axis=0), 9)
            self.assertEqual(sarr.argmin(axis=0), np.argmin(narr, axis=0))
            self.assertEqual(sarr.argmax(axis=0), np.argmax(narr, axis=0))

        for name, sarr_type, narr, axis in [
            ('2d_contiguous', solvcon.SimpleArrayFloat64,
             np.arange(12, dtype='float64').reshape(3, 4), 1),
            ('3d_contiguous', solvcon.SimpleArrayInt32,
             np.arange(24, dtype='int32').reshape(2, 3, 4), 2),
            ('4d_contiguous', solvcon.SimpleArrayFloat32,
             np.arange(120, dtype='float32').reshape(2, 3, 4, 5), 3),
            ('negative_axis', solvcon.SimpleArrayFloat32,
             np.arange(120, dtype='float32').reshape(2, 3, 4, 5), -1)]:
            with self.subTest(name=name):
                sarr = sarr_type(array=narr)

                expected_shape = np.delete(narr.shape, axis)
                expected_argmin = np.full(expected_shape, 0, dtype='uint64')
                expected_argmax = np.full(
                    expected_shape, narr.shape[axis] - 1, dtype='uint64')

                np.testing.assert_array_equal(sarr.argmin(axis=axis).ndarray,
                                              expected_argmin)
                np.testing.assert_array_equal(sarr.argmax(axis=axis).ndarray,
                                              expected_argmax)
                np.testing.assert_array_equal(sarr.argmin(axis=axis).ndarray,
                                              np.argmin(narr, axis=axis))
                np.testing.assert_array_equal(sarr.argmax(axis=axis).ndarray,
                                              np.argmax(narr, axis=axis))

        with self.subTest(name='non_contiguous'):
            data = np.zeros((4, 6), dtype='float64')
            data[0, 0] = -1
            data[0, 1] = 999
            data[0, 3] = -999
            data[2, 4] = 10

            narr = data[::-1, ::-1]
            sarr = solvcon.SimpleArrayFloat64(array=narr)

            expected_argmin_axis0 = np.array(
                [0, 0, 3, 0, 0, 3], dtype='uint64')
            expected_argmax_axis0 = np.array(
                [0, 1, 0, 0, 3, 0], dtype='uint64')
            expected_argmin_axis1 = np.array([0, 0, 0, 2], dtype='uint64')
            expected_argmax_axis1 = np.array([0, 1, 0, 4], dtype='uint64')

            np.testing.assert_array_equal(sarr.argmin(axis=0).ndarray,
                                          expected_argmin_axis0)
            np.testing.assert_array_equal(sarr.argmax(axis=0).ndarray,
                                          expected_argmax_axis0)
            np.testing.assert_array_equal(sarr.argmin(axis=1).ndarray,
                                          expected_argmin_axis1)
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          expected_argmax_axis1)
            np.testing.assert_array_equal(sarr.argmin(axis=0).ndarray,
                                          np.argmin(narr, axis=0))
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          np.argmax(narr, axis=1))

        with self.subTest(name='ghost'):
            narr = np.array([
                [9.0, 1.0, 8.0],
                [7.0, 6.0, 0.0],
                [5.0, 4.0, 3.0],
            ], dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=narr)
            sarr.nghost = 1

            expected_argmin_axis0 = np.array([2, 0, 1], dtype='uint64')
            expected_argmin_axis1 = np.array([1, 2, 2], dtype='uint64')
            expected_argmax_axis0 = np.array([0, 1, 0], dtype='uint64')
            expected_argmax_axis1 = np.array([0, 0, 0], dtype='uint64')

            np.testing.assert_array_equal(sarr.argmin(axis=0).ndarray,
                                          expected_argmin_axis0)
            np.testing.assert_array_equal(sarr.argmin(axis=1).ndarray,
                                          expected_argmin_axis1)
            np.testing.assert_array_equal(sarr.argmax(axis=0).ndarray,
                                          expected_argmax_axis0)
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          expected_argmax_axis1)
            np.testing.assert_array_equal(sarr.argmin(axis=0).ndarray,
                                          np.argmin(narr, axis=0))
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          np.argmax(narr, axis=1))

        for name, shape, reduced_shape, axis in [
            ('2d_zero_retained_axis', (0, 3), (0,), 1),
            ('3d_zero_retained_axis', (2, 0, 3), (0, 3), 0),
        ]:
            with self.subTest(name=name):
                sarr = solvcon.SimpleArrayFloat64(shape=shape, value=0.0)
                expected_result = np.empty(reduced_shape, dtype='uint64')

                np.testing.assert_array_equal(sarr.argmin(axis=axis).ndarray,
                                              expected_result)
                np.testing.assert_array_equal(sarr.argmax(axis=axis).ndarray,
                                              expected_result)

        with self.subTest(name='nan_values'):
            narr = np.array([[1.0, np.nan, np.nan]], dtype='float64')
            sarr = solvcon.SimpleArrayFloat64(array=narr)

            expected_argmin = np.array([1], dtype='uint64')
            expected_argmax = np.array([1], dtype='uint64')

            np.testing.assert_array_equal(sarr.argmin(axis=1).ndarray,
                                          expected_argmin)
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          expected_argmax)
            np.testing.assert_array_equal(sarr.argmin(axis=1).ndarray,
                                          np.argmin(narr, axis=1))
            np.testing.assert_array_equal(sarr.argmax(axis=1).ndarray,
                                          np.argmax(narr, axis=1))

    def test_argwhere(self):
        # test 1-D data
        data = [1, 3, 5, 7, 9]
        narr = np.array(data, dtype='uint64')
        sarr = solvcon.SimpleArrayUint64(array=narr)

        ret = sarr.eq(5).argwhere()
        np.testing.assert_array_equal(ret.ndarray, np.argwhere(narr == 5))

        # test N-D data
        data = [
            [1, 3, 5, 7, 9],
            [2, 4, 6, 8, 10],
            [1, 10, 1, 10, 1]
        ]
        narr = np.array(data, dtype='float64')
        sarr = solvcon.SimpleArrayFloat64(array=narr)

        ret = sarr.eq(10).argwhere()
        np.testing.assert_array_equal(ret.ndarray, np.argwhere(narr == 10))

    def test_where(self):
        cases = [
            ("1d_contiguous", solvcon.SimpleArrayUint64,
             np.arange(10, dtype='uint64'), 5),
            ('2d_float16', solvcon.SimpleArrayFloat16,
             np.arange(6, dtype='float16').reshape(2, 3), 3),
            ('2d_contiguous', solvcon.SimpleArrayFloat64,
             np.arange(12, dtype='float64').reshape(3, 4), 6),
            ('3d_contiguous', solvcon.SimpleArrayInt32,
             np.arange(24, dtype='int32').reshape(2, 3, 4), 12),
            ('4d_contiguous', solvcon.SimpleArrayFloat32,
             np.arange(120, dtype='float32').reshape(2, 3, 4, 5), 60)
        ]

        for name, sarr_type, narr, scalar in cases:
            with self.subTest(name=name):
                cond_narr = (narr < scalar)
                x_narr = (narr + 1)
                y_narr = (narr * 10)

                cond_sarr = solvcon.SimpleArrayBool(array=cond_narr)
                x_sarr = sarr_type(array=x_narr)
                y_sarr = sarr_type(array=y_narr)

                np.testing.assert_array_equal(
                    ((cond_sarr).where(x_sarr, y_sarr)).ndarray,
                    np.where(cond_narr, x_narr, y_narr)
                )

        with self.subTest(name='non_contiguous'):
            narr = np.arange(24, dtype='float64').reshape(4, 6)

            cond_view = (narr < 12)[::2, ::2]
            x_view = (narr + 1)[::2, ::2]
            y_view = (narr * 10)[::2, ::2]

            cond_sarr = solvcon.SimpleArrayBool(array=cond_view)
            x_sarr = solvcon.SimpleArrayFloat64(array=x_view)
            y_sarr = solvcon.SimpleArrayFloat64(array=y_view)

            np.testing.assert_array_equal(
                ((cond_sarr).where(x_sarr, y_sarr)).ndarray,
                np.where(cond_view, x_view, y_view)
            )

        with self.subTest(name='mixed_c_and_f_contiguous'):
            narr = np.arange(24, dtype='float32').reshape(4, 3, 2)
            cond_narr = (narr < 12).copy(order='C')
            x_narr = (narr + 1).copy(order='C')
            y_narr = (narr * 10).copy(order='F')

            cond_sarr = solvcon.SimpleArrayBool(array=cond_narr)
            x_sarr = solvcon.SimpleArrayFloat32(array=x_narr)
            y_sarr = solvcon.SimpleArrayFloat32(array=y_narr)

            self.assertTrue(cond_sarr.is_c_contiguous)
            self.assertTrue(x_sarr.is_c_contiguous)
            self.assertTrue(y_sarr.is_f_contiguous)
            self.assertFalse(x_sarr.is_f_contiguous)
            self.assertFalse(y_sarr.is_c_contiguous)

            np.testing.assert_array_equal(
                ((cond_sarr).where(x_sarr, y_sarr)).ndarray,
                np.where(cond_narr, x_narr, y_narr)
            )

        with self.subTest(name='ghost'):
            narr = np.arange(24, dtype='float32').reshape(4, 3, 2)
            cond_narr = (narr < 12)
            x_narr = (narr + 1)
            y_narr = (narr * 10)

            cond_sarr = solvcon.SimpleArrayBool(array=cond_narr)
            x_sarr = solvcon.SimpleArrayFloat32(array=x_narr)
            y_sarr = solvcon.SimpleArrayFloat32(array=y_narr)

            cond_sarr.nghost = 1
            x_sarr.nghost = 1
            y_sarr.nghost = 1

            np.testing.assert_array_equal(
                ((cond_sarr).where(x_sarr, y_sarr)).ndarray,
                np.where(cond_narr, x_narr, y_narr)
            )

        with self.subTest(name='non_bool_condition'):
            sarr1 = solvcon.SimpleArrayInt32((2, 3), value=1)
            with self.assertRaisesRegex(
                AttributeError, r"has no attribute 'where'"
            ):
                sarr1.where(sarr1, sarr1.add(1))

        with self.subTest(name='shape_mismatch'):
            cond = solvcon.SimpleArrayBool((1, 3), value=True)
            sarr2 = solvcon.SimpleArrayInt32((1, 2), value=2)
            sarr3 = solvcon.SimpleArrayInt32((1, 2), value=3)
            with self.assertRaisesRegex(
                ValueError,
                r"SimpleArray::where\(\): shape mismatch: "
                r"condition=\(1, 3\) x=\(1, 2\) y=\(1, 2\)"
            ):
                cond.where(sarr2, sarr3)


class SimpleArrayPlexTC(unittest.TestCase):

    def test_SimpleArrayPlex_constructor(self):
        # 1. shape constructor
        dtype_list = [
            "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
            "int64", "uint64", "float32", "float64"
        ]
        for dtype in dtype_list:
            solvcon.SimpleArray((2, 3, 4), dtype=dtype)

        # 2. shape and value constructor
        solvcon.SimpleArray((2, 3, 4), dtype="bool", value=True)
        with self.assertRaisesRegex(
                TypeError,
                r"Data type mismatch, expected Python bool"
        ):
            solvcon.SimpleArray((2, 3, 4), dtype="bool", value=3.3)

        dtype_list_int = [
            "int8", "uint8", "int16", "uint16", "int32", "uint32",
            "int64", "uint64"
        ]
        for dtype in dtype_list_int:
            solvcon.SimpleArray((2, 3, 4), dtype=dtype, value=3)
            with self.assertRaisesRegex(
                    TypeError,
                    r"Data type mismatch, expected Python int"
            ):
                solvcon.SimpleArray((2, 3, 4), dtype=dtype, value=3.3)

        dtype_list_float = ["float32", "float64"]
        for dtype in dtype_list_float:
            solvcon.SimpleArray((2, 3, 4), dtype=dtype, value=3.0)
            with self.assertRaisesRegex(
                    TypeError,
                    r"Data type mismatch, expected Python float"
            ):
                solvcon.SimpleArray((2, 3, 4), dtype=dtype, value=3)

        # 3. np.ndarray constructor
        # exclude bool, since it cannot use np.arange
        dtype_list_no_bool = [
            "int8", "uint8", "int16", "uint16", "int32", "uint32",
            "int64", "uint64", "float32", "float64"
        ]
        for dtype in dtype_list_no_bool:
            ndarr = np.arange(2 * 3 * 4, dtype=dtype)
            solvcon.SimpleArray(ndarr)
        boolean_array = np.array([True, False, True], dtype='bool')
        solvcon.SimpleArray(boolean_array)

    def test_SimpleArray_clone(self):
        sarr = solvcon.SimpleArray((2, 3, 4), value=2.0, dtype='float64')
        sarr_ref = sarr
        sarr_clone = sarr.clone()

        self.assertTrue(sarr_ref is sarr)
        ref_ndarr = sarr_ref.typed.ndarray[...]
        ndarr = sarr.typed.ndarray[...]
        np.testing.assert_equal(ref_ndarr, ndarr)

        self.assertFalse(sarr_clone is sarr)
        clone_ndarr = sarr_clone.typed.ndarray[...]
        ndarr = sarr.typed.ndarray[...]
        np.testing.assert_equal(clone_ndarr, ndarr)

        sarr[0, 0, 3] = 3.0
        self.assertEqual(sarr_ref[0, 0, 3], 3.0)
        self.assertEqual(sarr_clone[0, 0, 3], 2.0)

    def test_SimpleArrayPlex_buffer(self):
        magic_number = 3.1415
        sarr = solvcon.SimpleArray(
            (2, 3, 4), value=magic_number, dtype='float64')
        ndarr = np.array(sarr, copy=False)
        self.assertEqual((2, 3, 4), ndarr.shape)
        self.assertEqual((ndarr == magic_number).all(), True)

    def test_SimpleArrayPlex_get_item(self):
        magic_number = 3.1415
        sarr = solvcon.SimpleArray(
            (2, 3, 4), value=magic_number, dtype='float64')
        self.assertEqual(sarr[1, 2, 3], magic_number)

    def test_SimpleArrayPlex_properties(self):
        magic_number = 3.1415
        shape = (2, 3, 4)
        sarr = solvcon.SimpleArray(shape, value=magic_number, dtype='float64')

        self.assertEqual(sarr.nbytes, 2 * 3 * 4 * 8)
        self.assertEqual(sarr.size, 2 * 3 * 4)
        self.assertEqual(sarr.itemsize, 8)
        self.assertEqual(sarr.stride, (12, 4, 1))
        self.assertEqual(len(sarr), 2 * 3 * 4)  # number of elements
        self.assertEqual(sarr.nbody, 2 - 0)
        self.assertEqual(sarr.has_ghost, False)
        self.assertEqual(sarr.nghost, 0)

    def test_minmaxsum(self):
        sarr = solvcon.SimpleArray((2, 4), value=10.0, dtype='float64')

        self.assertEqual(sarr.sum(), 10.0 * 2 * 4)
        self.assertEqual(sarr.min(), 10.0)
        self.assertEqual(sarr.max(), 10.0)
        sarr.fill(1.0)
        self.assertEqual(sarr.sum(), 1.0 * 2 * 4)
        self.assertEqual(sarr.min(), 1.0)
        self.assertEqual(sarr.max(), 1.0)
        sarr[1, 0] = 9.2
        sarr[0, 3] = -2.3
        self.assertEqual(sarr.min(), -2.3)
        self.assertEqual(sarr.max(), 9.2)

    def test_abs(self):
        sarr = solvcon.SimpleArray((3, 2), value=-2, dtype='int64')
        self.assertEqual(sarr.sum(), -2 * 3 * 2)
        sarr = sarr.abs()
        self.assertEqual(sarr.sum(), 2 * 3 * 2)

    def test_SimpleArrayPlex_set_item_simple(self):
        # just test if the SimpleArrayPlex works
        # more detailed tests are in SimpleArrayBasicTC
        magic_number = 1214

        sarr = solvcon.SimpleArray(20, dtype="uint32")
        sarr[7] = magic_number
        self.assertEqual(sarr[7], magic_number)

        magic_number = 12141618
        sarr = solvcon.SimpleArray((2, 3, 4), dtype="uint64")
        sarr[1, 2, 3] = magic_number
        self.assertEqual(sarr[1, 2, 3], magic_number)

    def test_SimpleArrayPlex_set_item_ellipse(self):
        # just test if the SimpleArrayPlex works
        # more detailed tests are in SimpleArrayBasicTC
        sarr = solvcon.SimpleArray((2, 3, 4), dtype="float64")
        ndarr = np.arange(
            (4 * 2) * (3 * 3) * (2 * 4), dtype='float64').reshape(
            (4 * 2, 3 * 3, 2 * 4))

        stride_arr = ndarr[::4, ::3, ::2]

        # point to the same data
        self.assertEqual(ndarr.__array_interface__['data'],
                         stride_arr.__array_interface__['data'])

        sarr[...] = stride_arr[...]

        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.assertEqual(stride_arr[i, j, k], sarr[i, j, k])

    # maps dtype with (typed class, typed class name, numpy dtype)
    _DTINFO = {
        "bool": (solvcon.SimpleArrayBool,
                 "_solvcon.SimpleArrayBool", np.bool_),
        "int8": (solvcon.SimpleArrayInt8,
                 "_solvcon.SimpleArrayInt8", np.int8),
        "int16": (solvcon.SimpleArrayInt16,
                  "_solvcon.SimpleArrayInt16", np.int16),
        "int32": (solvcon.SimpleArrayInt32,
                  "_solvcon.SimpleArrayInt32", np.int32),
        "int64": (solvcon.SimpleArrayInt64,
                  "_solvcon.SimpleArrayInt64", np.int64),
        "uint8": (solvcon.SimpleArrayUint8,
                  "_solvcon.SimpleArrayUint8", np.uint8),
        "uint16": (solvcon.SimpleArrayUint16,
                   "_solvcon.SimpleArrayUint16", np.uint16),
        "uint32": (solvcon.SimpleArrayUint32,
                   "_solvcon.SimpleArrayUint32", np.uint32),
        "uint64": (solvcon.SimpleArrayUint64,
                   "_solvcon.SimpleArrayUint64", np.uint64),
        "float32": (solvcon.SimpleArrayFloat32,
                    "_solvcon.SimpleArrayFloat32", np.float32),
        "float64": (solvcon.SimpleArrayFloat64,
                    "_solvcon.SimpleArrayFloat64", np.float64),
        "complex64": (solvcon.SimpleArrayComplex64,
                      "_solvcon.SimpleArrayComplex64",
                      np.complex64),
        "complex128": (solvcon.SimpleArrayComplex128,
                       "_solvcon.SimpleArrayComplex128",
                       np.complex128),
    }

    def test_SimpleArrayPlex_uniform_type(self):
        arrays = {
            dtype: solvcon.SimpleArray((2, 3, 4), dtype=dtype)
            for dtype in self._DTINFO
        }
        first = next(iter(arrays.values()))
        for dtype, arr in arrays.items():
            with self.subTest(dtype=dtype):
                self.assertTrue(type(arr) is type(first))
                self.assertEqual(str(type(arr)),
                                 "<class '_solvcon.SimpleArray'>")

    def test_SimpleArrayPlex_cast_to_typed(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported datatype'):
            solvcon.SimpleArray.typed_class('invalid')
        for dtype, (_, typed_name, np_dtype) in self._DTINFO.items():
            with self.subTest(dtype=dtype):
                plex = solvcon.SimpleArray((2, 3, 4), dtype=dtype)
                typed = plex.typed
                self.assertIs(solvcon.SimpleArray.typed_class(dtype),
                              type(typed))
                self.assertEqual(str(type(typed)),
                                 "<class '{}'>".format(typed_name))
                self.assertEqual(typed.ndarray.dtype, np_dtype)

    def test_SimpleArrayPlex_cast_dtype_mismatch(self):
        # Constructing a typed array from an ndarray whose
        # dtype doesn't match must raise RuntimeError.
        mismatch_cases = [
            ("bool", solvcon.SimpleArrayFloat64),
            ("int8", solvcon.SimpleArrayUint8),
            ("int16", solvcon.SimpleArrayInt32),
            ("int32", solvcon.SimpleArrayFloat64),
            ("int64", solvcon.SimpleArrayUint64),
            ("uint8", solvcon.SimpleArrayInt8),
            ("uint16", solvcon.SimpleArrayUint32),
            ("uint32", solvcon.SimpleArrayInt32),
            ("uint64", solvcon.SimpleArrayFloat64),
            ("float32", solvcon.SimpleArrayFloat64),
            ("float64", solvcon.SimpleArrayInt32),
            ("complex64", solvcon.SimpleArrayComplex128),
            ("complex128", solvcon.SimpleArrayFloat64),
        ]
        for dtype, wrong_cls in mismatch_cases:
            with self.subTest(dtype=dtype):
                plex = solvcon.SimpleArray((2, 3, 4), dtype=dtype)
                ndarr = np.array(plex, copy=False)
                with self.assertRaisesRegex(RuntimeError, r"dtype mismatch"):
                    wrong_cls(array=ndarr)

    def test_SimpleArrayPlex_typed_roundtrip(self):
        # Seed values for each dtype to fill the SimpleArray with, so that
        # we can check that the data survives the roundtrip.
        seed = {
            "bool": True,
            "int8": 7, "int16": 7, "int32": 7, "int64": 7,
            "uint8": 7, "uint16": 7, "uint32": 7, "uint64": 7,
            "float32": 1.5, "float64": 1.5,
            "complex64": 1.5 + 2.5j, "complex128": 1.5 + 2.5j,
        }
        for dtype, (_, typed_name, np_dtype) in self._DTINFO.items():
            with self.subTest(dtype=dtype):
                source = np.full((2, 3, 4), seed[dtype], dtype=np_dtype)
                plex = solvcon.SimpleArray(source)
                typed = plex.typed
                plex2 = typed.plex

                self.assertEqual(str(type(plex)),
                                 "<class '_solvcon.SimpleArray'>")
                self.assertEqual(str(type(typed)),
                                 "<class '{}'>".format(typed_name))
                self.assertEqual(str(type(plex2)),
                                 "<class '_solvcon.SimpleArray'>")

                # Data survives the SimpleArray -> typed -> SimpleArray
                # roundtrip.
                self.assertEqual(plex2[0, 0, 0], typed[0, 0, 0])

    def test_SimpleArrayPlex_typed_preserves_data(self):
        # Test non-complex dtypes using value= constructor
        value_cases = {
            "bool": True,
            "int8": 7, "int16": 7, "int32": 7, "int64": 7,
            "uint8": 7, "uint16": 7, "uint32": 7, "uint64": 7,
            "float32": 1.5, "float64": 3.14,
        }
        for dtype, value in value_cases.items():
            with self.subTest(dtype=dtype):
                plex = solvcon.SimpleArray((4,), dtype=dtype, value=value)
                typed = plex.typed
                for i in range(4):
                    self.assertEqual(typed[i], value)

        # Complex dtypes: plex value= constructor does not
        # accept Python complex, use ndarray constructor
        for np_dtype in (np.complex64, np.complex128):
            with self.subTest(dtype=str(np_dtype)):
                ndarr = np.full((4,), 1.5 + 2.5j, dtype=np_dtype)
                plex = solvcon.SimpleArray(ndarr)
                typed = plex.typed
                for i in range(4):
                    self.assertEqual(complex(typed[i]), 1.5 + 2.5j)

    def test_SimpleArrayPlex_typed_from_typed_constructor(self):
        for dtype, (cls, typed_name, _) in self._DTINFO.items():
            with self.subTest(dtype=dtype):
                # typed array built from constructor
                direct = cls((2, 3, 4))
                # typed array obtained via plex.typed
                via_plex = solvcon.SimpleArray((2, 3, 4), dtype=dtype).typed
                self.assertTrue(type(direct) is type(via_plex))
                self.assertEqual(str(type(direct)),
                                 "<class '{}'>".format(typed_name))
                self.assertEqual(str(type(via_plex)),
                                 "<class '{}'>".format(typed_name))


class SimpleArrayPlexAlignmentTC(unittest.TestCase):

    def test_default_alignment(self):
        array = solvcon.SimpleArray((2, 3, 4), dtype='float64')
        self.assertEqual(0, array.alignment)
        self.assertEqual((2, 3, 4), array.typed.shape)

    def test_alignment_creation(self):
        array = solvcon.SimpleArray((4, 4), dtype='float64', alignment=16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((4, 4), array.typed.shape)

        array = solvcon.SimpleArray((8, 8), dtype='float64', alignment=32)
        self.assertEqual(32, array.alignment)
        self.assertEqual((8, 8), array.typed.shape)

        array = solvcon.SimpleArray((16, 8), dtype='float64', alignment=64)
        self.assertEqual(64, array.alignment)
        self.assertEqual((16, 8), array.typed.shape)

    def test_alignment_with_value_initialization(self):
        array = solvcon.SimpleArray((4, 4), value=3.14159, dtype='float64')
        self.assertEqual(0, array.alignment)
        self.assertEqual((4, 4), array.typed.shape)
        self.assertEqual(3.14159, array[0, 0])

        array = solvcon.SimpleArray((4, 4), value=2.71828,
                                    dtype='float64', alignment=16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((4, 4), array.typed.shape)
        self.assertEqual(2.71828, array[0, 0])

    def test_alignment_validation_valid_values(self):
        solvcon.SimpleArray((4, 4), dtype='float64', alignment=16)
        solvcon.SimpleArray((8, 8), dtype='float64', alignment=32)
        solvcon.SimpleArray((16, 8), dtype='float64', alignment=64)

    def test_alignment_validation_invalid_values(self):
        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: "
                "alignment must be 0, 16, 32, or 64, but got 17"
        ):
            solvcon.SimpleArray((4, 4), dtype='float64', alignment=17)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: "
                "alignment must be 0, 16, 32, or 64, but got 100"
        ):
            solvcon.SimpleArray((4, 4), dtype='float64', alignment=100)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::ConcreteBuffer: "
                "alignment must be 0, 16, 32, or 64, but got 128"
        ):
            solvcon.SimpleArray((16, 16), dtype='float64', alignment=128)

    def test_alignment_size_validation(self):
        solvcon.SimpleArray((2, 2), dtype='float64', alignment=32)
        solvcon.SimpleArray((4, 4), dtype='float64', alignment=64)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: "
                "size .* must be a multiple of alignment 16"
        ):
            solvcon.SimpleArray((5, 1), dtype='float64', alignment=16)

        with self.assertRaisesRegex(
                ValueError,
                "ConcreteBuffer::allocate: "
                "size .* must be a multiple of alignment 32"
        ):
            solvcon.SimpleArray((3, 5), dtype='float64', alignment=32)

    def test_alignment_with_operations(self):
        array1 = solvcon.SimpleArray((4, 4), dtype='float64', alignment=16)
        array2 = solvcon.SimpleArray((4, 4), dtype='float64', alignment=32)

        self.assertEqual(16, array1.alignment)
        self.assertEqual(32, array2.alignment)

        array1.fill(5.0)
        array2.fill(10.0)

        self.assertEqual(5.0, array1[0, 0])
        self.assertEqual(10.0, array2[0, 0])

        self.assertEqual(5.0 * 16, array1.sum())
        self.assertEqual(10.0 * 16, array2.sum())

    def test_alignment_with_ndarray_conversion(self):
        array = solvcon.SimpleArray((4, 4), dtype='float64', alignment=16)
        self.assertEqual(16, array.alignment)

        ndarr = np.array(array, copy=False)
        self.assertEqual((4, 4), ndarr.shape)
        self.assertEqual(np.float64, ndarr.dtype)

        array[0, 0] = 42.0
        self.assertEqual(42.0, ndarr[0, 0])

    def test_alignment_with_clone(self):
        array = solvcon.SimpleArray((4, 4), value=3.14,
                                    dtype='float64', alignment=32)
        self.assertEqual(32, array.alignment)
        self.assertEqual(3.14, array[0, 0])

        cloned = array.clone()
        self.assertEqual(32, cloned.alignment)
        self.assertEqual((4, 4), cloned.typed.shape)
        self.assertEqual(3.14, cloned[0, 0])

        array[0, 0] = 99.9
        self.assertEqual(99.9, array[0, 0])
        self.assertEqual(3.14, cloned[0, 0])

    def test_alignment_int32_array(self):
        array = solvcon.SimpleArray((8, 8), dtype='int32', alignment=16)
        self.assertEqual(16, array.alignment)
        self.assertEqual((8, 8), array.typed.shape)

        array.fill(42)
        self.assertEqual(42, array[0, 0])
        self.assertEqual(42 * 64, array.sum())

    def test_alignment_uint64_array(self):
        array = solvcon.SimpleArray((4, 8), dtype='uint64', alignment=32)
        self.assertEqual(32, array.alignment)
        self.assertEqual((4, 8), array.typed.shape)

        array.fill(100)
        self.assertEqual(100, array[0, 0])
        self.assertEqual(100 * 32, array.sum())

    def test_alignment_with_different_shapes(self):
        array1d = solvcon.SimpleArray((32,), dtype='float64', alignment=16)
        self.assertEqual(16, array1d.alignment)
        self.assertEqual((32,), array1d.typed.shape)

        array2d = solvcon.SimpleArray((4, 8), dtype='float64', alignment=32)
        self.assertEqual(32, array2d.alignment)
        self.assertEqual((4, 8), array2d.typed.shape)

        array3d = solvcon.SimpleArray((2, 4, 4), dtype='float64', alignment=64)
        self.assertEqual(64, array3d.alignment)
        self.assertEqual((2, 4, 4), array3d.typed.shape)

    def test_alignment_multiple_datatypes(self):
        dtype_list = ['int8', 'int16', 'int32', 'int64', 'uint8',
                      'uint16', 'uint32', 'uint64', 'float32', 'float64']

        for dtype in dtype_list:
            array = solvcon.SimpleArray((4, 4), dtype=dtype, alignment=16)
            self.assertEqual(16, array.alignment)

            array = solvcon.SimpleArray((8, 8), dtype=dtype, alignment=32)
            self.assertEqual(32, array.alignment)

            array = solvcon.SimpleArray((16, 8), dtype=dtype, alignment=64)
            self.assertEqual(64, array.alignment)


class BufferToListTC(unittest.TestCase):

    def test_typed_array(self):
        """Convert a typed float64 array to nested lists."""
        expected = [[1.5, -2.0], [0.0, 3.25]]
        source = np.array(expected, dtype='float64')
        array = solvcon.SimpleArrayFloat64(array=source)
        self.assertEqual(array.tolist(), expected)
        self.assertEqual(array[:, 0].tolist(), [1.5, 0.0])

    def test_type_erased_array(self):
        """Convert a type-erased float64 array to nested lists."""
        expected = [[1.5, -2.0], [0.0, 3.25]]
        source = np.array(expected, dtype='float64')
        array = solvcon.SimpleArray(array=source)
        self.assertEqual(array.tolist(), expected)
        self.assertEqual(array[:, 0].tolist(), [1.5, 0.0])

    def test_collector(self):
        """Convert appended float64 collector values to a Python list."""
        expected = [1.5, -2.0, 0.0, 3.25]
        collector = solvcon.SimpleCollectorFloat64()
        for value in expected:
            collector.push_back(value)
        self.assertEqual(collector.tolist(), expected)


class SimpleCollectorTC(unittest.TestCase):

    def test_construct(self):
        ct = solvcon.SimpleCollectorFloat64(10)
        self.assertEqual(10, ct.capacity)
        self.assertEqual(10, len(ct))

        ct = solvcon.SimpleCollectorFloat64()
        self.assertEqual(0, ct.capacity)
        self.assertEqual(0, len(ct))

        with self.assertRaisesRegex(
                IndexError,
                "SimpleCollector: index 0 is out of bounds with size 0"
        ):
            ct[0]

        ct.reserve(6)
        self.assertEqual(6, ct.capacity)
        self.assertEqual(0, len(ct))  # size unchanged

        with self.assertRaisesRegex(
                IndexError,
                "SimpleCollector: index 0 is out of bounds with size 0"
        ):
            ct[0]

        ct.expand(6)
        self.assertEqual(6, ct.capacity)
        self.assertEqual(6, len(ct))  # size changed

        ct[5]  # should not raise an exception
        with self.assertRaisesRegex(
                IndexError,
                "SimpleCollector: index 6 is out of bounds with size 6"
        ):
            ct[6]

        # initialize
        for it in range(6):
            ct[it] = it

        arr = ct.as_array()
        self.assertEqual(6, len(arr))
        self.assertEqual(list(range(6)), list(arr))

        # prove ct and arr share memory
        for it in range(6):
            ct[it] = it + 10
        self.assertEqual(list(it + 10 for it in range(6)), list(ct))

    def test_construct_complex(self):
        for cls, value_type in (
                (solvcon.SimpleCollectorComplex64, solvcon.complex64),
                (solvcon.SimpleCollectorComplex128, solvcon.complex128),
        ):
            ct = cls(2)
            self.assertEqual(2, ct.capacity)
            self.assertEqual(2, len(ct))

            ct[0] = value_type(1.0, 2.0)
            self.assertEqual(value_type(1.0, 2.0), ct[0])

            ct.push_back(value_type(3.0, 4.0))
            self.assertEqual(3, len(ct))
            self.assertEqual(value_type(3.0, 4.0), ct[2])

    def test_push_back(self):
        # Starting from 0.
        ct = solvcon.SimpleCollectorFloat64()
        self.assertEqual(0, ct.capacity)
        self.assertEqual(0, len(ct))

        ct.push_back(3.14159)
        self.assertEqual(1, ct.capacity)
        self.assertEqual(1, len(ct))
        self.assertEqual(ct[0], 3.14159)

        ct.push_back(3.14159 * 2)
        self.assertEqual(2, ct.capacity)
        self.assertEqual(2, len(ct))
        self.assertEqual(ct[1], 3.14159 * 2)

        ct.push_back(3.14159 * 3)
        self.assertEqual(4, ct.capacity)
        self.assertEqual(3, len(ct))
        self.assertEqual(ct[2], 3.14159 * 3)

        for it in range(10):
            ct.push_back(3.14159 * (3 + it + 1))
            self.assertEqual(3 + it + 1, len(ct))
            self.assertEqual(ct[3 + it], 3.14159 * (3 + it + 1))

        # Starting from non-zero and not power of 2.
        ct = solvcon.SimpleCollectorFloat64(10)
        self.assertEqual(10, ct.capacity)
        self.assertEqual(10, len(ct))

        ct.push_back(3.14159 * 4)
        self.assertEqual(20, ct.capacity)  # double capacity but not power of 2
        self.assertEqual(11, len(ct))
        self.assertEqual(ct[10], 3.14159 * 4)

    def test_alignment_validation(self):
        # Valid alignments: 0, 16, 32, 64
        ct = solvcon.SimpleCollectorFloat64(16, 16)
        self.assertEqual(16, ct.alignment)

        ct = solvcon.SimpleCollectorFloat64(32, 32)
        self.assertEqual(32, ct.alignment)

        ct = solvcon.SimpleCollectorFloat64(64, 64)
        self.assertEqual(64, ct.alignment)

        ct = solvcon.SimpleCollectorFloat64(16, 0)
        self.assertEqual(0, ct.alignment)

        # Invalid alignments
        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::BufferExpander: alignment must be 0, 16, 32, or 64, but got 8"  # noqa E501
        ):
            solvcon.SimpleCollectorFloat64(16, 8)

        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::BufferExpander: alignment must be 0, 16, 32, or 64, but got 128"  # noqa E501
        ):
            solvcon.SimpleCollectorFloat64(128, 128)

    def test_alignment_size_validation(self):
        # Size must be a multiple of alignment
        ct = solvcon.SimpleCollectorFloat64(0, 16)
        self.assertEqual(16, ct.alignment)

        ct = solvcon.SimpleCollectorFloat64(16, 16)
        self.assertEqual(16, len(ct))

        ct = solvcon.SimpleCollectorFloat64(32, 16)
        self.assertEqual(32, len(ct))

        ct = solvcon.SimpleCollectorFloat64(64, 32)
        self.assertEqual(64, len(ct))

        # Invalid sizes (not multiple of alignment)
        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            solvcon.SimpleCollectorFloat64(17, 16)

        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::allocate: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            solvcon.SimpleCollectorFloat64(31, 32)

    def test_alignment_with_reserve(self):
        # Test that reserve maintains alignment
        ct = solvcon.SimpleCollectorFloat64(16, 16)
        self.assertEqual(16, ct.capacity)

        # Reserve with aligned size
        ct.reserve(32)
        self.assertEqual(32, ct.capacity)

        # Verify alignment is maintained
        self.assertEqual(16, ct.alignment)

        # Reserve with non-aligned size should fail
        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::allocate: size .* must be a multiple of alignment 16"  # noqa E501
        ):
            ct.reserve(33)

        ct = solvcon.SimpleCollectorFloat64(0, 32)  # start from 0 capacity
        self.assertEqual(0, ct.capacity)
        self.assertEqual(32, ct.alignment)
        ct.reserve(64)
        self.assertEqual(64, ct.capacity)

    def test_alignment_with_push_back(self):
        # Test that push_back works with alignment
        ct = solvcon.SimpleCollectorFloat64(16, 16)
        self.assertEqual(16, len(ct))
        self.assertEqual(16, ct.capacity)

        # Push back should expand with aligned size
        ct.push_back(3.14159)
        self.assertEqual(17, len(ct))
        # Capacity should be doubled and remain aligned (32 elements = 256 bytes aligned to 16)  # noqa E501
        self.assertEqual(32, ct.capacity)

        # Verify alignment is maintained
        self.assertEqual(16, ct.alignment)

    def test_alignment_preserved_in_as_array(self):
        ct = solvcon.SimpleCollectorFloat64(16, 32)
        self.assertEqual(32, ct.alignment)
        self.assertEqual(16, len(ct))

        for it in range(16):
            ct[it] = it * 3.14

        arr = ct.as_array()
        self.assertEqual(16, len(arr))
        self.assertEqual(32, arr.alignment)

        for it in range(16):
            self.assertEqual(it * 3.14, arr[it])

    def test_clear(self):
        # Clear an empty collector.
        ct = solvcon.SimpleCollectorFloat64()
        self.assertEqual(0, ct.capacity)
        self.assertEqual(0, len(ct))
        ct.clear()
        self.assertEqual(0, ct.capacity)
        self.assertEqual(0, len(ct))

        # Clear a collector with data from push_back.
        ct = solvcon.SimpleCollectorFloat64()
        for it in range(5):
            ct.push_back(it * 1.1)
        self.assertEqual(5, len(ct))
        old_capacity = ct.capacity
        self.assertGreater(old_capacity, 0)

        ct.clear()
        self.assertEqual(0, len(ct))
        self.assertEqual(old_capacity, ct.capacity)  # capacity preserved

        # After clear, accessing index 0 should raise.
        with self.assertRaisesRegex(
                IndexError,
                "SimpleCollector: index 0 is out of bounds with size 0"
        ):
            ct[0]

        # Can push_back again after clear.
        ct.push_back(42.0)
        self.assertEqual(1, len(ct))
        self.assertEqual(42.0, ct[0])
        self.assertEqual(old_capacity, ct.capacity)  # capacity still preserved

        # Clear a collector created with initial size.
        ct = solvcon.SimpleCollectorFloat64(10)
        self.assertEqual(10, len(ct))
        self.assertEqual(10, ct.capacity)
        ct.clear()
        self.assertEqual(0, len(ct))
        self.assertEqual(10, ct.capacity)

    def test_clear_with_alignment(self):
        ct = solvcon.SimpleCollectorFloat64(16, 16)
        self.assertEqual(16, ct.alignment)
        self.assertEqual(16, len(ct))

        ct.clear()
        self.assertEqual(0, len(ct))
        self.assertEqual(16, ct.capacity)
        self.assertEqual(16, ct.alignment)  # alignment preserved

    def test_clear_after_as_array(self):
        ct = solvcon.SimpleCollectorFloat64()
        for it in range(5):
            ct.push_back(it * 1.1)
        self.assertEqual(5, len(ct))

        arr = ct.as_array()
        self.assertEqual(5, len(arr))
        for it in range(5):
            self.assertEqual(it * 1.1, arr[it])

        # Clearing the collector resets its size but keeps its capacity,
        # and the SimpleArray returned earlier retains its data.
        old_capacity = ct.capacity
        ct.clear()
        self.assertEqual(0, len(ct))
        self.assertEqual(old_capacity, ct.capacity)
        self.assertEqual(5, len(arr))
        for it in range(5):
            self.assertEqual(it * 1.1, arr[it])

        empty = ct.as_array()
        self.assertEqual((0,), empty.shape)
        self.assertEqual([], empty.ndarray.tolist())
        self.assertEqual(old_capacity, ct.capacity)

        # Collector can be reused after clear.
        ct.push_back(42.0)
        self.assertEqual(1, len(ct))
        self.assertEqual(42.0, ct[0])

        reused = ct.as_array()
        self.assertEqual((1,), reused.shape)
        self.assertEqual([42.0], reused.ndarray.tolist())
        self.assertTrue(np.shares_memory(arr.ndarray, reused.ndarray))
        self.assertEqual((0,), empty.shape)

    def test_as_array_after_shrink(self):
        classes = (solvcon.SimpleCollectorInt32,
                   solvcon.SimpleCollectorFloat64)
        for cls, length, alignment in itertools.product(
                classes, (0, 1, 3), (0, 16)):
            with self.subTest(cls=cls, length=length, alignment=alignment):
                collector = cls(4, alignment)
                for index in range(4):
                    collector[index] = index
                original = collector.as_array()

                collector.expand(length)
                result = collector.as_array()

                self.assertEqual((length,), result.shape)
                self.assertEqual(list(range(length)), result.ndarray.tolist())
                self.assertEqual(alignment, result.alignment)
                self.assertEqual(4, collector.capacity)
                self.assertEqual((4,), original.shape)
                self.assertEqual(list(range(4)), original.ndarray.tolist())
                if length:
                    self.assertTrue(np.shares_memory(
                        original.ndarray, result.ndarray))

    def test_alignment_preserved_in_as_concrete(self):
        ep = solvcon.BufferExpander(128, 16)
        self.assertEqual(16, ep.alignment)
        self.assertEqual(128, len(ep))

        for it in range(128):
            ep[it] = it

        cbuf = ep.as_concrete()
        self.assertEqual(128, len(cbuf))
        self.assertEqual(16, cbuf.alignment)

        for it in range(128):
            self.assertEqual(it, cbuf[it])

    def test_alignment_preserved_in_as_concrete_with_capacity(self):
        ep = solvcon.BufferExpander(64, 32)
        self.assertEqual(32, ep.alignment)
        self.assertEqual(64, len(ep))

        for it in range(64):
            ep[it] = it

        cbuf = ep.as_concrete(128)
        self.assertEqual(128, len(cbuf))
        self.assertEqual(32, cbuf.alignment)

        for it in range(64):
            self.assertEqual(it, cbuf[it])

    def test_alignment_validation_in_as_concrete(self):
        ep = solvcon.BufferExpander(64, 32)
        self.assertEqual(32, ep.alignment)

        with self.assertRaisesRegex(
                ValueError,
                "BufferExpander::as_concrete: size .* must be a multiple of alignment 32"  # noqa E501
        ):
            ep.as_concrete(100)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
