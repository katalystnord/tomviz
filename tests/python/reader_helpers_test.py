"""Helpers for file readers: images with tilt angles and metadata, and
metadata carried through to operators and back."""

import numpy as np
import pytest

from tomviz import _boundary
from tomviz.io import Frames, image_from_array, image_from_frames


def test_frames_become_a_tilt_series():
    frames = np.arange(4 * 3 * 5, dtype=np.uint16).reshape(4, 3, 5)
    image = image_from_frames(frames, (0.25, 0.5), angles=[0, 1, 2, 3])
    ds = _boundary.wrap_vtk_image(image, legacy=True)
    assert ds.active_scalars.shape == (3, 5, 4)
    np.testing.assert_array_equal(ds.active_scalars[:, :, 2], frames[2])
    np.testing.assert_array_equal(ds.tilt_angles, [0, 1, 2, 3])
    assert tuple(ds.spacing) == (0.25, 0.5, 1.0)
    assert ds.active_scalars.dtype == np.uint16


def test_wrong_number_of_angles_is_refused():
    with pytest.raises(ValueError, match='3 tilt angles for 4'):
        image_from_frames(np.zeros((4, 2, 2)), angles=[0, 1, 2])


def test_metadata_reaches_operators_and_comes_back():
    image = image_from_array(np.zeros((2, 2, 2), np.float32),
                             metadata={'geometry': {'sod': 66.0}})
    ds = _boundary.wrap_vtk_image(image)
    assert ds.metadata == {'geometry': {'sod': 66.0}}
    ds.metadata['geometry']['sdd'] = np.float64(199.0)
    ds.metadata['angles'] = np.array([0.0, 1.5])
    _boundary.flush_dataset(ds, image)
    assert _boundary.get_metadata(image) == {
        'geometry': {'sod': 66.0, 'sdd': 199.0}, 'angles': [0.0, 1.5]}


def test_unreadable_metadata_is_ignored():
    image = image_from_array(np.zeros((2, 2, 2), np.float32))
    assert _boundary.get_metadata(image) == {}
    _boundary.set_metadata(image, {'x': 1})
    image.GetFieldData().GetAbstractArray('tomviz_metadata').SetValue(
        0, 'not json')
    assert _boundary.get_metadata(image) == {}


def test_frames_are_copied_once_straight_into_vtk():
    # Readers peaked at 3x the data: the frames, a Fortran-order numpy
    # copy and a deep copy of that into VTK. Now the one copy goes into
    # the VTK array (not seen by tracemalloc), with no numpy temporary.
    import tracemalloc
    frames = np.ones((40, 64, 64), np.uint16)
    tracemalloc.start()
    image = image_from_frames(frames)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < frames.nbytes / 10
    assert image.GetPointData().GetScalars().GetRange() == (1.0, 1.0)


def test_big_endian_frames_are_read_as_numbers():
    # h5py returns big-endian datasets as big-endian arrays; VTK only
    # knows native byte order.
    frames = np.arange(8, dtype='>u2').reshape(2, 2, 2)
    image = image_from_frames(frames)
    assert image.GetPointData().GetScalars().GetRange() == (0.0, 7.0)


def test_scalars_outlive_every_python_reference():
    # Tomviz keeps the image in C++ only; the array VTK points into must
    # live as long as the VTK array does.
    import gc
    from vtkmodules.util import numpy_support
    from vtkmodules.vtkCommonCore import vtkCollection
    holder = vtkCollection()
    frames = np.arange(4 * 50 * 60, dtype=np.float32).reshape(4, 50, 60)
    expected = np.ravel(np.moveaxis(frames, 0, 2), order='F').copy()
    holder.AddItem(image_from_frames(frames))
    del frames
    gc.collect()
    junk = [np.full(4 * 50 * 60, -1, np.float32) for _ in range(50)]
    image = holder.GetItemAsObject(0)
    scalars = numpy_support.vtk_to_numpy(image.GetPointData().GetScalars())
    np.testing.assert_array_equal(scalars, expected)
    del junk


def test_frames_read_one_at_a_time():
    # Readers that load frame by frame need memory for the data and one
    # frame, not twice the data.
    import tracemalloc
    stack = np.arange(40 * 64 * 64, dtype=np.uint16).reshape(40, 64, 64)
    loaded = []

    def load(k):
        loaded.append(k)
        return stack[k].copy()

    expected = image_from_frames(stack, (0.5, 0.25), angles=range(40))
    tracemalloc.start()
    image = image_from_frames(Frames(range(40), load), (0.5, 0.25),
                              angles=range(40))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert loaded == list(range(40))
    assert peak < stack.nbytes / 10
    a = _boundary.wrap_vtk_image(expected, legacy=True)
    b = _boundary.wrap_vtk_image(image, legacy=True)
    np.testing.assert_array_equal(b.active_scalars, a.active_scalars)
    np.testing.assert_array_equal(b.tilt_angles, a.tilt_angles)
    assert b.spacing == a.spacing


@pytest.mark.parametrize('odd', [np.zeros((3, 5), np.uint16),
                                 np.zeros((4, 5), np.float32)])
def test_frames_must_match_the_first(odd):
    frames = [np.zeros((4, 5), np.uint16), odd]
    with pytest.raises(ValueError, match='Frame 1'):
        image_from_frames(Frames(frames, lambda f: f))
