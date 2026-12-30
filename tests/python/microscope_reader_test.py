import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

vtk = pytest.importorskip('vtk')

import tomviz.internal_utils  # noqa: E402
from tomviz.io.formats import microscope  # noqa: E402
from tomviz.io.formats.microscope import Scan, to_image  # noqa: E402


@pytest.fixture(autouse=True)
def outside_the_application(monkeypatch) -> None:
    from io_formats_test import _vtk_set_array
    monkeypatch.setattr(tomviz.internal_utils, 'set_array', _vtk_set_array)


def values(image, name: str) -> np.ndarray:
    from vtk.util.numpy_support import vtk_to_numpy
    flat = vtk_to_numpy(image.GetPointData().GetArray(name))
    return flat.reshape(image.GetDimensions(), order='F')


def test_colors_times_and_orientation() -> None:
    # T, C, Z, Y, X
    data = np.arange(2 * 2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 2, 3, 4, 5)
    image = to_image(Scan(data, tuple('TCZYX'), {'X': 0.1, 'Y': 0.1, 'Z': 2},
                          ['DAPI', 'DAPI'], [(255, 255, 255), (0, 9, 0)]))
    assert image.GetDimensions() == (5, 4, 3)
    assert image.GetSpacing() == (0.1, 0.1, 2)
    first, second = values(image, 'DAPI'), values(image, 'DAPI (2)')
    # The first time; the first row of the picture is at the top
    assert np.array_equal(first, data[0, 0, :, ::-1].transpose(2, 1, 0))
    assert np.array_equal(second, data[0, 1, :, ::-1].transpose(2, 1, 0))
    colors = image.GetFieldData().GetArray('channel_colors')
    assert colors.GetTuple(0) == (0, 114, 255)  # white says nothing
    assert colors.GetTuple(1) == (0, 9, 0)


def test_one_color_needs_no_channels() -> None:
    image = to_image(Scan(np.zeros((3, 4, 5), np.uint8), tuple('ZYX'), {}))
    assert image.GetPointData().GetNumberOfArrays() == 1
    assert not image.GetFieldData().HasArray('channel_names')


def test_photograph_is_refused() -> None:
    with pytest.raises(ValueError, match='photograph'):
        to_image(Scan(np.zeros((4, 5, 3), np.uint8), tuple('YXS'), {}))


def test_czi(monkeypatch) -> None:
    """Through a stand-in for czifile, with the largest scene chosen."""
    def scene(nz: int) -> SimpleNamespace:
        data = np.full((nz, 4, 5), nz, np.uint8)
        return SimpleNamespace(
            size=data.size, dims=tuple('ZYX'), asarray=lambda: data,
            coords={'Z': np.arange(nz) * 2e-6, 'Y': np.arange(4) * 1e-7,
                    'X': np.arange(5) * 1e-7},
            coord_units=dict.fromkeys('XYZ', 'meter'),
            channels={'EGFP': {'Color': '#FF00FF5B'}})

    class CziFile:
        scenes = {0: scene(2), 1: scene(6)}

        def __init__(self, path: str) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

    package = ModuleType('czifile')
    package.CziFile = CziFile
    monkeypatch.setitem(sys.modules, 'czifile', package)
    image = microscope.MicroscopeReader().read('scan.CZI')
    assert image.GetDimensions() == (5, 4, 6)
    assert image.GetSpacing() == pytest.approx((0.1, 0.1, 2))
    assert image.GetPointData().GetArrayName(0) == 'EGFP'


def test_missing_package_is_named(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, 'nd2', None)
    image = microscope.MicroscopeReader().read('scan.nd2')
    assert image.GetNumberOfPoints() == 0
    assert 'conda install -c conda-forge nd2' in capsys.readouterr().out


def test_olympus_numbers() -> None:
    assert microscope._oib_number('211,761.0') == 211.761
    assert microscope._oib_number('0,207.0') == 0.207
    assert microscope._oib_number(-1527860.0) == -1527860
