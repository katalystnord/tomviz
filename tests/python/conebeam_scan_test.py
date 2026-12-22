"""Tests for opening scans on disk for streamed reconstruction
(tomviz.conebeam.scan and sources): TIFF frames read a band of rows at a
time, and intensities turned into line integrals."""

from pathlib import Path
import struct

import numpy as np
import pytest
import tifffile

from tomviz.conebeam import fdk
from tomviz.conebeam.reconstruct_file import reconstruct_to_file
from tomviz.conebeam.scan import line_integrals, open_scan
from tomviz.conebeam.sources import FrameFiles, LineIntegrals
from tomviz.projectors import ConeGeometry

from ellipsoid_phantom import EllipsoidPhantom


@pytest.mark.parametrize('pattern', [False, True], ids=['folder', 'glob'])
def test_tiff_files_in_numeric_order(tmp_path: Path, pattern: bool) -> None:
    # Unpadded numbers: proj_2 comes before proj_10, as the scanner wrote
    # them, not after it as in alphabetical order
    for k in range(12):
        tifffile.imwrite(tmp_path / f'proj_{k}.tif',
                         np.full((3, 4), k, np.float32))
    scan = open_scan(str(tmp_path / 'proj_*.tif' if pattern else tmp_path))
    np.testing.assert_array_equal(scan.source.read_rows(1, 2)[:, 0, 0],
                                  np.arange(12))


def test_frames_of_another_dtype_are_refused(tmp_path: Path) -> None:
    # Frames are read at their offsets as the first frame's dtype: a
    # float32 frame among uint16 ones would be read as garbage
    frame = np.arange(6 * 7, dtype=np.uint16).reshape(6, 7)
    tifffile.imwrite(tmp_path / 'p0.tif', frame)
    tifffile.imwrite(tmp_path / 'p1.tif', frame.astype(np.float32))
    with pytest.raises(ValueError, match='float32'):
        FrameFiles(sorted(tmp_path.iterdir()))


def test_imagej_stack_in_one_ifd(tmp_path: Path) -> None:
    # ImageJ writes a stack over 4 GB as one IFD whose description gives
    # the frame count, the frames one after another: made here by cutting
    # a small stack to its first IFD
    frames = np.arange(5 * 6 * 7, dtype=np.uint16).reshape(5, 6, 7)
    path = tmp_path / 'stack.tif'
    tifffile.imwrite(path, frames, imagej=True, metadata={'axes': 'ZYX'})
    with tifffile.TiffFile(path) as tif:
        order, ifd = tif.byteorder, tif.pages[0].offset
    with open(path, 'r+b') as f:
        f.seek(ifd)
        n_tags = struct.unpack(order + 'H', f.read(2))[0]
        f.seek(ifd + 2 + 12 * n_tags)
        f.write(struct.pack(order + 'I', 0))
    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages) == 1
    source = FrameFiles([path])
    assert source.shape == frames.shape
    np.testing.assert_array_equal(source.read_rows(2, 5), frames[:, 2:5])


def test_intensities_give_the_line_integrals_volume(tmp_path: Path) -> None:
    g = ConeGeometry.circular(np.arange(0, 360, 6.0), 200.0, 400.0, 0.8,
                              0.8, 32, 24)
    # Large enough to cover most pixels, so that the estimate must come
    # from the few bright ones
    p = EllipsoidPhantom.shepp_logan(radius=6.0).project(g, np.float64)
    folder = tmp_path / 'proj'
    folder.mkdir()
    # 16-bit counts with an open beam of 60000 over a dark level of 100
    counts = np.round(100 + 60000 * np.exp(-p)).astype(np.uint16)
    for k, frame in enumerate(counts):
        tifffile.imwrite(folder / f'p{k}.tif', frame)
    scan = open_scan(str(folder))
    np.testing.assert_allclose(
        line_integrals(scan, i0=60100, dark_level=100).read_rows(0, 24), p,
        atol=1e-3)
    # Estimated from the brightest pixels: the open beam around the object
    corrected = line_integrals(scan, dark_level=100)
    estimated = corrected.read_rows(0, 24)
    np.testing.assert_allclose(estimated, p, atol=1e-3)
    # Some projections only, with their own open-beam levels, for
    # reconstructions in passes over groups of projections
    views = np.array([3, 7, 50])
    np.testing.assert_array_equal(scan.source.read_rows(4, 9, views),
                                  scan.source.read_rows(4, 9)[views])
    levels = 60100 + 10.0 * np.arange(len(counts))
    own = LineIntegrals(scan.source, levels, 100)
    np.testing.assert_array_equal(own.read_rows(0, 24, views),
                                  own.read_rows(0, 24)[views])
    vg, _ = reconstruct_to_file(str(folder), str(tmp_path / 'v.raw'),
                                i0=60100, dark_level=100, sod=200.0,
                                sdd=400.0, pixel_size=0.8, max_threads=2,
                                backend='cpu')
    expected = fdk(p.astype(np.float32), g, vg, threads=2)
    got = np.fromfile(tmp_path / 'v.raw', np.float32).reshape(vg.shape)
    np.testing.assert_allclose(got, expected,
                               atol=2e-3 * np.abs(expected).max())
