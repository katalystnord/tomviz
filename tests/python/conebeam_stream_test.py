"""Tests for FDK on scans larger than memory (tomviz.conebeam.stream):
read from a file and written to one a slab at a time, it must give the
in-memory result."""

from pathlib import Path
import threading
from typing import Any

import numpy as np
import pytest

from tomviz.conebeam import fdk, stream
from tomviz.projectors import ConeGeometry, VolumeGeometry

from ellipsoid_phantom import EllipsoidPhantom

FULL = np.arange(0, 360, 3.0)


def run(tmp_path: Path, proj: np.ndarray, g: ConeGeometry,
        vg: VolumeGeometry, **kw: Any) -> tuple[np.ndarray, dict | None]:
    np.save(tmp_path / 'proj.npy', proj)
    source = stream.RawStack.npy(str(tmp_path / 'proj.npy'))
    target = stream.RawStack(str(tmp_path / 'vol.raw'), vg.shape, mode='w')
    try:
        t = stream.fdk_stream(source, g, vg, target, backend='cpu',
                              threads=2, **kw)
    finally:
        source.close()
        target.close()
    vol = np.fromfile(tmp_path / 'vol.raw', np.float32).reshape(vg.shape)
    return vol, t


@pytest.mark.parametrize('angles,kw', [
    (FULL, {}),
    (np.arange(0, 200, 2.0), {}),
    (FULL, dict(offset_u=-18.0)),
], ids=['full', 'short', 'offset-detector'])
def test_streamed_equals_in_memory(tmp_path: Path, angles: np.ndarray,
                                   kw: dict) -> None:
    g = ConeGeometry.circular(angles, 200.0, 400.0, 0.8, 0.8, 56, 48, **kw)
    vg = VolumeGeometry((32, 32, 32), 0.5)
    proj = EllipsoidPhantom.shepp_logan(radius=7.0).project(g)
    expected = fdk(proj, g, vg, threads=2)
    # A budget of a few slices' worth forces many slabs
    notes = []
    vol, t = run(tmp_path, proj, g, vg, memory_bytes=1 << 20,
                 log=notes.append)
    assert t['slabs'] >= 3
    # Neighboring slabs share rows, which are read and filtered once
    assert t['rows'] <= g.n_v
    np.testing.assert_allclose(vol, expected, rtol=0,
                               atol=1e-5 * np.abs(expected).max())
    assert any(n.startswith('Redundancy weights') for n in notes)


def test_slabs_of_one_slice(tmp_path: Path) -> None:
    # A budget too small for even one slice: every slab is one slice,
    # which the log warns about, and which the CPU backprojects cut
    # across y so that every thread has work
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 40, 32)
    vg = VolumeGeometry((8, 24, 24), 0.5)
    proj = EllipsoidPhantom.shepp_logan(radius=5.0).project(g)
    notes = []
    vol, t = run(tmp_path, proj, g, vg, memory_bytes=1, log=notes.append)
    assert t['slabs'] == 8
    assert notes[0].startswith('Warning: some single slices need')
    expected = fdk(proj, g, vg, threads=2)
    np.testing.assert_allclose(vol, expected, rtol=0,
                               atol=1e-5 * np.abs(expected).max())
    with pytest.raises(ValueError, match='Only rows and columns'):
        stream.RawStack(str(tmp_path / 'x.raw'), vg.shape, mode='w',
                        transpose=(1, 0, 2))


def test_cancel_and_mismatches(tmp_path: Path,
                               monkeypatch: pytest.MonkeyPatch) -> None:
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 24, 20)
    vg = VolumeGeometry((12, 12, 12), 0.5)
    proj = np.ones((g.n_angles, 20, 24), dtype=np.float32)
    assert run(tmp_path, proj, g, vg, should_stop=lambda: True)[1] is None
    with pytest.raises(ValueError, match='do not match the geometry'):
        run(tmp_path, proj[:, :19], g, vg)

    def lost(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError('device lost')

    # A GPU failing part way stops the run instead of going on on the CPU
    # and drops the GPU, so that the next run sets it up again
    monkeypatch.setattr(stream, 'choose_backprojector',
                        lambda backend: (lost, 'GPU: test'))
    forgotten = []
    monkeypatch.setattr(stream, 'forget_gpu', lambda: forgotten.append(1))
    with pytest.raises(RuntimeError, match='slab 1 of .*device lost'):
        run(tmp_path, proj, g, vg)
    assert forgotten


def test_slabs_fit_and_are_as_thick_as_fit() -> None:
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 40, 32)
    vg = VolumeGeometry((30, 24, 24), 0.5)
    budget = 1 << 20

    def rows_for(z0: int, z1: int) -> tuple[int, int]:
        # The rows the slab's 8 corners project onto, plus the margin
        P = g.projection_matrices()
        c = np.concatenate([vg.slab_corners(z0, z1), np.ones((8, 1))], 1)
        h = np.einsum('kij,cj->kci', P, c)
        v = h[:, :, 1] / h[:, :, 2]
        return stream._window(v.min() - 2, v.max() + 2, g.n_v)

    def need(z0: int, z1: int) -> int:
        r0, r1 = rows_for(z0, z1)
        return stream.slab_bytes(g.n_angles, r1 - r0, g.n_u, z1 - z0, 24, 24)

    slabs = stream.plan_slabs(g, vg, budget)
    assert len(slabs) >= 3 and slabs[-1][1] == 30
    for z0, z1, r0, r1 in slabs:
        assert (r0, r1) == rows_for(z0, z1)
        assert need(z0, z1) <= budget and need(z0, z1 + 1) > budget or \
            z1 == 30


def test_a_failed_write_is_reported_even_on_cancel() -> None:
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 24, 20)
    vg = VolumeGeometry((12, 12, 12), 0.5)
    source = Projections(np.ones((g.n_angles, 20, 24), dtype=np.float32))
    written = threading.Event()

    class Full:
        shape = vg.shape

        def write_slab(self, z0: int, data: np.ndarray) -> None:
            written.set()
            raise OSError('disk full')

    # Canceled once slab 1 has been written, and failed to be
    with pytest.raises(OSError, match='disk full'):
        stream.fdk_stream(source, g, vg, Full(), backend='cpu',
                          memory_bytes=1, threads=2,
                          should_stop=lambda: written.wait(0.1))


def test_a_stopped_run_reads_no_more_rows() -> None:
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 24, 20)
    source = Projections(np.ones((g.n_angles, 20, 24), dtype=np.float32))
    halt = threading.Event()
    halt.set()
    filterer = stream._Filterer(source, g, [(0, 1, 0, 20)], (0, 0),
                                ('ram-lak', 1.0, 'auto'), halt, 1,
                                dict(rows=0, read=0.0, filter=0.0))
    try:
        assert filterer.filter_slab(0) is None
    finally:
        filterer.close()
    assert source.reads == 0


class Projections:
    """Projections in memory, counting the reads."""

    def __init__(self, data: np.ndarray) -> None:
        self.data, self.shape, self.reads = data, data.shape, 0

    def read_rows(self, r0: int, r1: int) -> np.ndarray:
        self.reads += 1
        return self.data[:, r0:r1]


def test_pieces_and_row_windows() -> None:
    assert stream.new_pieces((10, 30), None) == [(10, 30)]
    assert stream.new_pieces((10, 30), (5, 20)) == [(20, 30)]
    assert stream.new_pieces((10, 30), (15, 20)) == [(10, 15), (20, 30)]
    assert stream.new_pieces((10, 30), (40, 50)) == [(10, 30)]
    g = ConeGeometry.circular(FULL, 200.0, 400.0, 0.8, 0.8, 24, 20)
    crop = stream.crop_rows(g, 4, 10)
    # Row 0 of the crop is row 4 of the detector
    np.testing.assert_allclose(crop.pixel_positions(0)[0, 0],
                               g.pixel_positions(0)[4, 0])
