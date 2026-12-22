"""Tests for reconstructing projections on disk into a Tomviz file
(tomviz.conebeam.reconstruct_file)."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from tomviz.conebeam import fdk, operator_support
from tomviz.conebeam import reconstruct_file as rf
from tomviz.projectors import ConeGeometry

from ellipsoid_phantom import EllipsoidPhantom

ANGLES = np.arange(0, 360, 4.0)
GEOMETRY = dict(sod=200.0, sdd=400.0, pixel_size=0.8, max_threads=2,
                backend='cpu')


@pytest.fixture
def projections(tmp_path: Path) -> tuple[Path, ConeGeometry]:
    g = ConeGeometry.circular(ANGLES, 200.0, 400.0, 0.8, 0.8, 40, 32)
    path = tmp_path / 'proj.npy'
    np.save(path, EllipsoidPhantom.shepp_logan(radius=5.0).project(g))
    return path, g


def test_the_emd_holds_the_volume_as_tomviz_does(
        projections: tuple[Path, ConeGeometry], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    path, g = projections
    out = tmp_path / 'vol.emd'
    # The volume need not fit in memory, unlike in the FDK operator
    monkeypatch.setattr(operator_support, 'available_memory', lambda: 1000)
    notes = []
    vg, t = rf.reconstruct_to_file(str(path), str(out), memory_gb=0.001,
                                   log=notes.append, **GEOMETRY)
    assert any('evenly spaced over 360 degrees' in n for n in notes)
    assert t['slabs'] > 1 and not Path(f'{out}.part').exists()
    expected = fdk(np.load(path), g, vg, threads=2)
    with h5py.File(out, 'r') as f:
        group = f['data/tomography']
        # x along the axis, then the volume's x and y (set_volume)
        np.testing.assert_allclose(group['data'][()],
                                   expected.transpose(0, 2, 1),
                                   atol=1e-5 * np.abs(expected).max())
        assert group['data'].attrs['name'] == 'FDK'
        assert group['dim2'].attrs['units'] == 'mm'
        assert group['dim2'][1] == pytest.approx(vg.voxel_size[2])
    preview, spacing, stride = rf.read_preview(str(out), max_voxels=1000)
    assert stride == 4 and preview.flags.f_contiguous
    assert spacing[0] == pytest.approx(4 * vg.voxel_size[0])


def test_no_partial_volume_left_when_a_run_ends_early(
        projections: tuple[Path, ConeGeometry], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    path, _ = projections
    out = tmp_path / 'vol.emd'
    out.write_text('an earlier result')
    _, t = rf.reconstruct_to_file(str(path), str(out),
                                  should_stop=lambda: True, **GEOMETRY)
    assert t is None

    def broken(*args, **kwargs) -> None:
        raise OSError('disk full')

    monkeypatch.setattr(rf, 'fdk_stream', broken)
    with pytest.raises(OSError, match='disk full'):
        rf.reconstruct_to_file(str(path), str(out), **GEOMETRY)
    assert out.read_text() == 'an earlier result'
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ['proj.npy', 'vol.emd']


def test_angles_must_match_and_the_command_line(
        projections: tuple[Path, ConeGeometry], tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    path, _ = projections
    with pytest.raises(ValueError, match='89 angles for 90 projections'):
        rf.reconstruct_to_file(str(path), str(tmp_path / 'v.emd'),
                               angles=ANGLES[1:], **GEOMETRY)
    np.savetxt(tmp_path / 'angles.txt', ANGLES)
    args = [str(path), str(tmp_path / 'v.raw'), '--angles',
            str(tmp_path / 'angles.txt'), '--sod', '200', '--sdd', '400',
            '--pixel-size', '0.8', '--threads', '2', '--backend', 'cpu']
    assert rf.main(args) == 0
    assert 'Done in' in capsys.readouterr().out
    assert (tmp_path / 'v.raw').stat().st_size == 4 * 32 * 40 * 40
    assert rf.main([str(tmp_path / 'angles.txt'), 'x.emd']) == 1
    assert 'give a TIFF folder' in capsys.readouterr().err
