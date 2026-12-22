"""Tests for the Reconstruct Large Scan to File source."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from tomviz.projectors import ConeGeometry

from ellipsoid_phantom import EllipsoidPhantom
from utils import load_node_class, load_operator_module


def test_reconstructs_a_tiff_folder_into_a_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = ConeGeometry.circular(np.arange(0, 360, 6.0), 200.0, 400.0, 0.8,
                              0.8, 32, 24)
    p = EllipsoidPhantom.shepp_logan(radius=5.0).project(g)
    for k, frame in enumerate(p):
        tifffile.imwrite(tmp_path / f'proj_{k}.tif', frame)
    node = load_node_class(load_operator_module('ReconstructLargeScanToFile'))
    args = dict(scan_file=str(tmp_path / 'proj_0.tif'), whole_folder=True,
                output_file=str(tmp_path / 'vol'), sod=200.0, sdd=400.0,
                pixel_size=0.8, max_threads=2, backend='cpu',
                preview_voxels=16)
    volume = node.produce(**args)['volume']
    # Written in full, shown subsampled to at most 16 voxels a side
    assert (tmp_path / 'vol.emd').exists()
    assert max(volume.active_scalars.shape) <= 16
    assert volume.metadata['preview_stride'] == 2
    monkeypatch.setattr(type(node), 'canceled', True)
    assert node.produce(**args) is None
    with pytest.raises(RuntimeError, match='where to write'):
        node.produce(**dict(args, output_file=''))
