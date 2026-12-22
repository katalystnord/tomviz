"""A pore network from a label map of pores: one row per pore and one
per throat, the connection between two touching pores, as in SNOW
(Gostick, Phys. Rev. E 96, 023307, 2017).

The input is the pore space split into pores, for example by Separate
Objects run on the pore phase (a marker watershed of its distance map,
as SNOW does). 0 and below are the solid. The edge of the volume is not
solid: distances reach the nearest solid inside the volume.

- Pores: volume, equivalent diameter (of the sphere of the same
  volume), inscribed diameter (of the largest sphere inside the pore),
  extended diameter (of the largest sphere in the pore space centered
  in the pore, which may reach into its neighbors), center,
  coordination number, and whether the pore reaches the edge of the
  volume.
- Throats: the two pores, the area where they meet, the area of the
  voxel faces they share, the inscribed diameter (of the largest sphere
  in the pore space centered where they meet, on the narrower side),
  and the distance between the pores' centers.

The area where two pores meet is the length of the sum of the shared
faces' normals: for a flat interface, its area at any tilt. The voxel
faces form a staircase, larger by up to a factor of the square root of
3. Lengths are in the units of the voxel spacing.
"""

from typing import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

PORE_COLUMNS = ['Pore', 'Volume', 'Equivalent Diameter',
                'Inscribed Diameter', 'Extended Diameter', 'Center X',
                'Center Y', 'Center Z', 'Coordination Number',
                'Touches Edge']
THROAT_COLUMNS = ['Pore A', 'Pore B', 'Area', 'Voxel Face Area',
                  'Inscribed Diameter', 'Center Distance']
SUMMARY_COLUMNS = ['Porosity', 'Pores', 'Throats',
                   'Mean Coordination Number',
                   'Mean Coordination Number (inside)',
                   'Mean Pore Inscribed Diameter',
                   'Mean Throat Inscribed Diameter']


def distance_to_solid(pores: np.ndarray, spacing: np.ndarray
                      ) -> np.ndarray:
    """The Euclidean distance from each pore voxel to the nearest solid
    voxel, as float32 (NaN everywhere if there is no solid), from
    scipy's nearest-voxel indices one slab at a time (about 17 bytes per
    voxel instead of about 49)."""
    from scipy import ndimage

    if pores.all():
        return np.full(pores.shape, np.nan, dtype=np.float32)
    nearest = np.empty((3,) + pores.shape, dtype=np.int32)
    ndimage.distance_transform_edt(pores, sampling=spacing,
                                   return_distances=False,
                                   return_indices=True, indices=nearest)
    distance = np.empty(pores.shape, dtype=np.float32)
    rows = np.arange(pores.shape[1])[:, None]
    columns = np.arange(pores.shape[2])
    for k in range(pores.shape[0]):
        squared = (spacing[0] * (nearest[0, k] - k)) ** 2
        squared += (spacing[1] * (nearest[1, k] - rows)) ** 2
        squared += (spacing[2] * (nearest[2, k] - columns)) ** 2
        distance[k] = np.sqrt(squared)
    return distance


def inscribed(dense: np.ndarray, spacing: np.ndarray,
              should_stop: Callable[[], bool], threads: int = 8
              ) -> np.ndarray | None:
    """For pores 1..n of dense: twice the largest distance from a pore's
    voxels to the nearest voxel outside it, each pore in its own
    bounding box (one voxel larger where the volume allows), on up to
    threads threads. NaN for a pore that fills its box. None if
    stopped."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage

    boxes = ndimage.find_objects(dense)

    def one(i: int) -> float:
        if should_stop():
            return np.nan
        box = tuple(slice(max(b.start - 1, 0), b.stop + 1)
                    for b in boxes[i])
        mine = dense[box] == i + 1
        if mine.all():
            return np.nan
        return 2 * ndimage.distance_transform_edt(mine,
                                                  sampling=spacing).max()

    # scipy's distance transform runs without the GIL
    with ThreadPoolExecutor(min(threads, os.cpu_count() or 1)) as pool:
        result = np.array(list(pool.map(one, range(len(boxes)))),
                          dtype=float)
    return None if should_stop() else result


def throats(dense: np.ndarray, n: int, distance: np.ndarray,
            spacing: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of touching pores (m, 2) of dense (pores 1..n), lower
    first; the area where each pair meets (the length of the sum of the
    shared faces' normals); the area of those faces; and the largest
    distance to the solid on either side of those faces (the smaller of
    the two voxels')."""
    keys, signs, radii = [], [], []
    for k in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[k], hi[k] = slice(None, -1), slice(1, None)
        a, b = dense[tuple(lo)], dense[tuple(hi)]
        touch = (a != b) & (a > 0) & (b > 0)
        a, b = a[touch].astype(np.int64), b[touch].astype(np.int64)
        keys.append(np.minimum(a, b) * (n + 1) + np.maximum(a, b))
        signs.append(np.where(a < b, 1, -1).astype(np.int8))
        radii.append(np.minimum(distance[tuple(lo)][touch],
                                distance[tuple(hi)][touch]))
    pairs, which = np.unique(np.concatenate(keys), return_inverse=True)
    m = len(pairs)
    normal = np.zeros((m, 3))
    faces = np.zeros(m)
    at = 0
    for k in range(3):
        face = np.prod(np.delete(spacing, k))
        mine = which[at:at + len(keys[k])]
        at += len(keys[k])
        normal[:, k] = face * np.bincount(mine, signs[k], m)
        faces += face * np.bincount(mine, minlength=m)
    radius = np.full(m, -np.inf)
    np.maximum.at(radius, which, np.concatenate(radii))
    return (np.column_stack([pairs // (n + 1), pairs % (n + 1)]),
            np.linalg.norm(normal, axis=1), faces, radius)


def network(labels: np.ndarray, spacing: tuple[float, float, float],
            should_stop: Callable[[], bool] | None = None
            ) -> dict[str, np.ndarray] | None:
    """Pore, throat and summary rows. None if stopped."""
    from scipy import ndimage

    stop = should_stop or (lambda: False)
    spacing = np.asarray(spacing, dtype=float)
    space = labels > 0
    pores = np.unique(labels[space])
    n = len(pores)
    # Pores numbered 1..n, whatever their labels
    dense = np.zeros(labels.shape, dtype=np.int32)
    dense[space] = np.searchsorted(pores, labels[space]) + 1
    local = inscribed(dense, spacing, stop)
    if local is None:
        return None
    distance = distance_to_solid(space, spacing)
    if stop():
        return None
    index = np.arange(1, n + 1)
    volume = np.bincount(dense.ravel(), minlength=n + 1)[1:] * \
        np.prod(spacing)
    extended = 2 * ndimage.maximum(distance, dense, index)
    center = np.array(ndimage.center_of_mass(space, dense, index),
                      ndmin=2).reshape(n, 3) * spacing
    if stop():
        return None
    pairs, area, faces, radius = throats(dense, n, distance, spacing)
    del distance
    pairs -= 1
    length = np.linalg.norm(center[pairs[:, 0]] - center[pairs[:, 1]],
                            axis=1)
    coordination = np.bincount(pairs.ravel(), minlength=n)
    edges = [dense[0], dense[-1], dense[:, 0], dense[:, -1],
             dense[:, :, 0], dense[:, :, -1]]
    edge = np.isin(index, np.concatenate([f.ravel() for f in edges]))
    with np.errstate(invalid='ignore'):
        summary = np.array([[
            np.count_nonzero(space) / space.size, n, len(pairs),
            coordination.mean() if n else np.nan,
            coordination[~edge].mean() if (~edge).any() else np.nan,
            # A pore fills its box (NaN) only when it is the only one
            local.mean() if n else np.nan,
            2 * radius.mean() if len(pairs) else np.nan]])
    return dict(
        summary=summary,
        pores=np.column_stack([pores, volume,
                               np.cbrt(6 * volume / np.pi), local,
                               extended, center, coordination, edge]),
        throats=np.column_stack([pores[pairs].reshape(-1, 2), area, faces,
                                 2 * radius, length]))


class PoreNetwork(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset) -> dict | None:
        """The pore network of a label map of pores."""
        labels = dataset.active_scalars
        if labels is None:
            raise RuntimeError('No scalars found!')
        if labels.ndim != 3:
            raise RuntimeError('The volume must be 3D')
        if not (np.issubdtype(labels.dtype, np.integer) or
                labels.dtype == bool):
            # Infinities give NaN here, and fail too
            with np.errstate(invalid='ignore'):
                whole = np.mod(labels[~np.isnan(labels)], 1) == 0
            if not whole.all():
                raise RuntimeError('The input must be a label map of pores: '
                                   'one whole number per pore, 0 for the '
                                   'solid')
            labels = np.nan_to_num(labels, nan=0.0)
        spacing = tuple(float(s) for s in (dataset.spacing if
                        dataset.spacing is not None else (1.0, 1.0, 1.0)))
        self.progress.maximum = 2
        self.progress.value = 0
        self.progress.message = 'Measuring pores and throats'
        rows = network(labels, spacing, lambda: self.canceled)
        if rows is None:
            return None
        self.progress.value = 2
        return {
            'network_summary': tomviz.utils.make_spreadsheet(
                SUMMARY_COLUMNS, rows['summary']),
            'pores': tomviz.utils.make_spreadsheet(PORE_COLUMNS,
                                                   rows['pores']),
            'throats': tomviz.utils.make_spreadsheet(THROAT_COLUMNS,
                                                     rows['throats']),
        }
