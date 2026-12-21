"""Skeletonize: reduce a mask to its centerlines, and measure the network
they form, for pores, fibers, struts and vessels.

The skeleton is scikit-image's (Lee, Kashyap and Chu, 1994). Each of its
voxels is an end point (one neighbor), a junction (three or more) or
part of a branch, with 26-connectivity. Branches are the pieces left
when the junctions are taken out. A branch's length is the weight of the
minimum spanning tree of its own voxels, plus the shortest step from
each of its voxels to each junction it touches, and for a closed loop
the step that closes it; so the little triangles a thin skeleton keeps
at its corners are not counted twice, and lengths do not depend on the
order of the voxels. Steps from voxel to voxel make curved branches read
a few percent long (3 to 4 % on rings of radius 10 to 20 voxels). A
branch's diameter is twice the mean distance from its voxels to the
background (outside the volume counts as background), up to a voxel more
than the true diameter. Lengths, diameters and centers use the voxel
size; the thinning itself works on the voxel grid.
"""

from collections.abc import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

BRANCH, JUNCTION, END = 1, 2, 3
# End Points: 2 a separate piece, 1 a single voxel or a branch from an
# end to a junction, 0 one between junctions (or a closed loop)
COLUMNS = ['Branch', 'Length', 'Mean Diameter', 'End Points',
           'Center X', 'Center Y', 'Center Z']
# Half of the 26 neighbors: each pair of touching voxels once
_OFFSETS = [np.array(o) - 1 for o in np.ndindex(3, 3, 3) if o > (1, 1, 1)]


def _edges(skeleton: np.ndarray, spacing: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The skeleton's voxels (flat indices, C order), and every pair of
    touching ones (positions in that list) with the distance between
    them."""
    index = np.flatnonzero(skeleton.ravel(order='C'))  # sorted
    where = np.stack(np.unravel_index(index, skeleton.shape), axis=1)
    a, b, w = [], [], []
    for offset in _OFFSETS:
        other = where + offset
        ok = ((other >= 0) & (other < skeleton.shape)).all(axis=1)
        flat = np.ravel_multi_index(tuple(other[ok].T), skeleton.shape)
        j = np.minimum(np.searchsorted(index, flat), len(index) - 1)
        found = index[j] == flat
        a.append(np.flatnonzero(ok)[found])
        b.append(j[found])
        w.append(np.full(found.sum(), float(np.linalg.norm(offset *
                                                           spacing))))
    return index, np.concatenate(a), np.concatenate(b), np.concatenate(w)


_TRIMS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


def _thin(foreground: np.ndarray) -> tuple[np.ndarray, int, int]:
    """scikit-image's skeleton of foreground, with a guard: Lee's
    thinning there loses whole pieces of some shapes (a bar 4 voxels
    square; scikit-image issues 3757 and 6513, open). Each lost piece is
    thinned again with one layer trimmed from one, two or three of its
    faces, which changes the shape's parity; if every try is empty, its
    deepest voxel stands for it. Returns the skeleton and the numbers of
    pieces recovered and of pieces left as one voxel."""
    from scipy import ndimage
    from skimage.morphology import skeletonize as lee

    skeleton = lee(foreground).astype(bool)
    pieces, n = ndimage.label(foreground, structure=np.ones((3, 3, 3)))
    if n == 0:
        return skeleton, 0, 0
    has = ndimage.maximum(skeleton, pieces, np.arange(1, n + 1))
    boxes = ndimage.find_objects(pieces)
    recovered = points = 0
    for k in np.flatnonzero(np.asarray(has) == 0) + 1:
        box = boxes[k - 1]
        mine = pieces[box] == k
        for axes in _TRIMS:
            trimmed = mine.copy()
            for axis in axes:
                head = [slice(None)] * 3
                tail = [slice(None)] * 3
                head[axis], tail[axis] = slice(0, -1), slice(1, None)
                trimmed[tuple(head)] &= mine[tuple(tail)]
                tail[axis] = slice(-1, None)
                trimmed[tuple(tail)] = False
            thin = lee(np.pad(trimmed, 1)).astype(bool)[1:-1, 1:-1, 1:-1] \
                if trimmed.any() else trimmed
            if thin.any():
                skeleton[box] |= thin
                recovered += 1
                break
        else:
            depth = ndimage.distance_transform_edt(np.pad(mine, 1))
            deepest = np.unravel_index(np.argmax(depth[1:-1, 1:-1, 1:-1]),
                                       mine.shape)
            skeleton[box][deepest] = True
            points += 1
    return skeleton, recovered, points


def skeletonize(mask: np.ndarray,
                spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
                should_stop: Callable[[], bool] | None = None
                ) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """The skeleton of the nonzero voxels of a 3D mask, as a uint8 map
    (BRANCH, JUNCTION, END; 0 elsewhere), a table with a row per branch
    (see COLUMNS; lengths and positions in spacing's units), and the
    numbers of pieces the thinning lost and that were recovered or left
    as one voxel (see _thin). None if stopped."""
    from scipy import ndimage, sparse
    from scipy.sparse.csgraph import minimum_spanning_tree

    if mask.ndim != 3:
        raise ValueError('The volume must be 3D')
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not (np.isfinite(spacing).all() and
                                     (spacing > 0).all()):
        raise ValueError(f'Invalid voxel size {tuple(spacing)}')
    foreground = mask != 0
    skeleton, recovered, points = _thin(foreground)
    if should_stop is not None and should_stop():
        return None
    out = np.zeros(mask.shape, dtype=np.uint8, order='F')
    if not skeleton.any():
        return out, np.zeros((0, len(COLUMNS))), recovered, points
    neighbors = ndimage.convolve(skeleton.astype(np.uint8),
                                 np.ones((3, 3, 3), dtype=np.uint8),
                                 mode='constant') - 1
    out[skeleton] = BRANCH
    out[skeleton & (neighbors >= 3)] = JUNCTION
    out[skeleton & (neighbors <= 1)] = END
    branches, count = ndimage.label(skeleton & (out != JUNCTION),
                                    structure=np.ones((3, 3, 3)))

    # Lengths that do not depend on the order of the voxels: the minimum
    # spanning tree of each branch's own edges (its weight is unique even
    # where edges tie), the shortest step from each of its voxels to each
    # junction cluster it touches (both ends of a loop may touch one),
    # and for a closed loop the step that closes it
    index, a, b, w = _edges(skeleton, spacing)
    n = len(index)
    owner = branches.ravel(order='C')[index]
    clusters, n_clusters = ndimage.label(out == JUNCTION,
                                         structure=np.ones((3, 3, 3)))
    cluster = clusters.ravel(order='C')[index]
    del clusters
    oa, ob = owner[a], owner[b]
    inside = (oa == ob) & (oa > 0)
    tree = minimum_spanning_tree(sparse.coo_matrix(
        (w[inside], (a[inside], b[inside])), shape=(n, n))).tocoo()
    length = np.bincount(owner[tree.row], weights=tree.data,
                         minlength=count + 1)
    across = (oa > 0) != (ob > 0)
    branch = np.where(oa > 0, oa, ob)[across]
    voxel = np.where(oa > 0, a, b)[across]
    joined = np.where(oa > 0, cluster[b], cluster[a])[across]
    key = voxel.astype(np.int64) * (n_clusters + 1) + joined
    order = np.lexsort((w[across], key))
    first = np.ones(len(order), dtype=bool)
    first[1:] = key[order][1:] != key[order][:-1]
    length += np.bincount(branch[order][first],
                          weights=w[across][order][first],
                          minlength=count + 1)
    at = np.arange(1, count + 1)
    ends = np.asarray(ndimage.sum(out == END, branches, at))
    touches = np.bincount(branch, minlength=count + 1)[1:] > 0
    loops = np.flatnonzero((ends == 0) & ~touches) + 1
    if len(loops):
        in_tree = set(zip(np.minimum(tree.row, tree.col).tolist(),
                          np.maximum(tree.row, tree.col).tolist()))
        closing = np.full(count + 1, np.inf)
        for e in np.flatnonzero(inside & np.isin(oa, loops)):
            if (min(a[e], b[e]), max(a[e], b[e])) not in in_tree:
                closing[oa[e]] = min(closing[oa[e]], w[e])
        length[loops] += np.where(np.isfinite(closing[loops]),
                                  closing[loops], 0)
    length = length[1:]

    # The distance to the background at the skeleton's voxels only, from
    # scipy's nearest-background indices (scipy's own distances would
    # take 49 bytes per voxel of the volume). Padded with background, as
    # the thinning sees the volume: scipy takes outside it as foreground
    padded = np.pad(foreground, 1)
    nearest = np.empty((3,) + padded.shape, dtype=np.int32)
    ndimage.distance_transform_edt(padded, sampling=spacing,
                                   return_distances=False,
                                   return_indices=True, indices=nearest)
    del padded
    where = tuple(i + 1 for i in np.unravel_index(index, mask.shape))
    gap = np.stack([nearest[i][where] - where[i] for i in range(3)], axis=1)
    del nearest
    distance = np.linalg.norm(gap * spacing, axis=1)
    diameter = 2 * (np.bincount(owner, weights=distance,
                                minlength=count + 1)[1:] /
                    np.maximum(np.bincount(owner, minlength=count + 1)[1:],
                               1))
    centers = np.asarray(ndimage.center_of_mass(branches > 0, branches,
                                                at)).reshape(-1, 3)
    table = np.column_stack([at, length, diameter, ends,
                             centers * spacing])
    return out, table, recovered, points


class Skeletonize(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset) -> dict | None:
        """Reduce a mask to its centerlines and measure its branches."""
        mask = dataset.active_scalars
        if mask is None:
            raise RuntimeError('No data array found!')
        self.progress.message = 'Thinning'
        spacing = dataset.spacing
        try:
            result = skeletonize(
                mask, (1.0, 1.0, 1.0) if spacing is None else
                tuple(spacing), should_stop=lambda: self.canceled)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if result is None:
            return None
        skeleton, table, recovered, points = result
        n_end = int((skeleton == END).sum())
        n_junction = int((skeleton == JUNCTION).sum())
        self.progress.message = (
            f'{len(table)} branches, {n_end} end points, {n_junction} '
            f'junction voxels; total length {table[:, 1].sum():.4g}' +
            (f'; {recovered} pieces lost by the thinning were recovered'
             if recovered else '') +
            (f'; {points} pieces are shown as one voxel' if points else ''))
        label_map = dataset.create_child_dataset()
        label_map.active_scalars = skeleton
        return {'skeleton': label_map,
                'branches': tomviz.utils.make_spreadsheet(COLUMNS, table)}
