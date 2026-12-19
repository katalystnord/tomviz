from typing import Callable

import numpy as np

import tomviz.operators
from tomviz.dataset import Dataset

# Beyond this, float32 distances lose their precision
MAX_DEPTH = 1000.0


def _separate(mine: np.ndarray, depth: float,
              sampling: np.ndarray) -> np.ndarray:
    """Objects numbered from 1 (0 elsewhere) in mine, the voxels of one
    input label in its bounding box; everything else is background."""
    from scipy import ndimage
    from skimage.morphology import local_maxima, reconstruction
    from skimage.segmentation import watershed

    if mine.all():
        # Nothing to measure a distance from: the volume's border is not
        # background
        return mine.astype(np.int32)
    distance = ndimage.distance_transform_edt(
        mine, sampling=sampling).astype(np.float32)
    # Raised above the background by depth, so that every object keeps
    # at least its highest maximum, however small it is
    distance += np.float32(depth) * mine
    # The h-maxima transform: maxima that rise no more than depth above
    # the highest pass to one at least as high are flattened into it.
    # Each plateau left at the top is a marker
    flat = reconstruction(distance - np.float32(depth), distance)
    peaks = local_maxima(flat, allow_borders=True)
    del flat
    peaks &= mine
    markers, _ = ndimage.label(peaks, structure=np.ones((3, 3, 3)))
    del peaks
    # Full connectivity, as for the markers, so that a voxel joined only
    # at an edge or a corner is reached too
    return watershed(-distance, markers, mask=mine, connectivity=3)


def separate_objects(labels: np.ndarray, depth: float = 2.0,
                     spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
                     background_label: int = 0,
                     should_stop: Callable[[], bool] | None = None,
                     progress: Callable[[float], None] | None = None
                     ) -> np.ndarray | None:
    """Split touching objects at their necks: a label map in which the
    voxels of each label of labels (a mask or a label map) are cut along
    the watershed of their distance map, wherever the distance dips by
    more than depth between two maxima. depth is in units of the
    smallest voxel size. Other labels count as background, so no object
    crosses a boundary between two labels. Objects are numbered from 1.
    progress(fraction) as labels finish. None if stopped."""
    from scipy import ndimage

    if labels.ndim != 3:
        raise ValueError('The volume must be 3D')
    if not (np.issubdtype(labels.dtype, np.integer) or
            labels.dtype == bool):
        raise ValueError('Separate Objects needs a mask or a label map; '
                         f'the active scalars are {labels.dtype}')
    if not (np.isfinite(depth) and 0 < depth <= MAX_DEPTH):
        raise ValueError('The split depth must be greater than 0 and at '
                         f'most {MAX_DEPTH}')
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not (np.isfinite(spacing).all() and
                                     (spacing > 0).all()):
        raise ValueError(f'Invalid voxel size {tuple(spacing)}')
    sampling = spacing / spacing.min()

    values = labels.view(np.uint8) if labels.dtype == bool else labels
    foreground = values != background_label
    # Each label in its own bounding box, one voxel larger so that the
    # background around it is in it (the volume's border is not
    # background); a mask is one label, done in one pass
    present, index = np.unique(values[foreground], return_inverse=True)
    dense = np.zeros(labels.shape, dtype=np.int32)
    dense[foreground] = index + 1
    del index
    boxes = ndimage.find_objects(dense)
    result = np.zeros(labels.shape, dtype=np.uint32, order='F')
    count = 0
    for k, box in enumerate(boxes, start=1):
        if should_stop is not None and should_stop():
            return None
        box = tuple(slice(max(b.start - 1, 0), b.stop + 1) for b in box)
        mine = dense[box] == k
        objects = _separate(mine, depth, sampling)
        result[box][mine] = objects[mine] + count
        count += int(objects.max())
        if progress is not None:
            progress(k / len(boxes))
    return result


class SeparateObjects(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, depth: float = 2.0,
                  background_label: int = 0) -> None:
        """Split touching objects at their necks, by a marker watershed of
        the distance map."""
        labels = dataset.active_scalars
        if labels is None:
            raise RuntimeError('No data array found!')
        self.progress.maximum = 100

        def report(fraction: float) -> None:
            self.progress.value = int(100 * fraction)

        try:
            spacing = dataset.spacing
            result = separate_objects(
                labels, depth,
                (1.0, 1.0, 1.0) if spacing is None else tuple(spacing),
                background_label,
                lambda: self.canceled, report)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if result is not None:
            dataset.active_scalars = result
