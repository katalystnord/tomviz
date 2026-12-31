import numpy as np

import tomviz.operators
from tomviz.dataset import Dataset


def along(scan: np.ndarray, axis: int, old: float, new: float
          ) -> np.ndarray:
    """scan at every new along axis instead of every old, as float32. Values
    are averaged over a new voxel when that is larger, and lie on the line
    between two old ones when it is smaller."""
    n = scan.shape[axis]
    count = max(1, int(round(n * old / new)))
    scan = np.moveaxis(scan, axis, -1).astype(np.float32, copy=False)
    # The outer faces of the scan stay where they are, in units of old voxels
    step = n / count
    if step > 1:
        edges = np.linspace(0, n, count + 1)
        total = np.zeros((*scan.shape[:2], n + 1), np.float64)
        np.cumsum(scan, axis=-1, dtype=np.float64, out=total[..., 1:])
        whole = np.minimum(edges.astype(int), n - 1)
        at = total[..., whole] + scan[..., whole] * (edges - whole)
        out = (np.diff(at, axis=-1) / step).astype(np.float32)
    else:
        at = np.clip((np.arange(count) + 0.5) * step - 0.5, 0, n - 1)
        low = np.minimum(at.astype(int), max(n - 2, 0))
        part = (at - low).astype(np.float32)
        out = scan[..., low] * (1 - part)
        out += scan[..., np.minimum(low + 1, n - 1)] * part
    return np.moveaxis(out, -1, axis)


class MakeVoxelsCubic(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, size: float = 0.0) -> None:
        """Make Voxels Cubic: see the description in MakeVoxelsCubic.json."""
        spacing = [float(s) for s in dataset.spacing or (1.0, 1.0, 1.0)]
        size = size if size > 0 else min(spacing)
        shape = dataset.active_scalars.shape
        new = [max(1, int(round(n * s / size)))
               for n, s in zip(shape, spacing)]
        times = float(np.prod(new, dtype=float) / np.prod(shape, dtype=float))
        if times > 30:
            raise ValueError(f'This would make the scan {times:.0f} times '
                             'larger. Choose a larger voxel size.')
        names = list(dataset.scalars_names)
        # What gets smaller first, for less work and memory
        order = sorted(range(3), key=lambda k: new[k] / shape[k])
        self.progress.maximum = 3 * len(names)
        done = {}
        for name in names:
            old = dataset.scalars(name)
            scan = old
            for k in order:
                if self.canceled:
                    return
                if new[k] != shape[k] or spacing[k] != size:
                    scan = along(scan, k, spacing[k], size)
                self.progress.value += 1
            if np.issubdtype(old.dtype, np.integer):
                scan = np.rint(scan)
            done[name] = np.asfortranarray(scan.astype(old.dtype))
        # All at the end, so that canceling does not leave different sizes
        for name, scan in done.items():
            dataset.set_scalars(name, scan)
        dataset.spacing = [size] * 3
        print(f'The scan is now {new[0]} x {new[1]} x {new[2]} voxels of '
              f'{size:.4g}, {times:.2g} times as many as before.')
