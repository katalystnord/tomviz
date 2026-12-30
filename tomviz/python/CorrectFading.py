import warnings

import numpy as np

from tomviz import confocal
import tomviz.operators
from tomviz.dataset import Dataset


class CorrectFading(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  selected_scalars: tuple[str, ...] | None = None,
                  first_slice: int = 0, last_slice: int = 0,
                  max_gain: float = 10.0, deeper: str = 'later') -> None:
        """Correct Fading: see the description in CorrectFading.json."""
        for name in selected_scalars or (dataset.active_name,):
            scan = dataset.scalars(name)
            confocal.check_scan(scan)
            last = last_slice or scan.shape[2] - 1
            if not 0 <= first_slice < last < scan.shape[2]:
                raise ValueError(f'Slices {first_slice} to {last} do not fit '
                                 f'a scan of {scan.shape[2]} slices')
            signal, background = confocal.slice_signal(scan)
            rate = confocal.fit_fading(signal, first_slice, last)
            change = 100 * np.expm1(-rate * (last - first_slice))
            if (rate < 0) == (deeper == 'later') and abs(change) >= 5:
                warnings.warn(
                    f'{name} is left as it was: it gets brighter deeper into '
                    'the sample, which lost light cannot do. Try slices that '
                    'the sample fills, or change Deeper into the Sample.')
                continue
            if not confocal.is_even(signal, first_slice, last):
                warnings.warn(
                    f'{name}: slices {first_slice} to {last} do not dim '
                    'evenly, as light that is lost does. The sample may end '
                    'there; try a range that it fills.')
            dataset.set_scalars(name, confocal.undo_fading(
                scan, rate, first_slice, last, background, max_gain))
            print(f'{name}: the brightness changed by {change:.0f}% from '
                  f'slice {first_slice} to {last}.')
