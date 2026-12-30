import numpy as np

from tomviz import confocal
import tomviz.operators
from tomviz.dataset import Dataset


class CorrectDepthScale(tomviz.operators.Operator):

    def transform(self, dataset: Dataset, na: float = 1.4,
                  lens_index: float = 1.518, sample_index: float = 1.33,
                  wavelength: float = 520.0, glass_slice: float = 0.0,
                  deeper: str = 'later', resample: bool = False) -> None:
        """Correct Depth Scale: see the description in
        CorrectDepthScale.json."""
        confocal.check_scan(dataset.active_scalars)
        confocal.check_lens(na, lens_index, sample_index)
        if dataset.spacing is None:
            raise ValueError('The voxel size is not known')
        x, y, step = dataset.spacing
        way = 1 if deeper == 'later' else -1
        slices = np.arange(dataset.active_scalars.shape[2])
        stated = way * (slices - glass_slice) * step
        if stated.max() <= 0:
            raise ValueError('No slice is deeper than the cover glass')
        true = way * confocal.true_depth(stated, na, lens_index, sample_index,
                                         wavelength / 1000)
        mean = (true[-1] - true[0]) / (slices[-1] * step)
        if resample:
            for name in dataset.scalars_names:
                scan, new_step = confocal.resample_depth(
                    dataset.scalars(name), true)
                dataset.set_scalars(name, scan)
        else:
            new_step = step * mean
        dataset.spacing = (x, y, float(new_step))
        print(f'Depths are {mean:.3f} times what the microscope states; '
              f'the slices are now {new_step:.4g} apart instead of '
              f'{step:.4g}.')
