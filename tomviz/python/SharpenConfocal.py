import warnings

from tomviz import confocal
import tomviz.operators
from tomviz.dataset import Dataset


class SharpenConfocal(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset,
                  selected_scalars: tuple[str, ...] | None = None,
                  na: float = 1.4, lens_index: float = 1.518,
                  excitation: float = 488.0, emission: float = 520.0,
                  pinhole: float = 1.0, iterations: int = 15) -> None:
        """Sharpen (Deconvolution): see the description in
        SharpenConfocal.json."""
        confocal.check_lens(na, lens_index)
        if dataset.spacing is None:
            raise ValueError('The voxel size is not known')
        names = selected_scalars or (dataset.active_name,)
        lens = (na, lens_index, excitation / 1000, emission / 1000, pinhole)
        across, along = confocal.blur_widths((1, 1, 1), (1, 1, 1), *lens)
        print(f'This lens blurs a point to {across:.3g} across and '
              f'{along:.3g} along the depth, in micrometers.')
        x, y, z = dataset.spacing
        if max(x, y) > across and z > along:
            warnings.warn(
                f'The voxels, {x:.3g} x {y:.3g} x {z:.3g}, are larger than '
                'the blur, so there is little to sharpen. Is the voxel size '
                'in micrometers?')
        self.progress.maximum = 100
        for i, name in enumerate(names):
            scan = dataset.scalars(name)
            confocal.check_scan(scan)

            def progress(part: float) -> None:
                self.progress.value = int(100 * (i + part) / len(names))

            background = confocal.slice_signal(scan)[1]
            result = confocal.sharpen(scan, dataset.spacing, lens, iterations,
                                      background, progress,
                                      lambda: self.canceled)
            if self.canceled:
                return
            dataset.set_scalars(name, result)
