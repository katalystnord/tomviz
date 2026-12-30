import warnings

from tomviz import confocal
import tomviz.operators
from tomviz.dataset import Dataset


class SharpenConfocal(tomviz.operators.CancelableOperator):

    @staticmethod
    def from_file(dataset: Dataset, name: str, kind: str) -> float:
        """A wavelength of one color, as the reader of the file gave it."""
        lens = dataset.metadata.get('lens', {})
        colors = dict(zip(lens.get('names', []), lens.get(kind, [])))
        if name not in colors:
            raise ValueError(f'The file does not state the {kind} wavelength '
                             f'of {name}: enter it')
        return colors[name]

    def transform(self, dataset: Dataset,
                  selected_scalars: tuple[str, ...] | None = None,
                  na: float = 1.4, lens_index: float = 1.518,
                  excitation: float = 488.0, emission: float = 520.0,
                  pinhole: float = 1.0, iterations: int = 15,
                  smoothness: float = 0.0) -> None:
        """Sharpen (Deconvolution): see the description in
        SharpenConfocal.json."""
        confocal.check_lens(na, lens_index)
        if dataset.spacing is None:
            raise ValueError('The voxel size is not known')
        names = selected_scalars or (dataset.active_name,)
        x, y, z = dataset.spacing
        self.progress.maximum = 100
        for i, name in enumerate(names):
            scan = dataset.scalars(name)
            confocal.check_scan(scan)
            light = [value or self.from_file(dataset, name, kind)
                     for kind, value in (('excitation', excitation),
                                         ('emission', emission))]
            lens = (na, lens_index, light[0] / 1000, light[1] / 1000, pinhole)
            across, along = confocal.blur_widths((1, 1, 1), (1, 1, 1), *lens)
            print(f'{name}: this lens blurs a point to {across:.3g} across '
                  f'and {along:.3g} along the depth, in micrometers.')
            if max(x, y) > across and z > along:
                warnings.warn(
                    f'{name}: the voxels, {x:.3g} x {y:.3g} x {z:.3g}, are '
                    'larger than the blur, so there is little to sharpen. Is '
                    'the voxel size in micrometers?')

            def progress(part: float) -> None:
                self.progress.value = int(100 * (i + part) / len(names))

            background = confocal.slice_signal(scan)[1]
            result = confocal.sharpen(scan, dataset.spacing, lens, iterations,
                                      background, smoothness, progress,
                                      lambda: self.canceled)
            if self.canceled:
                return
            dataset.set_scalars(name, result)
