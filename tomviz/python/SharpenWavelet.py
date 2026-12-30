from tomviz import confocal
import tomviz.operators
from tomviz.dataset import Dataset


class SharpenWavelet(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset,
                  selected_scalars: tuple[str, ...] | None = None,
                  strength: float = 0.5, noise: float = 3.0) -> None:
        """Sharpen (Wavelet): see the description in SharpenWavelet.json."""
        names = selected_scalars or (dataset.active_name,)
        self.progress.maximum = 100
        for i, name in enumerate(names):
            scan = dataset.scalars(name)
            confocal.check_scan(scan)

            def progress(part: float) -> None:
                self.progress.value = int(100 * (i + part) / len(names))

            result = confocal.sharpen_wavelet(scan, strength, noise, progress,
                                              lambda: self.canceled)
            if self.canceled:
                return
            dataset.set_scalars(name, result)
