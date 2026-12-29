from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class LevelSurface(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  min_fraction: float = 0.2, blank: bool = False) -> None:
        """Level Surface: see the description in LevelSurface.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        out, target, found = ultrasound.level_surface(
            scan, gate, min_fraction, blank)
        print(f'The front echo now begins at slice {target}. It was not '
              f'found at {(~found).sum()} of {found.size} positions '
              f'({(~found).mean():.1%}).')
        dataset.active_scalars = out
