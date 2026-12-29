from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class DepthGain(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  db_per_length: float = 1.0,
                  first_slice: int = 0, max_db: float = 40.0) -> None:
        """Depth Gain: see the description in DepthGain.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        spacing = dataset.spacing
        dataset.active_scalars = ultrasound.depth_gain(
            scan, db_per_length, first_slice, max_db,
            spacing[2] if spacing is not None else 1.0)
