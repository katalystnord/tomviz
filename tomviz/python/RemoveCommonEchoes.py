from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class RemoveCommonEchoes(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  over: str = 'scan') -> None:
        """See the description in RemoveCommonEchoes.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        dataset.active_scalars = ultrasound.remove_common_echoes(
            scan, gate, over)
