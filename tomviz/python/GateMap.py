import numpy as np

from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class GateMap(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  echo: str = 'strongest', threshold: float = 0.0,
                  zero_slice: float = 0.0) -> None:
        """Gate Map (C-Scan): see the description in GateMap.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        spacing = dataset.spacing
        amplitude, depth = ultrasound.gate_map(
            scan, gate, echo, threshold, zero_slice,
            spacing[2] if spacing is not None else 1.0)
        for name in list(dataset.scalars_names):
            dataset.remove_scalars(name)
        dataset.set_scalars('Amplitude', np.asfortranarray(
            amplitude[:, :, None]))
        dataset.set_scalars('Depth', np.asfortranarray(depth[:, :, None]))
        dataset.active_name = 'Amplitude'
