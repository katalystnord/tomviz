import warnings

import numpy as np

from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class GateMap(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  echo: str = 'strongest', threshold: float = 0.0,
                  zero_slice: float = 0.0, show: str = 'Amplitude') -> None:
        """Gate Map (C-Scan): see the description in GateMap.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        spacing = dataset.spacing
        size = ultrasound.envelope(scan)
        amplitude, depth = ultrasound.gate_map(
            size, gate, echo, threshold, zero_slice,
            spacing[2] if spacing is not None else 1.0)
        cut = ultrasound.cut_off(size, gate, threshold)
        for name in list(dataset.scalars_names):
            dataset.remove_scalars(name)
        dataset.set_scalars('Amplitude', np.asfortranarray(
            amplitude[:, :, None]))
        dataset.set_scalars('Depth', np.asfortranarray(depth[:, :, None]))
        dataset.active_name = show
        if cut.any():
            message = (
                f'Gate Map: at {cut.sum()} of {cut.size} positions the '
                'strongest echo goes on below the last slice of the gate, so '
                'its size and depth are wrong there. Try a later last slice.')
            # A warning opens the Messages panel: not for a few stray ones
            if cut.mean() > 0.005:
                warnings.warn(message)
            else:
                print(message)
