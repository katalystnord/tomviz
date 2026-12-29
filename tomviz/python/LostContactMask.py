import numpy as np

from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class LostContactMask(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  min_fraction: float = 0.2) -> dict:
        """Lost Contact Mask: see the description in LostContactMask.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        lost = ultrasound.lost_contact(scan, gate, min_fraction)
        print(f'Lost contact at {lost.sum()} of {lost.size} positions '
              f'({lost.mean():.1%}).')
        label_map = dataset.create_child_dataset()
        labels = np.zeros(scan.shape, np.uint8, order='F')
        labels[lost] = 1
        label_map.active_scalars = labels
        return {'label_map': label_map}
