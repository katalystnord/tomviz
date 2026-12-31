import numpy as np

import tomviz.operators
from tomviz.dataset import Dataset


class CorrectViewingAngle(tomviz.operators.Operator):

    def transform(self, dataset: Dataset, angle: float = 52.0,
                  axis: str = 'y') -> None:
        """Correct Viewing Angle: see the description in
        CorrectViewingAngle.json."""
        if not 0 < angle <= 90:
            raise ValueError('The angle must be above 0 and at most 90')
        spacing = list(dataset.spacing or (1.0, 1.0, 1.0))
        stretch = 1 / np.sin(np.radians(angle))
        i = 'xy'.index(axis)
        before = spacing[i]
        spacing[i] = float(before * stretch)
        dataset.spacing = tuple(spacing)
        print(f'Pixels along {axis} are now {spacing[i]:.4g} instead of '
              f'{before:.4g}, {100 * (stretch - 1):.0f}% longer.')
