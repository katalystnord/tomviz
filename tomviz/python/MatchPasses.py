from tomviz import ultrasound
import tomviz.operators
from tomviz.dataset import Dataset


class MatchPasses(tomviz.operators.Operator):

    def transform(self, dataset: Dataset,
                  first_slice: int = 0, last_slice: int = 0,
                  pass_width: int = 0, first_width: int = 0,
                  match_depth: bool = True,
                  match_brightness: bool = True) -> None:
        """Match Passes: see the description in MatchPasses.json."""
        scan = dataset.active_scalars
        ultrasound.check_scan(scan)
        gate = ultrasound.gate_slice(scan.shape[2], first_slice, last_slice)
        out, seams, shifts, gains = ultrasound.match_passes(
            scan, gate, pass_width, first_width, match_depth,
            match_brightness)
        if not seams:
            print('No passes were found; the scan is unchanged. Set the '
                  'number of lines per pass if you know it.')
            return
        print(f'Passes begin at lines {[0, *seams]}. Shifts, in slices: '
              f'{shifts.tolist()}. Gains: {gains.round(2).tolist()}.')
        dataset.active_scalars = out
