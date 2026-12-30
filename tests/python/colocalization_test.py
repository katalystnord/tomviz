from types import ModuleType

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module


@pytest.fixture(scope='module')
def co() -> ModuleType:
    return load_operator_module('Colocalization')


def spots(seed: int) -> np.ndarray:
    random = np.random.default_rng(seed)
    return 3000 * gaussian_filter(
        (random.random((96, 80, 12)) > 0.997).astype(float), 1.5)


def scan(light: np.ndarray, seed: int) -> np.ndarray:
    return np.asfortranarray(
        np.random.default_rng(seed).poisson(light + 5).astype(np.uint16))


def run(module: ModuleType, a: np.ndarray, b: np.ndarray,
        **parameters) -> tuple[dict, dict]:
    dataset = Dataset({'a': a, 'b': b})
    dataset.spacing = (0.1, 0.1, 0.3)
    out = load_operator_class(module).transform(dataset, **parameters)
    columns = out['colocalization'].columns
    return out, {name: float(columns[name][0]) for name in module.COLUMNS}


def test_shared_and_unrelated(co: ModuleType) -> None:
    out, same = run(co, scan(spots(1), 3), scan(spots(1) / 2 + spots(2) / 2, 4))
    assert same['Manders M1'] > 2.5 * same['M1 by Chance']
    assert same['Chance Reaches Pearson (%)'] == 0
    kinds = out['where'].scalars('Colocalization')
    assert 100 * (kinds == 3).mean() == pytest.approx(same['Both (%)'])
    names, colors = zip(*out['where'].metadata['labels'])
    assert names[1:] == ('Only a', 'Only b', 'Both')
    assert colors[1][3] < 0.2 and colors[3][3] == 1
    moved = out['moved'].columns
    peak = np.argmax(moved['Pearson'])
    assert abs(moved['Moved Along X'][peak]) < 1e-9

    _, other = run(co, scan(spots(1), 3), scan(spots(2), 4))
    assert other['Manders M1'] == pytest.approx(other['M1 by Chance'],
                                                abs=0.06)
    assert other['Chance Reaches Pearson (%)'] > 5


def test_moving_is_moving(co: ModuleType) -> None:
    a, b = scan(spots(1), 3).astype(float), scan(spots(2), 4).astype(float)
    in_a, in_b = a > 30, b > 25
    maps = co.moved(a, b, in_a, in_b)
    for x, y in ((0, 0), (7, 0), (-3, 11)):
        there, in_there = (np.roll(c, (x, y), (0, 1)) for c in (b, in_b))
        assert maps[:, x, y] == pytest.approx(
            co.measure(a, there, in_a, in_there), abs=1e-9)


def test_costes(co: ModuleType) -> None:
    light = spots(1)
    a, b = scan(light, 3), scan(light / 2, 4)
    first, second = co.costes(a, b)
    # Above the background of 5 counts, and far below the spots
    assert 5 < first < 30 and 5 < second < 30
    assert co.costes(a, a.max() - a) is None


def test_two_colors_are_needed(co: ModuleType) -> None:
    with pytest.raises(ValueError, match='Select two colors'):
        run(co, scan(spots(1), 3), scan(spots(2), 4),
            selected_scalars=('a',))
