from types import ModuleType

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module

BLEED = {'donor_bleed': 0.8, 'acceptor_bleed': 0.12}
G = 3.0


@pytest.fixture(scope='module')
def fret() -> ModuleType:
    return load_operator_module('FRETEfficiency')


def images(efficiency: float, donors: float = 1.0, acceptors: float = 1.0,
           seed: int = 0) -> list[np.ndarray]:
    """Donor, FRET and acceptor of a cell, with bleed-through, a background of
    100 and noise."""
    where = np.zeros((90, 80, 1))
    where[25:60, 20:55] = 1
    where = gaussian_filter(where, (1, 1, 0))
    donor = 3000 * donors * (1 - efficiency) * where
    acceptor = 4000 * acceptors * where
    light = (3000 * donors * efficiency * G * where + 0.8 * donor +
             0.12 * acceptor)
    random = np.random.default_rng(seed)
    return [np.asfortranarray(random.poisson(i + 100).astype(np.uint16))
            for i in (donor, light, acceptor)]


def run(module: ModuleType, series: list[list[np.ndarray]],
        **parameters) -> tuple[Dataset, dict]:
    arrays = {f'{name} @{t + 1}' if t else name: image
              for t, three in enumerate(series)
              for name, image in zip(('D', 'F', 'A'), three)}
    dataset = Dataset(arrays)
    dataset.spacing = (0.1, 0.1, 1.0)
    if len(series) > 1:
        dataset.metadata = {'time_points': [5.0 + 10 * t
                                            for t in range(len(series))]}
    out = load_operator_class(module).transform(dataset, **parameters)
    return out['efficiency'], out['numbers'].columns


def test_over_time_while_the_acceptor_fades(fret: ModuleType) -> None:
    real = [0.2, 0.35, 0.25]
    child, numbers = run(fret, [images(e, acceptors=1 - 0.2 * t, seed=t)
                                for t, e in enumerate(real)],
                         g_factor=G, **BLEED)
    assert numbers['FRET Efficiency (%)'] / 100 == pytest.approx(real,
                                                                 abs=0.01)
    assert list(numbers['Time (s)']) == [0, 10, 20]
    assert child.metadata['time_points'] == [5, 15, 25]
    second = child.scalars('FRET Efficiency @2')
    assert np.median(second[30:55, 25:50]) == pytest.approx(0.35, abs=0.01)
    assert not second[:15].any()
    low, high = child.metadata['map_range']
    assert low < 0.2 and 0.35 < high < 0.5


def test_constants_from_control_scans(fret: ModuleType,
                                      capsys: pytest.CaptureFixture) -> None:
    run(fret, [images(0, acceptors=0)], scan='donor')
    assert 'Donor Bleed-Through is 0.80' in capsys.readouterr().out
    run(fret, [images(0, donors=0)], scan='acceptor')
    assert 'Acceptor Bleed-Through is 0.12' in capsys.readouterr().out
    run(fret, [images(0.4)], scan='linked', known_efficiency=40, **BLEED)
    said = capsys.readouterr().out
    assert float(said.split('G Factor is ')[1].split()[0]
                 ) == pytest.approx(G, rel=0.03)


def test_no_fret_is_zero(fret: ModuleType) -> None:
    _, numbers = run(fret, [images(0)], g_factor=G, **BLEED)
    assert abs(numbers['FRET Efficiency (%)'][0]) < 0.5


def test_images_that_are_apart(fret: ModuleType,
                               capsys: pytest.CaptureFixture) -> None:
    """The donor image is shifted, turned and stretched."""
    three = images(0.3)
    motion = np.array([1.6, -1.2, 0.4, 0.8, -0.8, 0.4])
    three[0] = np.asfortranarray(fret.moved(three[0].astype(np.float32),
                                            motion))

    def spread(align: bool) -> float:
        child, _ = run(fret, [three], g_factor=G, align_images=align, **BLEED)
        values = child.scalars('FRET Efficiency')[24:61, 19:56]
        return float(np.abs(values[values > 0] - 0.3).max())

    assert spread(False) > 0.25
    assert 'moved' not in capsys.readouterr().out
    assert spread(True) < 0.1
    said = capsys.readouterr().out
    assert 'donor image was moved by up to' in said
    assert 'acceptor image is in place' in said


def test_what_it_warns_of(fret: ModuleType) -> None:
    with pytest.warns(UserWarning, match='bleed-through is 0'):
        run(fret, [images(0.2)], g_factor=G)
    full = images(0.2)
    full[1] = np.minimum(full[1], 2000)
    with pytest.warns(UserWarning, match='at its highest value'):
        run(fret, [full], g_factor=G, **BLEED)
    with pytest.raises(ValueError, match='three images'):
        run(fret, [images(0.2)[:2]])
