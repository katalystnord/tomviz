import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module


def run(labels: np.ndarray, spacing: tuple[float, ...] = (1.0, 1.0, 1.0),
        **parameters) -> tuple[np.ndarray, dict, dict]:
    dataset = Dataset({'Labels': np.asfortranarray(labels.astype(np.uint8))})
    dataset.spacing = spacing
    out = load_operator_class(load_operator_module(
        'SurfaceCoverage')).transform(dataset, **parameters)
    return (out['where'].active_scalars,
            {k: v[0] for k, v in out['coverage'].columns.items()}, out)


def ball(spacing: tuple[float, ...], radius: float, cap: float,
         thick: float = 4.0, gap: float = 0.0) -> np.ndarray:
    """A ball, 1, with a coat, 2, down to cap degrees from its top."""
    half = radius + thick + gap + 4
    x, y, z = np.meshgrid(*(np.arange(-half, half + s / 2, s)
                            for s in spacing), indexing='ij')
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    out = (r <= radius).astype(np.uint8)
    coat = (r > radius + gap) & (r <= radius + gap + thick)
    tilt = (x + y + z) / np.sqrt(3) / np.maximum(r, 1e-9)
    out[coat & (tilt >= np.cos(np.radians(cap)))] = 2
    return out


@pytest.mark.parametrize('spacing', [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0)])
@pytest.mark.parametrize('cap', [40, 90])
def test_area_and_share_of_a_coated_ball(spacing: tuple[float, ...],
                                         cap: float) -> None:
    _, numbers, _ = run(ball(spacing, 24, cap), spacing)
    assert numbers['Surface Area'] == pytest.approx(4 * np.pi * 24 ** 2,
                                                    rel=0.03)
    assert numbers['Covered (%)'] == pytest.approx(
        50 * (1 - np.cos(np.radians(cap))), abs=1.5)
    assert numbers['Share of It That Touches (%)'] == 100


def test_a_gap() -> None:
    labels = ball((1.0, 1.0, 1.0), 20, 90, gap=3)
    where, numbers, _ = run(labels, near=2)
    assert numbers['Covered (%)'] == 0 and numbers['Bare (%)'] > 85
    where, numbers, _ = run(labels, gap=4)
    assert numbers['Covered (%)'] == pytest.approx(50, abs=5)
    assert set(np.unique(where)) == {0, 1, 2, 3, 4}
    assert not where[labels != 1].any()


def test_objects_and_what_is_around() -> None:
    labels = np.zeros((60, 30, 30))
    labels[5:15, 10:20, 10:20] = 1
    labels[40:50, 10:20, 10:20] = 1
    labels[15:17, 10:20, 10:20] = 2
    _, numbers, out = run(labels)
    assert numbers['Objects'] == 2 and numbers['Objects Touched (%)'] == 50
    first, second = out['objects'].columns['Covered (%)']
    assert first == pytest.approx(100 / 6, abs=2) and second == 0
    around = out['around'].columns['Covering Material (%)']
    assert around[0] > 5 and around[-1] == 0


def test_labels_that_are_not_there() -> None:
    with pytest.raises(ValueError, match='from 5 to 5. The image has 0 to 2'):
        run(ball((1.0, 1.0, 1.0), 8, 90), cover_range=(5, 5))


def test_ranges_that_meet() -> None:
    labels = ball((1.0, 1.0, 1.0), 8, 90)
    apart = run(labels)[1]
    meeting = run(labels, material_range=(0.5, 2), cover_range=(2, 3))[1]
    assert apart == meeting
    for overlapping in ((1, 1), (0.5, 2)):
        with pytest.raises(ValueError, match='must not overlap'):
            run(labels, cover_range=overlapping)


def scan(labels: np.ndarray, grays: tuple[float, ...]) -> np.ndarray:
    """What a scanner makes of labels: blurred and noisy."""
    noise = np.random.default_rng(0).normal(0, 2, labels.shape)
    return np.asfortranarray(gaussian_filter(np.choose(
        labels, grays).astype(np.float32), 1.2) + noise.astype(np.float32))


@pytest.mark.parametrize('grays', [(40, 200, 110), (40, 110, 200)])
def test_edges_are_not_a_coat(grays: tuple[float, ...]) -> None:
    labels = ball((1.0, 1.0, 1.0), 24, 90, thick=9)
    dataset = Dataset({'Scan': scan(labels, grays)})
    dataset.spacing = (1.0, 1.0, 1.0)
    middle, bright = (75, 155), (155.01, 300)
    limits = dict(material_range=bright, cover_range=middle) if (
        grays[1] > grays[2]) else dict(material_range=middle,
                                       cover_range=bright)
    with pytest.warns(UserWarning, match='between the two others'):
        out = load_operator_class(load_operator_module(
            'SurfaceCoverage')).transform(dataset, **limits)
    numbers = {k: v[0] for k, v in out['coverage'].columns.items()}
    assert numbers['Covered (%)'] == pytest.approx(50, abs=6)
    assert numbers['Surface Area'] == pytest.approx(4 * np.pi * 24 ** 2,
                                                    rel=0.1)


def test_two_images() -> None:
    labels = ball((1.0, 1.0, 1.0), 24, 90)
    dataset = Dataset({'Particles': scan(labels, (0, 100, 0)),
                       'Binder': scan(labels, (0, 0, 100))})
    dataset.spacing = (1.0, 1.0, 1.0)
    out = load_operator_class(load_operator_module(
        'SurfaceCoverage')).transform(
            dataset, material_image='Particles', material_range=(50, 300),
            cover_image='Binder', cover_range=(50, 300), gap=1)
    assert out['coverage'].columns['Covered (%)'][0] == pytest.approx(
        50, abs=6)
