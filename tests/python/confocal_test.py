import numpy as np
import pytest
import scipy.signal

from tomviz import confocal
from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module

# A 63x/1.4 oil lens with green light: NA, index, excitation, emission, pinhole
OIL = (1.4, 1.518, 0.488, 0.525, 1.0)


def run(name: str, dataset: Dataset, **parameters) -> None:
    operator = load_operator_class(load_operator_module(name))
    operator.transform(dataset, **parameters)


def fading(nz: int = 40, rate: float = 0.05) -> np.ndarray:
    grain = np.random.default_rng(0).random((64, 64, nz))
    return (100 + 1000 * grain * np.exp(-rate * np.arange(nz))).astype(
        np.uint16)


def test_fading_is_undone(recwarn) -> None:
    dataset = Dataset({'a': fading(), 'b': fading()})
    dataset.spacing = (1, 1, 1)
    run('CorrectFading', dataset, selected_scalars=('a',))
    signal, background = confocal.slice_signal(dataset.scalars('a'))
    assert background == pytest.approx(100, abs=15)
    assert signal.std() < 0.05 * signal.mean()
    assert np.array_equal(dataset.scalars('b'), fading())
    assert not [w for w in recwarn if 'evenly' in str(w.message)]


def test_a_sample_that_ends_is_not_fading() -> None:
    scan = fading(rate=0)
    scan = scan * np.cos(np.arange(40) / 40 * np.pi / 2 * 0.98)
    dataset = Dataset({'a': scan})
    with pytest.warns(UserWarning, match='evenly'):
        run('CorrectFading', dataset)


def test_light_that_grows_is_not_fading() -> None:
    scan = fading()[:, :, ::-1].copy()
    dataset = Dataset({'a': scan})
    with pytest.warns(UserWarning, match='left as it was'):
        run('CorrectFading', dataset)
    assert np.array_equal(dataset.scalars('a'), scan)
    run('CorrectFading', dataset, deeper='earlier')
    signal = confocal.slice_signal(dataset.scalars('a'))[0]
    assert signal.std() < 0.05 * signal.mean()


def test_depth_factor_is_the_published_one() -> None:
    # Loginov et al. 2024: 1.532 near the glass, about 1.4 deeper
    air = confocal.depth_factor(np.array([0.01, 100]), 0.85, 1, 1.336, 0.52)
    assert air == pytest.approx([1.532, 1.4], abs=0.01)
    # An oil lens and water: above the "median" factor from about 30 um on
    median = np.sqrt((1.336 ** 2 - 0.7 ** 2) / (1.52 ** 2 - 0.7 ** 2))
    oil = confocal.depth_factor(np.array([20, 40]), 1.4, 1.52, 1.336, 0.5)
    assert oil[0] < median < oil[1]
    assert (confocal.depth_factor(np.arange(9), 1.2, 1.33, 1.33, 0.5) == 1
            ).all()


@pytest.mark.parametrize('deeper', ['later', 'earlier'])
@pytest.mark.parametrize('resample', [False, True])
def test_depth_scale(deeper: str, resample: bool) -> None:
    # Two sheets, where an oil lens shows those at 10 and 40 um in water
    true = np.array([10.0, 40.0])
    stated = true / confocal.depth_factor(true, 1.4, 1.518, 1.33, 0.52)
    z = np.arange(120) * 0.5
    scan = sum(np.exp(-((z - s) / 1.0) ** 2) for s in stated)
    scan = np.tile(scan * 1000, (4, 4, 1))
    if deeper == 'earlier':
        scan = scan[:, :, ::-1].copy()
    dataset = Dataset({'a': scan})
    dataset.spacing = (0.1, 0.1, 0.5)
    run('CorrectDepthScale', dataset, deeper=deeper, resample=resample,
        glass_slice=0 if deeper == 'later' else 119)
    line = dataset.scalars('a')[0, 0]
    sheets = scipy.signal.find_peaks(line, height=500)[0]
    apart = np.diff(sheets)[0] * dataset.spacing[2]
    assert apart == pytest.approx(30, abs=0.8)
    assert dataset.spacing[:2] == (0.1, 0.1)


def test_depth_scale_changes_once_for_all_colors() -> None:
    one, two = (Dataset({n: fading() for n in names}) for names in ('a', 'ab'))
    one.spacing = two.spacing = (0.1, 0.1, 0.5)
    run('CorrectDepthScale', one)
    run('CorrectDepthScale', two)
    assert one.spacing == two.spacing and one.spacing[2] < 0.45


def test_blur_is_that_of_the_lens() -> None:
    # Textbook widths for a closed pinhole, wavelength 0.506 um
    across, along = confocal.blur_widths((1, 1, 1), (1, 1, 1), *OIL[:4], 0.0)
    assert across == pytest.approx(0.37 * 0.506 / 1.4, rel=0.05)
    assert along == pytest.approx(
        0.64 * 0.506 / (1.518 - np.sqrt(1.518 ** 2 - 1.4 ** 2)), rel=0.05)
    # An open pinhole lets in more light from other depths
    assert confocal.blur_widths((1, 1, 1), (1, 1, 1), *OIL)[1] > along


def test_sharpen_finds_the_points() -> None:
    random = np.random.default_rng(0)
    truth = np.zeros((48, 48, 32), np.float32)
    for _ in range(12):
        truth[tuple(random.integers(6, n - 6) for n in truth.shape)] = 5000
    spacing = (0.066, 0.066, 0.13)
    otf = np.fft.rfftn(confocal.blur(truth.shape, spacing, *OIL))
    seen = np.fft.irfftn(np.fft.rfftn(truth) * otf, truth.shape,
                         axes=(0, 1, 2))
    scan = random.poisson(np.maximum(seen, 0) + 20).astype(np.uint16)
    dataset = Dataset({'a': scan})
    dataset.spacing = spacing
    run('SharpenConfocal', dataset, emission=525.0, iterations=20)
    out = dataset.scalars('a')

    def match(a: np.ndarray) -> float:
        return np.corrcoef(a.ravel(), truth.ravel())[0, 1]

    assert match(scan) < 0.4 and match(out) > 0.75
    # No light is made up or lost, also at the borders
    background = np.percentile(scan, 1)
    assert (out - background).sum() == pytest.approx(
        np.maximum(scan - background, 0).sum(), rel=0.03)


def test_smoothness_and_wavelet_on_a_dim_scan() -> None:
    random = np.random.default_rng(1)
    x, y, z = np.ogrid[:64, :64, :32]
    truth = np.zeros((64, 64, 32), np.float32)
    for _ in range(8):
        at, turn = random.integers(8, 56), random.uniform(-0.5, 0.5)
        deep = random.integers(6, 26)
        truth += np.hypot(y - at - turn * (x - 32), z - deep) < 2
    spacing = (0.08, 0.08, 0.2)
    otf = np.fft.rfftn(confocal.blur(truth.shape, spacing, *OIL))
    seen = np.fft.irfftn(np.fft.rfftn(truth) * otf, truth.shape,
                         axes=(0, 1, 2))
    scan = random.poisson(np.maximum(seen / seen.max(), 0) * 5 + 0.3)
    scan = scan.astype(np.uint16)

    def match(a: np.ndarray) -> float:
        return np.corrcoef(a.ravel(), truth.ravel())[0, 1]

    plain, smooth = (confocal.sharpen(scan, spacing, OIL, 15, 0.0, s)
                     for s in (0.0, 0.05))
    assert match(smooth) > match(plain) + 0.03
    dataset = Dataset({'a': scan})
    run('SharpenWavelet', dataset)
    assert match(dataset.scalars('a')) > match(scan) + 0.03


def test_each_color_has_its_own_light(capsys) -> None:
    dataset = Dataset({n: fading(8) for n in 'ab'})
    dataset.spacing = (0.1, 0.1, 0.2)
    dataset.metadata = {'lens': {'names': ['a', 'b'],
                                 'excitation': [405, 640],
                                 'emission': [450, 680]}}
    run('SharpenConfocal', dataset, selected_scalars=('b', 'a'), excitation=0,
        emission=0, iterations=1)
    widths = [float(line.split('point to ')[1].split()[0])
              for line in capsys.readouterr().out.splitlines()]
    assert widths[0] > 1.4 * widths[1]
    dataset.metadata = {}
    with pytest.raises(ValueError, match='excitation wavelength of a'):
        run('SharpenConfocal', dataset, excitation=0)


def test_even_light_stays_even() -> None:
    out = confocal.sharpen(np.full((24, 24, 16), 100.0), (0.07, 0.07, 0.15),
                           OIL, 10, 0.0)
    assert np.abs(out - 100).max() < 5
