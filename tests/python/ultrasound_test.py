import numpy as np
import pytest

from tomviz import ultrasound as us
from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module

NX, NY, NZ = 60, 48, 200
FRONT, BACK, FLAW = 40, 140, 90
FRONT_GATE = slice(15, 75)
# The flaw: a patch at a depth of 50 slices
PATCH = (slice(20, 30), slice(18, 30))


def plate(shift: np.ndarray | None = None, signed: bool = False,
          flaw: bool = True) -> np.ndarray:
    """A scan of a plate: a front echo, a back wall and a flaw that shadows
    it. shift, (x, y) or less, moves each waveform down, in slices."""
    where = np.broadcast_to(0 if shift is None else shift, (NX, NY))
    z = np.arange(NZ) - where[:, :, None]
    patch = np.zeros((NX, NY, 1))
    if flaw:
        patch[PATCH] = 1

    def echo(at: float, size: np.ndarray | float) -> np.ndarray:
        pulse = size * np.exp(-((z - at) / 4) ** 2)
        return pulse * np.cos((z - at) * 1.2) if signed else pulse

    return (echo(FRONT, 100) + echo(BACK, 60 * (1 - patch)) +
            echo(FLAW, 30 * patch)).astype(np.float32)


def passes(steps: list[int], width: int) -> np.ndarray:
    return np.repeat(steps, width)[None, :NY]


@pytest.mark.parametrize('signed', [False, True])
def test_level_surface(signed: bool) -> None:
    x, y = np.mgrid[:NX, :NY]
    wander = np.rint(8 * np.sin(x / 12) + y / 10).astype(int)
    scan = plate(wander, signed)
    scan[40:43, 10:12] = 0  # lost contact
    out, target, found = us.level_surface(scan, FRONT_GATE)
    assert (~found).sum() == 6 and not found[40:43, 10:12].any()
    # The same as the plate that did not wander, moved as a whole
    moved = plate(np.median(wander), signed)
    good = found.copy()
    error = np.abs(us.envelope(out).argmax(axis=2) -
                   us.envelope(moved).argmax(axis=2))
    assert error[good].max() <= 1
    # Clipped peaks do not move the surface
    clipped = us.level_surface(np.clip(scan, -70, 70), FRONT_GATE)[0]
    strong = us.envelope(clipped)[:, :, 100:].argmax(axis=2)[good & (
        ~np.isin(np.arange(NX), np.arange(20, 30))[:, None])]
    assert np.ptp(strong) <= 1
    blank = us.level_surface(scan + 0, FRONT_GATE, blank=True)[0]
    assert not blank[~found].any()


def test_match_passes() -> None:
    steps, gains = [0, 6, -4, 3], [1.0, 0.7, 1.2, 0.9]
    scan = plate(passes(steps, 12))
    scan *= np.repeat(gains, 12)[None, :, None]
    out, seams, shifts, found_gains = us.match_passes(scan, FRONT_GATE)
    assert seams == [12, 24, 36]
    np.testing.assert_array_equal(shifts - shifts[0], -np.array(steps))
    np.testing.assert_allclose(found_gains / found_gains[0],
                               1 / np.array(gains), rtol=0.02)
    # The passes are now one plate; the flaw is still there
    good = out[0, 0]
    np.testing.assert_allclose(out[0], np.broadcast_to(good, out[0].shape),
                               atol=2)
    assert out[PATCH][:, :, 85:95].max() > 20
    # A slope within the passes is not a step between them
    slope = us.match_passes(plate(np.arange(NY)[None] // 6), FRONT_GATE,
                            width=12)[2]
    assert np.abs(np.diff(slope)).max() <= 1


def test_match_passes_keeps_what_the_probe_repeats() -> None:
    # The probe reads brighter and deeper toward one end, in every pass
    line = np.arange(NY) % 12
    scan = plate(line[None] // 3)
    scan *= (1 + 0.02 * line)[None, :, None]
    scan[:, 36:] *= 0.8  # only the last pass is really weaker
    _, _, shifts, gains = us.match_passes(scan, FRONT_GATE, width=12)
    assert np.abs(np.diff(shifts)).max() <= 1
    np.testing.assert_allclose(gains / gains[0], [1, 1, 1, 1.25], rtol=0.03)


def test_no_passes_in_an_even_scan() -> None:
    rng = np.random.default_rng(0)
    scan = plate() * rng.normal(1, 0.02, (NX, NY, 1)).astype(np.float32)
    out, seams, _, _ = us.match_passes(scan, FRONT_GATE)
    assert seams == []
    np.testing.assert_allclose(out, scan, rtol=1e-5)


@pytest.mark.parametrize('signed', [False, True])
def test_gate_map(signed: bool) -> None:
    scan = plate(signed=signed)
    surface = us.level_surface(scan, FRONT_GATE)[1]
    size, depth = us.gate_map(scan, slice(60, 170), 'strongest', 10,
                              zero_slice=surface, slice_step=0.1)
    assert depth[0, 0] == pytest.approx(10, abs=0.11)
    assert depth[25, 25] == pytest.approx(5, abs=0.11)
    assert size[0, 0] == pytest.approx(60, rel=0.05)
    assert size[25, 25] == pytest.approx(30, rel=0.05)
    # Between the echoes there is nothing above the threshold
    size, depth = us.gate_map(scan, slice(105, 120), threshold=10)
    assert not size.any() and not depth.any()
    first = us.gate_map(scan, slice(10, 170), 'first', 20)[1]
    assert np.abs(first - surface).max() < 1


def test_cut_off() -> None:
    # The gate ends on the way up to the back wall; under the flaw there is
    # no back wall to cut off
    cut = us.cut_off(plate(), slice(60, BACK - 3), 10)
    assert cut[0, 0] and not cut[PATCH].any()
    assert not us.cut_off(plate(), slice(60, BACK + 5), 10).any()
    assert not us.cut_off(plate(), slice(60, NZ), 10).any()


def test_depth_gain() -> None:
    # An echo that loses 2 dB per mm is made level again
    z = np.arange(NZ) * 0.1
    scan = np.ones((2, 2, 1)) * 10 ** (-np.maximum(z - 4, 0) * 2 / 20)
    out = us.depth_gain(scan, 2.0, 40, 100, 0.1)
    np.testing.assert_allclose(out, 1, rtol=1e-5)
    limited = us.depth_gain(scan, 2.0, 40, 6, 0.1)
    assert (limited / scan).max() == pytest.approx(10 ** 0.3)


def test_remove_common_echoes() -> None:
    for signed in (False, True):
        out = us.remove_common_echoes(plate(signed=signed), slice(0, NZ))
        assert np.abs(out[0, 0]).max() < 1e-3
        assert us.envelope(out)[25, 25, FLAW] == pytest.approx(30, rel=0.05)
    # Beams of different strength: compared along the scan
    scan = plate() * np.linspace(0.5, 1.5, NY)[None, :, None]
    out = us.remove_common_echoes(scan, slice(0, NZ), 'x')
    assert np.abs(out[0]).max() < 1e-3 and out[25, 25, FLAW] > 25


def test_lost_contact() -> None:
    scan = plate()
    scan[5:9, 3] *= 0.1
    scan[50, 40] = 0
    lost = us.lost_contact(scan, FRONT_GATE)
    assert lost.sum() == 5 and lost[5:9, 3].all() and lost[50, 40]


def test_refuses_bad_input() -> None:
    for first, last in ((5, 5), (-1, 9), (0, NZ)):
        with pytest.raises(ValueError, match='gate'):
            us.gate_slice(NZ, first, last)
    assert us.gate_slice(NZ, 0, 0) == slice(0, NZ)
    with pytest.raises(ValueError, match='no signal'):
        us.lost_contact(np.zeros((5, 5, 9)), slice(0, 9))
    with pytest.raises(ValueError, match='depth along Z'):
        us.check_scan(np.zeros((5, 5)))


@pytest.mark.parametrize('name, arguments', [
    ('LevelSurface', {}), ('MatchPasses', {'pass_width': 12}),
    ('GateMap', {'echo': 'first', 'threshold': 5.0, 'show': 'Depth'}),
    ('DepthGain', {}),
    ('RemoveCommonEchoes', {'over': 'x'}), ('LostContactMask', {})])
def test_operators(name: str, arguments: dict) -> None:
    scan = np.asfortranarray(plate())
    before = scan.copy()
    dataset = Dataset({'scalars': scan})
    dataset.spacing = [1, 1, 0.1]
    if name != 'DepthGain':
        arguments = {'first_slice': 15, 'last_slice': 74, **arguments}
    operator = load_operator_class(load_operator_module(name))
    result = operator.transform(dataset, **arguments)
    np.testing.assert_array_equal(scan, before)  # the input is left alone
    if name == 'GateMap':
        assert dataset.scalars_names == ['Amplitude', 'Depth']
        assert dataset.active_scalars.shape == (NX, NY, 1)
        assert dataset.active_name == arguments['show']
    else:
        assert dataset.active_scalars.shape == scan.shape
    if name == 'LostContactMask':
        assert not result['label_map'].active_scalars.any()
