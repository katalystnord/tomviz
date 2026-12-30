# -*- coding: utf-8 -*-

###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################

# Stacks from the makers of light microscopes: Zeiss (.czi), Leica (.lif),
# Nikon (.nd2) and Olympus or Evident (.oib, .oir). The files are read by the
# packages czifile, liffile, nd2, oiffile and oirfile (all BSD licensed and on
# conda-forge), which Tomviz does not require: without the one for a file it
# says which is missing.
#
# A file opens as one array per color, named as in the microscope software, in
# micrometers. It can hold several images: the one with the most voxels is
# read. A time series has the arrays of all its time points, one after the
# other, and their times in time_points in the field data: Tomviz makes a
# series of steps of them. The arrays channel_names and channel_colors
# in the field data make Tomviz show each color as a volume of its own; the
# OME-TIFF reader gives the same. What is known of the lens goes into arrays
# lens_*, from which the Confocal operators take their settings.

import importlib
import math
from dataclasses import dataclass, field
from xml.etree import ElementTree

import numpy as np

from tomviz.io import FileType, IOBase, Reader

import tomviz.internal_utils

from vtk import (vtkDoubleArray, vtkImageData, vtkStringArray,
                 vtkUnsignedCharArray)

# For colors the file does not tell apart
_COLORS = ((0, 114, 255), (0, 255, 0), (255, 0, 0),
           (255, 0, 255), (255, 255, 0), (0, 255, 255))
_NAMED = {'blue': (0, 0, 255), 'green': (0, 255, 0), 'red': (255, 0, 0),
          'cyan': (0, 255, 255), 'magenta': (255, 0, 255),
          'yellow': (255, 255, 0)}
_MICROMETERS = {'meter': 1e6, 'm': 1e6, 'millimeter': 1e3, 'mm': 1e3,
                'micrometer': 1.0, 'um': 1.0, 'nanometer': 1e-3, 'nm': 1e-3}


@dataclass
class Scan:
    """What a package read: the array, its axes as letters, the voxel size
    (x, y, z) in micrometers, and what is known of the colors."""
    array: np.ndarray
    axes: tuple[str, ...]
    spacing: dict[str, float]
    names: list[str] = field(default_factory=list)
    colors: list[tuple[int, int, int] | None] = field(default_factory=list)
    # na, index and pinhole (in Airy units): one value; excitation and
    # emission, in nanometers: one for each color
    lens: dict[str, list[float]] = field(default_factory=dict)
    # Of each time point, in seconds
    times: list[float] = field(default_factory=list)


def _spacing(image) -> dict[str, float]:
    """From the coordinates of the voxels, which czifile, liffile and
    oirfile give the same way."""
    units = getattr(image, 'coord_units', {})
    out = {}
    for axis in 'XYZ':
        at = image.coords.get(axis)
        if at is not None and len(at) > 1:
            # liffile gives no units: it is always meters
            scale = _MICROMETERS.get(units.get(axis, 'meter'), 1.0)
            out[axis] = abs(float(at[-1]) - float(at[0])) / (
                len(at) - 1) * scale
    return out


def _times(image) -> list[float]:
    """In seconds, from the same coordinates."""
    at = image.coords.get('T')
    return [] if at is None else [float(value) for value in at]


def _hex(color: str | None) -> tuple[int, int, int] | None:
    """#AARRGGBB, as Zeiss writes it, or #RRGGBB."""
    text = (color or '').lstrip('#')[-6:]
    return tuple(bytes.fromhex(text)) if len(text) == 6 else None


def _numbers(values) -> list[float]:
    """The values as numbers, or nothing if one of them is not known."""
    try:
        out = [float(value) for value in values]
    except (TypeError, ValueError):
        return []
    return out if all(0 < value < 1e5 for value in out) else []


def _only(values) -> list[float]:
    """The one number that all the values are, or nothing."""
    found = _numbers(set(values))
    return found if len(found) == 1 else []


def _leica_light(root, count: int) -> tuple[list[float], list[float]]:
    """The laser and the middle of the band of each detector in use. A laser
    makes light of longer waves than its own."""
    bands, used = {}, []
    for band in root.iter('MultiBand'):
        bands.setdefault(band.get('Channel'), [
            float(band.get('TargetWaveLengthBegin', 0)),
            float(band.get('TargetWaveLengthEnd', 0))])
    for detector in root.iter('Detector'):
        channel = detector.get('Channel')
        if detector.get('IsActive') == '1' and channel in bands and (
                channel not in used):
            used.append(channel)
    lasers = {float(line.get('LaserLine', 0))
              for line in root.iter('LaserLineSetting')
              if float(line.get('IntensityDev', 0)) > 0}
    if len(used) != count:
        return [], []
    return (_numbers(max((laser for laser in lasers if laser < bands[c][0]),
                         default=None) for c in used),
            _numbers(sum(bands[c]) / 2 for c in used))


def _read_czi(module, path: str) -> Scan:
    with module.CziFile(path) as f:
        image = max(f.scenes.values(), key=lambda scene: scene.size)
        channels = image.channels or {}
        root = ElementTree.fromstring(f.metadata() or '<none/>')
        return Scan(image.asarray(), tuple(image.dims), _spacing(image),
                    list(channels),
                    [_hex(c.get('Color')) for c in channels.values()],
                    {'na': _only(e.text for e in root.iter('LensNA')),
                     'index': _only(e.text for s in root.iter(
                         'ObjectiveSettings') for e in s.iter(
                             'RefractiveIndex')),
                     'pinhole': _only(e.text for e in root.iter(
                         'PinholeSizeAiry')),
                     'excitation': _numbers(c.get('ExcitationWavelength')
                                            for c in channels.values()),
                     'emission': _numbers(c.get('EmissionWavelength')
                                          for c in channels.values())},
                    _times(image))


def _read_lif(module, path: str) -> Scan:
    with module.LifFile(path) as f:
        image = max(f.images, key=lambda image: image.size)
        root = image.xml_element
        found = [e.get('LUTName', '') for e in root.iter('ChannelDescription')]

        def setting(name: str) -> list[float]:
            return _only(e.get(name) for e in root.iter(
                'ATLConfocalSettingDefinition') if e.get(name))

        excitation, emission = _leica_light(root, len(found))
        return Scan(image.asarray(), tuple(image.dims), _spacing(image), [],
                    [_NAMED.get(name.lower()) for name in found],
                    {'na': setting('NumericalAperture'),
                     'index': setting('RefractionIndex'),
                     'pinhole': setting('PinholeAiry'),
                     'excitation': excitation, 'emission': emission},
                    _times(image))


def _read_oir(module, path: str) -> Scan:
    with module.OirFile(path) as f:
        names = [str(name) for name in f.coords.get('C', [])]
        return Scan(f.asarray(), tuple(f.dims), _spacing(f), names,
                    times=_times(f))


def _read_nd2(module, path: str) -> Scan:
    with module.ND2File(path) as f:
        size = f.voxel_size()
        found = f.metadata.channels or []
        channels = [c.channel for c in found]
        # An image of the sequence for each step of T, and of Z within it
        axes = [a for a in f.sizes if a not in 'CYXS']
        step = math.prod(f.sizes[a] for a in axes[1:])
        times = [f.frame_metadata(i * step).channels[0].time.relativeTimeMs
                 / 1000 for i in range(f.sizes['T'])
                 ] if axes[:1] == ['T'] else []
        return Scan(f.asarray(), tuple(f.sizes),
                    {'X': size.x, 'Y': size.y, 'Z': size.z},
                    [c.name for c in channels],
                    [(c.color.r, c.color.g, c.color.b) for c in channels],
                    {'na': _only(c.microscope.objectiveNumericalAperture
                                 for c in found),
                     'index': _only(c.microscope.immersionRefractiveIndex
                                    for c in found),
                     'excitation': _numbers(c.excitationLambdaNm
                                            for c in channels),
                     'emission': _numbers(c.emissionLambdaNm
                                          for c in channels)}, times)


def _oib_number(value) -> float:
    """Some versions write 211.761 as "211,761.0"."""
    if isinstance(value, str):
        whole, _, rest = value.partition(',')
        value = f'{whole}.{rest.split(".")[0]}' if rest else whole
    return float(value)


def _read_oib(module, path: str) -> Scan:
    with module.OifFile(path) as f:
        settings, spacing, times = f.mainfile, {}, []
        for i in range(9):
            axis = settings.get(f'Axis {i} Parameters Common', {})
            code, count = axis.get('AxisCode'), int(axis.get('MaxSize', 0))
            if code == 'T' and count > 1 and axis.get('PixUnit') == 'ms':
                times = np.linspace(_oib_number(axis['StartPosition']) / 1000,
                                    _oib_number(axis['EndPosition']) / 1000,
                                    count).tolist()
            scale = _MICROMETERS.get(axis.get('PixUnit'))
            if code not in ('X', 'Y', 'Z') or count < 2 or scale is None:
                continue
            length = abs(_oib_number(axis['EndPosition']) -
                         _oib_number(axis['StartPosition']))
            # Rows and columns fill the length, slices are at its ends
            spacing[code] = length * scale / (count - (code == 'Z'))
        channels = [settings.get(f'Channel {i + 1} Parameters', {})
                    for i in range(f.shape[f.axes.index('C')]
                                   if 'C' in f.axes else 1)]
        return Scan(f.asarray(), tuple(f.axes), spacing,
                    [str(c.get('DyeName') or '') for c in channels], [],
                    {kind.lower(): _numbers(c.get(f'{kind}Wavelength')
                                            for c in channels)
                     for kind in ('Excitation', 'Emission')}, times)


_PACKAGES = {'czi': ('czifile', _read_czi), 'lif': ('liffile', _read_lif),
             'nd2': ('nd2', _read_nd2), 'oib': ('oiffile', _read_oib),
             'oir': ('oirfile', _read_oir)}


def channels(scan: Scan) -> tuple[list[np.ndarray], str]:
    """The colors as arrays (x, y, z), at each time point after the other, and
    what of the file was left out. Spectral steps count as colors; other axes
    are read at their first position."""
    array, axes, left_out = scan.array, list(scan.axes), []
    if axes[-1] == 'S' and array.shape[-1] in (3, 4):
        raise ValueError('it is a color photograph, not a stack of light '
                         'measurements')
    for axis in [a for a in axes if a not in 'XYZCLT']:
        i = axes.index(axis)
        if array.shape[i] > 1:
            left_out.append(f'{array.shape[i]} positions along {axis}')
        array = array.take(0, axis=i)
        axes.pop(i)
    if 'X' not in axes or 'Y' not in axes:
        raise ValueError(f'its axes are {scan.axes}, not an image')
    for axis in 'ZLCT':
        if axis not in axes:
            array, axes = array[None], [axis] + axes
    array = array.transpose([axes.index(a) for a in 'TCLXYZ'])
    array = array.reshape(-1, *array.shape[3:])
    # The first row is the top of the picture, so it is the highest y
    return list(array[:, :, ::-1]), ', '.join(left_out)


def _label(scan: Scan, count: int) -> tuple[list[str], list[tuple]]:
    """A name and a color for each array, all different."""
    names = list(scan.names) if len(scan.names) == count else [''] * count
    colors = list(scan.colors) if len(scan.colors) == count else [None] * count
    for i in range(count):
        names[i] = names[i] or f'Channel {i + 1}'
        if names[i] in names[:i]:
            names[i] += f' ({i + 1})'
        # White and black do not tell colors apart
        if colors[i] is None or len(set(colors[i])) == 1 or (
                colors[i] in colors[:i]):
            free = [c for c in _COLORS if c not in colors]
            colors[i] = free[0] if free else _COLORS[i % len(_COLORS)]
    return names, colors


def to_image(scan: Scan) -> vtkImageData:
    arrays, left_out = channels(scan)
    if left_out:
        print(f'Tomviz reads the first of {left_out}')
    steps = scan.array.shape[scan.axes.index('T')] if 'T' in scan.axes else 1
    count = len(arrays) // steps
    names, colors = _label(scan, count)
    x, y, z = arrays[0].shape
    image = vtkImageData()
    image.SetExtent(0, x - 1, 0, y - 1, 0, z - 1)
    image.SetSpacing([scan.spacing.get(a) or 1.0 for a in 'XYZ'])
    for i, array in enumerate(arrays):
        name = names[i % count] + (f' @{i // count + 1}' if i >= count else '')
        tomviz.internal_utils.set_array(image, np.asfortranarray(array),
                                        name=name)
    image.GetPointData().SetActiveScalars(names[0])

    units = vtkStringArray()
    units.SetName('units')
    for _ in range(3):
        units.InsertNextValue('um')
    image.GetFieldData().AddArray(units)
    for kind, values in scan.lens.items():
        if len(values) == (count if kind in ('excitation', 'emission')
                           else 1):
            array = vtkDoubleArray()
            array.SetName(f'lens_{kind}')
            for value in values:
                array.InsertNextValue(value)
            image.GetFieldData().AddArray(array)
    if steps > 1:
        rising = len(scan.times) == steps and np.all(np.diff(scan.times) > 0)
        when = vtkDoubleArray()
        when.SetName('time_points')
        for i in range(steps):
            when.InsertNextValue(scan.times[i] - scan.times[0] if rising
                                 else math.nan)
        image.GetFieldData().AddArray(when)
    if count > 1:
        labels = vtkStringArray()
        labels.SetName('channel_names')
        shades = vtkUnsignedCharArray()
        shades.SetName('channel_colors')
        shades.SetNumberOfComponents(3)
        for name, color in zip(names, colors):
            labels.InsertNextValue(name)
            shades.InsertNextTuple3(*color)
        image.GetFieldData().AddArray(labels)
        image.GetFieldData().AddArray(shades)
    return image


class MicroscopeBase(IOBase):

    @staticmethod
    def file_type() -> FileType:
        return FileType('Zeiss, Leica, Nikon and Olympus microscopes',
                        list(_PACKAGES))


class MicroscopeReader(Reader, MicroscopeBase):

    def read(self, path: str) -> vtkImageData:
        package, read = _PACKAGES[path.rsplit('.', 1)[-1].lower()]
        try:
            module = importlib.import_module(package)
        except ImportError:
            print(f'Tomviz needs the Python package {package} to open this '
                  f'file: conda install -c conda-forge {package}')
            return vtkImageData()
        try:
            return to_image(read(module, path))
        except ValueError as error:
            print(f'Tomviz cannot open this file: {error}')
            return vtkImageData()
