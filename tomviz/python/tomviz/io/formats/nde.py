# -*- coding: utf-8 -*-

###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################

# Ultrasonic scans in the NDE Open File Format (.nde), an open HDF5 format
# by Evident (https://ndeformat.com, MIT), which OmniScan X3 instruments
# write. /Public/Setup is a JSON text that describes the datasets: their
# axes, with offsets and resolutions in meters and seconds, and how they
# were measured.
#
# A scan with straight beams (0 degrees) over a (U, V) grid is a volume: a
# waveform into the part at each position. It opens as x = U, y = V and
# z = depth, in millimeters. The time is the round trip of the echo, so
# the depth is half of time x velocity; zero is where the instrument puts
# it, normally the part's surface. The scan of a pipe opens unrolled.
#
# Checked on three of the example files Evident publishes: the echoes of
# the back wall lie 9.5 mm apart in a 9.5 mm steel plate, 9.9 mm below the
# front in a 10 mm acrylic plate, and 5.5 mm apart in a 5.47 mm pipe.
#
# Angled beams (most weld scans) need their geometry to place an echo, and
# are refused, as are files with only computed (TFM) images.

import json

import h5py
import numpy as np

from tomviz.io import FileType, IOBase, Reader

import tomviz.internal_utils

from vtk import vtkImageData, vtkStringArray

_AXES = ['UCoordinate', 'VCoordinate', 'Ultrasound']
_PROCESSES = ('ultrasonicPhasedArray', 'ultrasonicConventional')


def _refuse(message: str) -> vtkImageData:
    print(f'Tomviz cannot open this .nde file: {message}')
    return vtkImageData()


def _velocity(group: dict) -> tuple[float, str]:
    """The wave velocity (m/s) of a group with straight beams; or 0 and why
    its waveforms are not a volume."""
    for process in group.get('processes', []):
        for name in _PROCESSES:
            if name not in process:
                continue
            settings = process[name]
            angles = [beam.get('refractedAngle')
                      for beam in settings.get('beams', [])]
            if not angles or None in angles:
                return 0, 'it does not state the angle of its beams'
            if any(abs(angle) > 0.01 for angle in angles):
                return 0, ('its beams are angled; Tomviz reads scans with '
                           'straight (0 degree) beams')
            velocity = settings.get('velocity') or 0
            return velocity, 'it does not state the wave velocity'
    return 0, 'it does not say how its waveforms were measured'


def _find_scan(setup: dict) -> tuple[dict | None, float, str]:
    """The first dataset that is a volume of waveforms and its velocity; or
    None, 0 and why there is none."""
    reason = 'it has no waveforms (AScanAmplitude)'
    for group in setup.get('groups', []):
        for dataset in group.get('datasets', []):
            if dataset.get('dataClass') != 'AScanAmplitude':
                continue
            velocity, reason = _velocity(group)
            if not velocity:
                continue
            axes = [d.get('axis') for d in dataset.get('dimensions', [])]
            if axes == _AXES:
                return dataset, velocity, ''
            reason = f'its waveforms are not on a (U, V) grid, but {axes}'
    return None, 0, reason


def _read_fortran(dataset: h5py.Dataset) -> np.ndarray:
    """The dataset in the order VTK uses, read in blocks to hold it once."""
    dtype = dataset.dtype.newbyteorder('=')
    data = np.empty(dataset.shape, dtype, order='F')
    for start in range(0, dataset.shape[0], 32):
        data[start:start + 32] = dataset[start:start + 32]
    return data


def _read(path: str) -> vtkImageData:
    with h5py.File(path, 'r') as f:
        if 'Public/Setup' not in f:
            return _refuse('it has no /Public/Setup')
        scan, velocity, reason = _find_scan(json.loads(f['Public/Setup'][()]))
        if scan is None:
            return _refuse(reason)
        axes = scan['dimensions']
        dataset = f[scan['path']]
        if dataset.shape != tuple(axis['quantity'] for axis in axes):
            return _refuse(f'its waveforms are {dataset.shape}, not the size '
                           'its setup states')
        data = _read_fortran(dataset)

    to_mm = (1e3, 1e3, velocity / 2 * 1e3)
    x, y, z = data.shape
    image_data = vtkImageData()
    image_data.SetExtent(0, x - 1, 0, y - 1, 0, z - 1)
    image_data.SetSpacing([axis['resolution'] * scale
                           for axis, scale in zip(axes, to_mm)])
    image_data.SetOrigin([axis.get('offset', 0) * scale
                          for axis, scale in zip(axes, to_mm)])
    tomviz.internal_utils.set_array(image_data, data)
    units = vtkStringArray()
    units.SetName('units')
    units.SetNumberOfValues(3)
    for i in range(3):
        units.SetValue(i, 'mm')
    image_data.GetFieldData().AddArray(units)
    return image_data


class NdeBase(IOBase):

    @staticmethod
    def file_type() -> FileType:
        return FileType('NDE ultrasonic scan', ['nde'])


class NdeReader(Reader, NdeBase):

    def read(self, path: str) -> vtkImageData:
        return _read(path)
