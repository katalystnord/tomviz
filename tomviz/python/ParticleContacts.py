"""Contacts between particles in a label map: which particles touch,
over what area, and in which direction, with the coordination number of
each particle and the fabric tensor of the contacts.

Two particles touch where their voxels share a face. The sum of those
faces' normals, each pointing from the lower label to the higher and
weighted by its area, gives the contact: its direction is the contact
normal and its length the contact area. For a flat contact, these are
the plane's normal and area, even though the voxel faces form a
staircase, whose own area is larger by up to a factor of the square
root of 3 (given too, as the voxel face area). Labels of 0 and below
are background.

Particles cut by the edge of the volume have contacts outside it, so
the mean coordination number is also given for the particles that do
not touch the edge.

The fabric tensor is the mean of n n^T over the contacts' unit normals
n. Its eigenvalues sum to 1; equal eigenvalues mean contacts in every
direction alike, and the first eigenvector is the direction most
contacts face (of no meaning when the two largest eigenvalues are
equal: the tensor itself is given too).
"""

from typing import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

CONTACT_COLUMNS = ['Particle A', 'Particle B', 'Contact Area',
                   'Voxel Face Area', 'Normal X', 'Normal Y', 'Normal Z']
PARTICLE_COLUMNS = ['Particle', 'Coordination Number', 'Contact Area',
                    'Touches Edge']
SUMMARY_COLUMNS = ['Particles', 'Contacts', 'Mean Coordination Number',
                   'Mean Coordination Number (inside)',
                   'Fabric Eigenvalue 1', 'Fabric Eigenvalue 2',
                   'Fabric Eigenvalue 3', 'Fabric Direction X',
                   'Fabric Direction Y', 'Fabric Direction Z',
                   'Fabric XX', 'Fabric YY', 'Fabric ZZ', 'Fabric XY',
                   'Fabric XZ', 'Fabric YZ']


def contacts(labels: np.ndarray, spacing: tuple[float, float, float],
             should_stop: Callable[[], bool] | None = None,
             particles: np.ndarray | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                        np.ndarray] | None:
    """The pairs of touching labels (m, 2), lower label first, the area
    of each contact (m,), its unit normal (m, 3), pointing from the
    lower label to the higher, and the area of its voxel faces (m,).
    particles: the labels above 0, sorted, if known. None if stopped."""
    if particles is None:
        particles = np.unique(labels[labels > 0])
    n = max(len(particles), 1)
    keys, signs = [], []
    for k in range(3):
        if should_stop is not None and should_stop():
            return None
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[k], hi[k] = slice(None, -1), slice(1, None)
        a, b = labels[tuple(lo)], labels[tuple(hi)]
        touch = (a != b) & (a > 0) & (b > 0)
        # Numbered 0..n-1, so that the key fits whatever the labels
        a = np.searchsorted(particles, a[touch])
        b = np.searchsorted(particles, b[touch])
        keys.append(np.minimum(a, b) * n + np.maximum(a, b))
        signs.append(np.where(a < b, 1, -1).astype(np.int8))
    pairs, which = np.unique(np.concatenate(keys), return_inverse=True)
    m = len(pairs)
    normal = np.zeros((m, 3))
    faces = np.zeros(m)
    at = 0
    for k in range(3):
        face = np.prod([s for i, s in enumerate(spacing) if i != k])
        mine = which[at:at + len(keys[k])]
        at += len(keys[k])
        normal[:, k] = face * np.bincount(mine, signs[k], m)
        faces += face * np.bincount(mine, minlength=m)
    area = np.linalg.norm(normal, axis=1)
    # Faces that cancel out (a contact wrapped around a corner both
    # ways) leave no direction
    with np.errstate(invalid='ignore', divide='ignore'):
        normal = normal / area[:, None]
    pairs = particles[np.column_stack([pairs // n, pairs % n])] if m else \
        np.zeros((0, 2), labels.dtype)
    return pairs, area, normal, faces


def touches_edge(labels: np.ndarray) -> np.ndarray:
    """The labels found on any face of the volume."""
    faces = [labels[0], labels[-1], labels[:, 0], labels[:, -1],
             labels[:, :, 0], labels[:, :, -1]]
    return np.unique(np.concatenate([f.ravel() for f in faces]))


def fabric(normals: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigenvalues (largest first) of the mean of n n^T, the
    eigenvector of the largest (its largest component positive), and
    the tensor as XX, YY, ZZ, XY, XZ, YZ."""
    n = normals[np.isfinite(normals).all(axis=1)]
    if not len(n):
        return np.full(3, np.nan), np.full(3, np.nan), np.full(6, np.nan)
    tensor = n.T @ n / len(n)
    values, vectors = np.linalg.eigh(tensor)
    direction = vectors[:, -1]
    direction *= np.sign(direction[np.argmax(np.abs(direction))])
    return values[::-1], direction, tensor[[0, 1, 2, 0, 0, 1],
                                           [0, 1, 2, 1, 2, 2]]


class ParticleContacts(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset) -> dict | None:
        """Contacts between the labeled particles."""
        labels = dataset.active_scalars
        if labels is None:
            raise RuntimeError('No scalars found!')
        if labels.ndim != 3:
            raise RuntimeError('The volume must be 3D')
        if not (np.issubdtype(labels.dtype, np.integer) or
                labels.dtype == bool):
            # Infinities give NaN here, and fail too
            with np.errstate(invalid='ignore'):
                whole = np.mod(labels[~np.isnan(labels)], 1) == 0
            if not whole.all():
                raise RuntimeError('The input must be a label map: one '
                                   'whole number per particle')
            labels = np.nan_to_num(labels, nan=0.0)
        spacing = tuple(float(s) for s in (dataset.spacing if
                        dataset.spacing is not None else (1.0, 1.0, 1.0)))
        self.progress.maximum = 3
        self.progress.value = 0
        self.progress.message = 'Finding contacts'
        particles = np.unique(labels[labels > 0])
        result = contacts(labels, spacing, lambda: self.canceled, particles)
        if result is None:
            return None
        pairs, area, normal, faces = result
        self.progress.value = 3

        index = np.searchsorted(particles, pairs)
        n = len(particles)
        coordination = np.bincount(index.ravel(), minlength=n)
        contact_area = np.bincount(index.ravel(), np.repeat(area, 2), n)
        edge = np.isin(particles, touches_edge(labels))
        values, direction, tensor = fabric(normal)
        with np.errstate(invalid='ignore'):
            inside = coordination[~edge].mean() if (~edge).any() else \
                np.nan
            mean = coordination.mean() if n else np.nan
        summary = np.array([[n, len(pairs), mean, inside, *values,
                             *direction, *tensor]])
        return {
            'contact_summary': tomviz.utils.make_spreadsheet(
                SUMMARY_COLUMNS, summary),
            'contacts': tomviz.utils.make_spreadsheet(
                CONTACT_COLUMNS, np.column_stack([pairs, area, faces,
                                                  normal])),
            'particle_contacts': tomviz.utils.make_spreadsheet(
                PARTICLE_COLUMNS, np.column_stack(
                    [particles, coordination, contact_area, edge])),
        }
