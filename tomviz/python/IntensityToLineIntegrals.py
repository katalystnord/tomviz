import numpy as np

from tomviz.conebeam.preprocess import flat_dark_correct


def transform(dataset, i0=0.0, air_percentile=99.5, dark_level=0.0,
              min_transmission=1e-6):
    """-ln((I - dark) / (I0 - dark)) with constant or estimated I0."""
    projections = dataset.active_scalars
    if projections is None:
        raise RuntimeError('No scalars found!')
    if projections.ndim != 3:
        raise RuntimeError('Expected a stack of projections')
    frames = np.moveaxis(projections, 2, 0)

    # The scanner's own open-beam level, when its file reader stored one
    # (Nikon WhiteLevel, Waygate FreeRay), beats estimating it.
    stored = (getattr(dataset, 'metadata', None) or {}).get('white_level')
    if i0 <= 0 and stored:
        i0 = float(stored)
    if i0 > 0:
        flat = np.float32(i0)
    else:
        # One open-beam level per projection, from its brightest pixels;
        # a frame at a time, since reshaping the stack would copy it.
        levels = np.array([np.percentile(f, air_percentile)
                           for f in frames])
        flat = levels.astype(np.float32)[:, None, None]
    if np.any(np.asarray(flat) <= dark_level):
        raise RuntimeError('The open-beam intensity must be above the dark '
                           'level')

    # Write straight into the Fortran-ordered array Tomviz keeps, instead
    # of a C-ordered stack and then a second full copy.
    result = np.empty(projections.shape, dtype=np.float32, order='F')
    out = np.moveaxis(result, 2, 0)
    if np.ndim(flat) == 0:
        flat_dark_correct(frames, flat=flat, dark=dark_level,
                          min_transmission=min_transmission, out=out)
    else:
        for k in range(len(frames)):
            flat_dark_correct(frames[k:k + 1], flat=flat[k, 0, 0],
                              dark=dark_level,
                              min_transmission=min_transmission,
                              out=out[k:k + 1])
    dataset.active_scalars = result
