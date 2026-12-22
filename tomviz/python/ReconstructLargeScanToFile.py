import os

import tomviz.nodes


class ReconstructLargeScanToFile(tomviz.nodes.SourceNode):
    """Cone-beam FDK of a scan on disk into an EMD file, a slab at a time,
    for scans and volumes larger than memory. Shows a subsampled view of
    the result; File > Open the .emd for full resolution."""

    def produce(self, scan_file: str = '', whole_folder: bool = False,
                output_file: str = '', intensity: str = 'auto',
                i0: float = 0.0, dark_level: float = 0.0,
                geometry_source: str = 'circular', sod: float = 100.0,
                sdd: float = 200.0, pixel_size: float = 0.1,
                offset_u: float = 0.0, offset_v: float = 0.0,
                clockwise: bool = False, geometry_file: str = '',
                arc: float = 360.0, filter_name: str = 'ram-lak',
                short_scan: str = 'auto', volume_size_xy: int = 0,
                volume_size_axial: int = 0, voxel_size: float = 0.0,
                max_threads: int = 8, backend: str = 'auto',
                memory_gb: float = 0.0,
                preview_voxels: int = 256) -> dict | None:
        from tomviz.conebeam.operator_support import worker_threads
        from tomviz.conebeam.reconstruct_file import (read_preview,
                                                      reconstruct_to_file)
        if not scan_file:
            raise RuntimeError('Choose the scan to reconstruct')
        if not output_file:
            raise RuntimeError('Choose where to write the volume (.emd)')
        if not output_file.lower().endswith('.emd'):
            output_file += '.emd'
        path = os.path.dirname(scan_file) if whole_folder else scan_file

        self.progress.maximum = 100
        self.progress.value = 0
        notes = []

        def log(msg: str) -> None:
            notes.append(msg)
            self.progress.message = '; '.join(notes[-3:])

        def progress(fraction: float) -> None:
            self.progress.value = int(round(100 * fraction))

        try:
            _, timings = reconstruct_to_file(
                path, output_file, arc=arc, intensity=intensity, i0=i0,
                dark_level=dark_level, geometry_source=geometry_source,
                sod=sod, sdd=sdd, pixel_size=pixel_size, offset_u=offset_u,
                offset_v=offset_v, clockwise=clockwise,
                geometry_file=geometry_file or None,
                filter_name=filter_name, short_scan=short_scan,
                volume_size_xy=volume_size_xy,
                volume_size_axial=volume_size_axial, voxel_size=voxel_size,
                max_threads=worker_threads(max_threads), backend=backend,
                memory_gb=memory_gb, progress=progress,
                should_stop=lambda: self.canceled, log=log)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if timings is None:
            return None

        data, spacing, stride = read_preview(output_file,
                                             max(preview_voxels, 16) ** 3)
        volume = self.create_dataset()
        volume.set_scalars('FDK', data)
        volume.spacing = spacing
        volume.metadata = {'reconstruction_file': output_file,
                           'preview_stride': stride}
        log(f'Written to {output_file} in {timings["total"]:.0f} s' +
            (f'; showing one voxel in {stride} along each axis'
             if stride > 1 else ''))
        return {'volume': volume}
