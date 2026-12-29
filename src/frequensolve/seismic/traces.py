"""High-level accessors for solver trace output datasets."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
from xarray import DataArray

from frequensolve.seismic.spectra import TransferFunction
from frequensolve.seismic.trace_store import TraceStore, TraceSummary
from frequensolve.seismic.wavelet import Wavelet
from frequensolve.simulation.jobs.artifacts import TraceManifest
from frequensolve.simulation.sampling import UniformSweepSampling, _sweep_step

__all__ = ["TraceDataset"]


@dataclass
class TraceDataset:
    """Small facade for reading solver trace outputs.

    This is the preferred replacement for direct `TraceStore` use. It keeps
    the common API centered on traces while preserving compatibility with the
    current solver's legacy `receivers_*.h5` files.
    """

    manifest: TraceManifest
    upscale: int = 1
    _store: Optional[TraceStore] = None

    def __post_init__(self) -> None:
        """Validate manifest coverage before any files are opened."""

        if self.upscale < 1:
            raise ValueError("TraceDataset upscale must be >= 1")
        if not self.manifest.files:
            raise ValueError("TraceDataset requires at least one trace file")
        if not self.manifest.frequencies:
            raise ValueError("TraceDataset requires frequency metadata")

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return normalized trace metadata used by ``TraceStore``."""

        f_list = np.sort(np.asarray(list(self.manifest.frequencies.values())))
        df = _sweep_step(f_list)
        laplace_values: Dict[Union[int, str], float] = {
            key: value for key, value in self.manifest.laplace.items()
        }
        laplace_map = {
            int(index): float(
                laplace_values.get(index, laplace_values.get(str(index), 0.0))
            )
            for index in self.manifest.frequencies
        }
        packed_entries = []
        products = (
            (self.manifest.pack,) if self.manifest.pack is not None else ()
        ) + self.manifest.wavefield_packs
        for product in products:
            segments = {segment.id: segment for segment in product.segments}
            for entry in product.entries:
                if entry.task not in self.manifest.frequencies:
                    continue
                segment = segments[entry.segment_id]
                packed_entries.append(
                    {
                        "task": entry.task,
                        "family": product.family_id,
                        "path": str(segment.path),
                        "dataset_number": entry.dataset_number,
                        "frequency": float(entry.frequency.real),
                        "laplace": float(entry.frequency.imag),
                    }
                )
            packed_entries.sort(key=lambda item: item["task"])
        return {
            "project": self.manifest.project_path,
            "simulation": self.manifest.simulation,
            "result_path": self.manifest.result_path,
            "output_path": self.manifest.output_path,
            "groups": self.manifest.groups,
            "df": df,
            "f_max": float(f_list[-1]),
            "f_map": dict(self.manifest.frequencies),
            "laplace_map": laplace_map,
            "laplace_map_keys": [int(index) for index in self.manifest.laplace],
            "wavefields": dict(self.manifest.wavefields),
            "time_reconstruction": dict(self.manifest.time_reconstruction),
            "packed_entries": packed_entries,
            "artifact_contract": self.manifest.artifact_contract,
            **(
                {
                    "duplicate_frequencies": self.manifest.run.state[
                        "duplicate_frequencies"
                    ]
                }
                if "duplicate_frequencies" in self.manifest.run.state
                else {}
            ),
        }

    @property
    def files(self) -> List[str]:
        """Return trace file paths as strings."""

        return [str(file) for file in self.manifest.files]

    @property
    def paths(self) -> List[Path]:
        """Return trace file paths as ``Path`` objects."""

        return [Path(file) for file in self.manifest.files]

    @classmethod
    def from_job(
        cls,
        job,
        upscale: int = 1,
        project_path: Optional[Path] = None,
    ) -> "TraceDataset":
        """Build a trace dataset from a job's trace manifest.

        A ``TransientJob`` writes native time samples rather than frequency
        traces; for one, this returns ``job.traces.open(...)`` (a
        ``TransientDataset`` with the same ``time_domain(group, component,
        source)`` reader), so ``result.traces()`` opens the traces of every
        run kind.

        Args:
            job: Job object with trace artifact metadata.
            upscale: Default upscaling factor for time-domain reads. Transient
                traces are native samples and accept only ``1``.
            project_path: Optional project path used to resolve relative
                artifacts.

        Returns:
            ``TraceDataset`` for the job's requested frequencies, or the
            transient trace dataset of a ``TransientJob``.
        """

        from frequensolve.seismic.transient import TransientOutputHandle

        if getattr(job, "reference_model", None) is not None and hasattr(
            job, "_reference_job"
        ):
            from frequensolve.simulation.jobs._reference import difference_path

            return cls.open(difference_path(job, project_path), upscale=upscale)
        handle = getattr(job, "traces", None)
        if isinstance(handle, TransientOutputHandle):
            return handle.open(upscale=upscale, project_path=project_path)
        return cls.from_manifest(
            TraceManifest.from_job(
                job,
                project_path=project_path,
            ),
            upscale=upscale,
        )

    @classmethod
    def from_manifest(
        cls,
        manifest: TraceManifest,
        upscale: int = 1,
    ) -> "TraceDataset":
        """Build a trace dataset from a resolved trace manifest.

        The manifest may point at a packed trace product or per-frequency shard
        files. When packed output contains stale frequencies, this method
        narrows the dataset to the frequencies requested by the manifest.

        Args:
            manifest: Trace manifest generated from a job or artifact handle.
            upscale: Default upscaling factor for time-domain reads.

        Returns:
            ``TraceDataset`` whose manifest contains only usable trace files and
            frequencies.

        Raises:
            ValueError: If no requested frequencies are present in the packed
                product.
            FileNotFoundError: If expected wavefield trace artifacts are
                missing.
        """

        packed_files = manifest.packed_files
        if packed_files:
            packed_incomplete = not manifest.packed_complete
            frequencies = dict(manifest.frequencies)
            laplace = dict(manifest.laplace)
            packed_frequencies = manifest.packed_frequencies
            exact_shards = [Path(file) for file in manifest.files]
            if (
                packed_incomplete
                and exact_shards
                and all(path.exists() for path in exact_shards)
            ):
                files = exact_shards
                warnings.warn(
                    f"{manifest.packed_incomplete_message()}; using the exact "
                    "task artifacts instead.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                files = packed_files
                if packed_frequencies and packed_incomplete:
                    warnings.warn(
                        manifest.packed_incomplete_message(),
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    missing = {int(key) for key in manifest.missing_packed_frequencies}
                    frequencies = {
                        key: frequency
                        for key, frequency in frequencies.items()
                        if int(key) not in missing
                    }
                    laplace = {
                        key: laplace.get(key, laplace.get(str(key), 0.0))
                        for key in frequencies
                    }
                    if manifest.frequencies and not frequencies:
                        product_names = ", ".join(str(path) for path in packed_files)
                        raise ValueError(
                            f"Packed trace product {product_names} contains no "
                            "frequencies requested by this job. "
                            f"{manifest.packed_incomplete_message()}"
                        )
        else:
            files = [Path(file) for file in manifest.files]
            frequencies = dict(manifest.frequencies)
            laplace = dict(manifest.laplace)
        cls._raise_if_wavefield_artifacts_missing(manifest, files, frequencies)
        return cls(
            manifest=TraceManifest(
                files=files,
                frequencies=frequencies,
                groups=list(manifest.groups),
                simulation=manifest.simulation,
                result_path=manifest.result_path,
                output_path=manifest.output_path,
                project_path=manifest.project_path,
                laplace=laplace,
                components=list(manifest.components),
                sources=list(manifest.sources),
                wavefields=dict(manifest.wavefields),
                time_reconstruction=dict(manifest.time_reconstruction),
                artifacts=list(manifest.artifacts),
                run=manifest.run,
                artifact_contract=manifest.artifact_contract,
                pack=manifest.pack,
                wavefield_packs=manifest.wavefield_packs,
                moving_receivers=dict(manifest.moving_receivers),
            ),
            upscale=upscale,
        )

    @staticmethod
    def _has_existing_trace_artifact(
        files: Iterable[Path],
        frequencies: Dict[int, float],
        *,
        exact: bool = False,
    ) -> bool:
        records = [Path(file) for file in files]
        return any(record.exists() for record in records)

    @staticmethod
    def _raise_if_wavefield_artifacts_missing(
        manifest: TraceManifest,
        files: Iterable[Path],
        frequencies: Dict[int, float],
    ) -> None:
        if not manifest.wavefields:
            return
        files = list(files)
        if TraceDataset._has_existing_trace_artifact(
            files,
            frequencies,
            exact=manifest.artifact_contract is not None,
        ):
            return

        groups = ", ".join(repr(group) for group in manifest.groups)
        groups = groups or "requested wavefields"
        packed_hint = manifest.output_path / "traces.h5"
        named_packed_hint = manifest.output_path / "<wavefield>.h5"
        shard_hint = manifest.output_path / "shards" / "f_*_hz.h5"
        named_shard_hint = manifest.output_path / "<wavefield>" / "f_*_hz.h5"
        raise FileNotFoundError(
            f"No wavefield trace files were found for {groups} in "
            f"{manifest.output_path}. Expected a packed wavefield file such as "
            f"{packed_hint} or {named_packed_hint}, or per-frequency files "
            f"matching {shard_hint} or {named_shard_hint}. "
            "Rerun the job after enabling solver wavefield output, or fetch the "
            "wavefield output directory if it was produced remotely."
        )

    @classmethod
    def open(
        cls,
        source,
        upscale: int = 1,
        project_path: Optional[Path] = None,
    ) -> "TraceDataset":
        """Open traces from a manifest, job, or trace HDF5 file.

        Args:
            source: ``TraceManifest``, job-like object, or HDF5 trace file path.
            upscale: Default upscaling factor for time-domain reads.
            project_path: Optional project path used for job artifact resolution.

        Returns:
            ``TraceDataset``.
        """

        if isinstance(source, TraceManifest):
            return cls.from_manifest(source, upscale=upscale)
        if hasattr(source, "trace_manifest"):
            return cls.from_job(source, upscale=upscale, project_path=project_path)
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Trace file not found: {path}")
        frequencies = TraceStore._read_trace_frequencies(path)
        laplace = TraceStore._read_trace_laplace_values(path)
        groups = TraceStore.discover_trace_groups(path)
        from frequensolve.seismic.trace_pack import TracePackManifest

        pack = TracePackManifest.from_file(path)
        if pack is not None:
            frequencies = [entry.frequency.real for entry in pack.entries]
            laplace = [entry.frequency.imag for entry in pack.entries]
        manifest = TraceManifest(
            files=[path],
            frequencies={
                index: frequency for index, frequency in enumerate(frequencies, start=1)
            },
            laplace={index: value for index, value in enumerate(laplace, start=1)},
            groups=groups,
            simulation=path,
            result_path=path.parent,
            output_path=path.parent,
            project_path=path.parent,
            pack=pack,
        )
        return cls.from_manifest(manifest, upscale=upscale)

    @classmethod
    def from_jobs(
        cls,
        jobs: Iterable,
        upscale: int = 1,
        project_path: Optional[Path] = None,
        duplicate: str = "first",
    ) -> "TraceDataset":
        """Create one dataset from multiple jobs.

        Args:
            jobs: Jobs whose trace manifests should be combined.
            upscale: Default upscaling factor for time-domain reads.
            project_path: Optional project path used for artifact resolution.
            duplicate: Duplicate-frequency policy: ``"first"``, ``"last"``, or
                ``"error"``.

        Returns:
            Combined ``TraceDataset``.
        """

        datasets = [
            cls.from_job(job, upscale=upscale, project_path=project_path)
            for job in jobs
        ]
        return cls.combine(datasets, duplicate=duplicate)

    @classmethod
    def combine(
        cls,
        datasets: Iterable["TraceDataset"],
        duplicate: str = "first",
    ) -> "TraceDataset":
        """Combine existing trace datasets.

        Args:
            datasets: Trace datasets to combine.
            duplicate: Duplicate-frequency policy: ``"first"``, ``"last"``, or
                ``"error"``.

        Returns:
            Combined ``TraceDataset``.
        """

        datasets = list(datasets)
        if not datasets:
            raise ValueError("At least one TraceDataset is required")
        if duplicate not in {"first", "last", "error"}:
            raise ValueError("duplicate must be 'first', 'last', or 'error'")

        manifest = TraceManifest.combine(
            [dataset.manifest for dataset in datasets],
            duplicate=duplicate,
        )
        if "duplicate_frequencies" in manifest.run.state:
            warnings.warn(
                "Duplicate trace frequencies were encountered while combining jobs; "
                f"using duplicate='{duplicate}'.",
                RuntimeWarning,
            )
        return cls.from_manifest(manifest, upscale=datasets[0].upscale)

    @property
    def store(self) -> TraceStore:
        """Return the lazily opened ``TraceStore`` backing this dataset."""

        if self._store is None:
            store = TraceStore(
                metadata=self.metadata,
                files=self.files,
                upscale=self.upscale,
                cache_dir=self._default_cache_dir(),
            )
            self._store = store
        return self._store

    def close(self) -> None:
        """Close any open HDF5 handles owned by this dataset."""

        if self._store is not None:
            self._store.close()

    def __enter__(self) -> "TraceDataset":
        """Enter a context manager for deterministic trace-store cleanup."""

        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """Close the backing trace store when leaving a context manager."""

        self.close()
        return False

    def __len__(self) -> int:
        """Return the number of trace files in the dataset manifest."""

        return len(self.manifest.files)

    def __repr__(self) -> str:
        return (
            "TraceDataset("
            f"files={len(self.manifest.files)}, "
            f"frequencies={len(self.manifest.frequencies)}, "
            f"groups={len(self.manifest.groups)}"
            ")"
        )

    def _default_cache_dir(self) -> Optional[Path]:
        if self.manifest.result_path is None:
            return None
        return Path(self.manifest.result_path) / "_fs_run" / "cache"

    def consolidate(
        self,
        cache_dir: Optional[Path] = None,
    ) -> Path:
        """Build or refresh the trace VDS cache and return its path.

        Previously returned lazy arrays remain readable until this dataset is
        explicitly closed. Cache replacement does not invalidate their readers.

        Args:
            cache_dir: Optional cache directory. Defaults to the job run cache
                directory when available.

        Returns:
            Path to the consolidated HDF5 file.
        """

        return self.store.consolidate(
            cache_dir=cache_dir or self._default_cache_dir(),
        )

    def export_packed(self, path: Path) -> Path:
        """Export selected native packed traces to a new standalone HDF5 file.

        Unlike the reader's consolidation cache, this physically combines all
        selected segments for consumers that require one native trace file.
        Existing destinations and incompatible survey layouts are rejected.
        """
        from frequensolve.seismic.trace_export import export_packed

        return export_packed(
            self.metadata["packed_entries"], path, groups=self.manifest.groups
        )

    def times(self, upscale: Optional[int] = None) -> np.ndarray:
        """Return reconstructed time samples for this dataset.

        Args:
            upscale: Optional upscaling factor. Defaults to ``self.upscale``.

        Returns:
            One-dimensional time sample array.
        """

        upscale = self.upscale if upscale is None else upscale
        sampling = UniformSweepSampling(
            f_min=0.0,
            f_max=self.metadata["f_max"],
            df=self.metadata["df"],
            upscale=upscale,
        )
        return sampling.T_list

    @property
    def groups(self) -> list[str]:
        """Return receiver/wavefield group names available in the dataset."""

        return self.store.groups

    def components(self, group: str):
        """Return component names available for a group."""

        return self.store.components(group)

    def sources(self, group: str):
        """Return source ids available for a group."""

        return self.store.sources(group)

    def source_names(self, group: str) -> List[Optional[str]]:
        """Return source names aligned with ``sources(group)``.

        Names are the ones given to the acquisition (for example
        ``Acquisition.add_sources(..., names=[...])``); any of them can be
        passed as ``source=`` to the trace readers. Entries are ``None`` for
        sources the trace file does not name.
        """

        return self.store.source_names(group)

    def receivers(self, group: str) -> list[str]:
        """Return receiver coordinate metadata for a group."""

        return self.store.receivers(group)

    def properties(self, group: str) -> list[str]:
        """Return realized material properties stored with a wavefield group."""

        return self.store.properties(group)

    def frequencies(self, group: Optional[str] = None):
        """Return available modeled frequencies.

        Args:
            group: Optional group name. When omitted, manifest frequencies are
                returned.
        """

        if group is not None:
            return self.store.frequencies(group)
        return np.sort(np.asarray(list(self.metadata["f_map"].values())))

    def laplace(self, group: Optional[str] = None):
        """Return Laplace damping values for all frequencies or one group."""

        return self.store.laplace(group)

    def format_summary(self, colorize: bool = False) -> TraceSummary:
        """Return a human-readable trace summary."""

        return self.store.format_summary(colorize=colorize)

    @property
    def summary(self) -> TraceSummary:
        """Return a notebook-friendly trace summary."""

        return self.store.summary

    def print_summary(
        self,
        *,
        colorize: Optional[bool] = None,
        file: Optional[Any] = None,
    ) -> None:
        """Print the trace summary; :attr:`summary` returns it."""

        self.store.print_summary(colorize=colorize, file=file)

    def open_frequency_domain(self, group: str) -> DataArray:
        """Open a raw frequency-domain xarray object for ``group``.

        Receiver groups have the dimensions ``("frequency", "source",
        "component", "receiver", "complex")``: the receiver dimension is always
        ``"receiver"``, labelled by one-based receiver ids, and ``complex``
        holds the ``"real"`` and ``"imag"`` parts. Receiver positions are the
        non-index coordinates ``x`` and ``z`` (``y`` in 3D) with ``units``
        attributes; DAS fibers also carry ``distance`` along the fiber.
        Sparse receiver groups have ``("frequency", "trace", "complex")``.

        Example:
            >>> data = traces.open_frequency_domain("streamer").load()
            >>> noisy = data.sel(receiver=[21, 22, 51])
            >>> data["x"].attrs["units"]
            'm'
        """

        return self.store.read_h5(group)

    def survey_tables(self) -> Dict[str, Any]:
        """Return solver survey tables embedded in trace output files."""

        return self.store.survey_tables()

    def frequency_domain(
        self,
        group: str,
        component: str,
        source: Union[int, str] = 1,
        wavelet: Optional[Wavelet | TransferFunction] = None,
        **kwargs,
    ):
        """Read one frequency-domain gather.

        Args:
            group: Receiver group name.
            component: Component name.
            source: Source name or one-based source id.
            wavelet: Optional wavelet used to scale the frequency-domain data.
            **kwargs: Additional ``TraceStore.read_FD`` options.
        """

        return self.store.read_FD(group, component, source, wavelet=wavelet, **kwargs)

    def time_domain(
        self,
        group: str,
        component: str,
        source: Union[int, str],
        wavelet: Optional[Wavelet | TransferFunction] = None,
        upscale: Optional[int] = None,
        T_max: Optional[float] = None,
        laplace_compensation: str = "auto",
        reconstruction: Optional[str] = None,
        target_df: Optional[float] = None,
        high_frequency_taper: Optional[float | bool] = None,
        interpolation_time_shift: Optional[float] = None,
        **kwargs,
    ):
        """Read one reconstructed time-domain gather.

        A moving receiver group of a ``FrequencyDomainJob`` is synthesized at
        the job's ``receiver_times`` by :meth:`moving_receiver_trace`; it
        accepts only ``T_max`` and ``weights``.

        Args:
            group: Receiver group name.
            component: Component name.
            source: Source name or one-based source id.
            wavelet: Wavelet used for inverse transform.
            upscale: Reconstruction upscaling factor. Defaults to the
                dataset's ``upscale``.
            T_max: Optional maximum time to return.
            laplace_compensation: Laplace compensation mode.
            reconstruction: ``"standard"`` or derivative-assisted ``"hermite"``.
            target_df: Dense Hermite reconstruction spacing in hertz.
            high_frequency_taper: Optional derivative-informed continuation
                width or ``True`` for one solved-frequency interval. Available
                for standard and Hermite reconstruction.
            interpolation_time_shift: Optional linear-phase removal time in
                seconds for Hermite interpolation.
            **kwargs: Additional ``TraceStore.read_TD`` options.

        Times and frequencies may be Pint quantities; bare numbers are seconds
        and hertz.
        """

        if group in self.manifest.moving_receivers:
            weights = kwargs.pop("weights", None)
            unsupported = [
                name
                for name, value in (
                    ("wavelet", wavelet),
                    ("reconstruction", reconstruction),
                    ("target_df", target_df),
                    ("high_frequency_taper", high_frequency_taper),
                    ("interpolation_time_shift", interpolation_time_shift),
                )
                if value is not None
            ]
            if (self.upscale if upscale is None else upscale) != 1:
                unsupported.append("upscale")
            if laplace_compensation not in ("auto", "on", True):
                unsupported.append("laplace_compensation")
            unsupported.extend(kwargs)
            if unsupported:
                raise ValueError(
                    f"Moving receiver group {group!r} is synthesized at the job's "
                    "receiver_times with its source time functions already "
                    f"applied; unsupported options: {', '.join(unsupported)}"
                )
            trace = self.moving_receiver_trace(
                group, component, source=source, weights=weights
            )
            if T_max is None:
                return trace
            from frequensolve.units import _magnitude_in

            return trace.sel(
                time=slice(None, float(_magnitude_in(T_max, "s", "T_max")))
            )

        return self.store.read_TD(
            group,
            component,
            source,
            wavelet,
            upscale=self.upscale if upscale is None else upscale,
            T_max=T_max,
            laplace_compensation=laplace_compensation,
            reconstruction=reconstruction,
            target_df=target_df,
            high_frequency_taper=high_frequency_taper,
            interpolation_time_shift=interpolation_time_shift,
            **kwargs,
        )

    def moving_receiver_trace(
        self,
        group: str,
        component: str,
        source: int = 1,
        *,
        weights: Any = None,
    ):
        """Synthesize the trace of a moving receiver group of a frequency-domain job.

        Frequency slices of the stored time-major path catalog are streamed
        into a real trace at the job's ``receiver_times``, with the Laplace
        damping compensated. The stored spectra already contain the source time
        functions. Default weights need a uniform grid of spacing ``df``
        starting at ``df`` (the zero-frequency term is treated as zero) or at
        zero, with one shared Laplace damping; a damped grid may start at the
        regular zero-frequency sample ``-1j*sigma``, which keeps the mean of
        the damped trace.

        Args:
            group: Moving receiver group name.
            component: Component name.
            source: One-based source id.
            weights: Optional real synthesis weights in the job's frequency
                order.

        Returns:
            ``DataArray`` with ``time`` and physical ``receiver`` dimensions and
            time-dependent receiver coordinates in metres.
        """

        import xarray as xr

        from frequensolve.simulation._acquisition_motion import synthesize_samples

        catalog = self.manifest.moving_receivers.get(group)
        if catalog is None:
            raise ValueError(
                f"Receiver group {group!r} is not a moving frequency-domain group"
            )
        times = np.asarray(catalog["times"], dtype=float)
        count = int(catalog["receiver_count"])
        expected = np.asarray(catalog["frequencies"], dtype=complex)
        fd = self.store.read_FD(
            group, component, source, fill_missing=False, frequency_chunk_size=1
        )
        frequencies = np.asarray(fd.frequency) + 1j * np.asarray(fd.coords["laplace"])
        stored_order = np.argsort(frequencies, kind="stable")
        expected_order = np.argsort(expected, kind="stable")
        if len(frequencies) != len(expected) or not np.allclose(
            frequencies[stored_order], expected[expected_order]
        ):
            raise ValueError(
                "Moving receiver synthesis requires every requested frequency"
            )
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != expected.shape:
                raise ValueError("Synthesis weights must match the job frequencies")
            ordered_weights = np.empty_like(weights)
            ordered_weights[stored_order] = weights[expected_order]
            weights = ordered_weights

        def samples():
            for k in range(len(frequencies)):
                yield np.asarray(fd.isel(frequency=k)).reshape(len(times), count)

        values = synthesize_samples(frequencies, times, samples(), weights=weights)
        return xr.DataArray(
            values,
            dims=("time", "receiver"),
            coords={
                "time": times,
                "receiver": np.arange(1, count + 1),
                **catalog.get("coordinates", {}),
            },
            attrs={"receiver_group": group, "component": component},
        )

    def laplace_domain(
        self,
        group: str,
        component: str,
        source: Union[int, str],
        wavelet: Optional[Wavelet | TransferFunction] = None,
        upscale: Optional[int] = None,
        T_max: Optional[float] = None,
        **kwargs,
    ):
        """Read one Laplace-domain gather (``upscale`` defaults to the dataset's)."""

        if group in self.manifest.moving_receivers:
            raise ValueError(
                f"Moving receiver group {group!r} has no Laplace-domain gather; "
                "read it with time_domain or moving_receiver_trace"
            )
        return self.store.read_LD(
            group,
            component,
            source,
            wavelet,
            upscale=self.upscale if upscale is None else upscale,
            T_max=T_max,
            **kwargs,
        )

    def fd(
        self,
        group: str,
        component: str,
        source: Union[int, str] = 1,
        wavelet: Optional[Wavelet | TransferFunction] = None,
        **kwargs,
    ):
        """Alias for ``frequency_domain``."""

        return self.frequency_domain(
            group,
            component,
            source=source,
            wavelet=wavelet,
            **kwargs,
        )

    def td(
        self,
        group: str,
        component: str,
        source: Union[int, str],
        wavelet: Optional[Wavelet | TransferFunction] = None,
        upscale: Optional[int] = None,
        T_max: Optional[float] = None,
        laplace_compensation: str = "auto",
        reconstruction: Optional[str] = None,
        target_df: Optional[float] = None,
        high_frequency_taper: Optional[float | bool] = None,
        interpolation_time_shift: Optional[float] = None,
        **kwargs,
    ):
        """Alias for ``time_domain``."""

        return self.time_domain(
            group,
            component,
            source=source,
            wavelet=wavelet,
            upscale=upscale,
            T_max=T_max,
            laplace_compensation=laplace_compensation,
            reconstruction=reconstruction,
            target_df=target_df,
            high_frequency_taper=high_frequency_taper,
            interpolation_time_shift=interpolation_time_shift,
            **kwargs,
        )

    def ld(
        self,
        group: str,
        component: str,
        source: Union[int, str],
        wavelet: Optional[Wavelet | TransferFunction] = None,
        upscale: Optional[int] = None,
        T_max: Optional[float] = None,
        **kwargs,
    ):
        """Alias for ``laplace_domain``."""

        return self.laplace_domain(
            group,
            component,
            source=source,
            wavelet=wavelet,
            upscale=upscale,
            T_max=T_max,
            **kwargs,
        )

    def property(self, group: str, name: str) -> Any:
        """Read one realized material property on a wavefield grid."""

        return self.store.material_property(group, name)
