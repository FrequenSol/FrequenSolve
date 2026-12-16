"""Midpoint material factors and field contractions for extended imaging."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import xarray as xr

from frequensolve.imaging.extended_image import _coordinate, _same_grid, _Window
from frequensolve.units import is_quantity, ureg


def _magnitudes(value: Any, unit: str) -> np.ndarray:
    """Convert declared units after spatial selection, leaving bare arrays alone."""
    raw = value.data if isinstance(value, xr.DataArray) else value
    declared = value.attrs.get("units") if isinstance(value, xr.DataArray) else None
    if is_quantity(raw):
        return np.asarray(raw.to(unit).magnitude)
    values = np.asarray(raw)
    if declared:
        scale = ureg.Quantity(1.0, declared).to(unit).magnitude
        if scale != 1:
            values = values * scale
    return values


def _labels(a: xr.DataArray, dim: str) -> list[str]:
    if dim not in a.dims or dim not in a.coords:
        raise ValueError(f"Supply a labeled {dim} dimension")
    labels = list(a[dim].values)
    if (
        not labels
        or len(set(labels)) != len(labels)
        or not all(isinstance(d, str) and d for d in labels)
    ):
        raise ValueError(f"Expected unique string labels on {dim}")
    return labels


def _pair(
    source: xr.Dataset,
    receiver: xr.Dataset,
    field: str,
    extra: str | None,
    dims: tuple[str, ...],
    spectral: bool,
) -> tuple[xr.DataArray, xr.DataArray]:
    if field not in source or field not in receiver:
        raise ValueError(f"Both fields require {field}")
    s, r = source[field], receiver[field]
    expected = set(dims) | ({extra} if extra else set())
    if set(s.dims) != expected or set(r.dims) != expected:
        raise ValueError(f"Expected {field} on {sorted(expected)}")
    if extra:
        labels = _labels(s, extra)
        right_labels = _labels(r, extra)
        if set(labels) != set(right_labels):
            raise ValueError(f"Different {field} components in the two fields")
        if labels != right_labels:
            r = r.sel({extra: labels})
    if not spectral and (np.iscomplexobj(s) or np.iscomplexobj(r)):
        raise ValueError("Transient fields must be real")
    return s, r


def _materials(
    material: Mapping[str, Any] | xr.Dataset,
    template: xr.DataArray,
    dims: tuple[str, ...],
    names: tuple[str, ...],
    window: dict[str, slice | np.ndarray],
) -> dict[str, np.ndarray]:
    result = {}
    shape = tuple(
        (
            len(range(*index.indices(template.sizes[d])))
            if isinstance(index, slice)
            else len(index)
        )
        for d, index in window.items()
    )
    for name in names:
        if name not in material:
            raise ValueError(f"Missing midpoint material {name}")
        unit = "kg/m^3" if name == "rho" else "m/s"
        a = material[name]
        if isinstance(a, xr.DataArray):
            if set(a.dims) - set(dims):
                raise ValueError(f"{name} must be static on the spatial grid")
            for d in a.dims:
                if d not in a.coords or not _same_grid(
                    _coordinate(template, str(d)), _coordinate(a, str(d))
                ):
                    raise ValueError(f"{name} coordinate {d} must match the wavefield")
            a = a.isel({d: window[str(d)] for d in a.dims}).transpose(
                *(d for d in dims if d in a.dims)
            )
            sizes = tuple(a.sizes.get(d, 1) for d in dims)
            values = _magnitudes(a, unit).reshape(sizes)
        else:
            values = _magnitudes(a, unit)
            if values.ndim:
                raise ValueError(f"Use a scalar or labeled DataArray for {name}")
        if (
            np.iscomplexobj(values)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or (name != "vs" and np.any(values == 0))
        ):
            raise ValueError(f"Invalid real material {name}")
        result[name] = np.broadcast_to(values.astype(float, copy=False), shape)
    return result


class Energy:
    """Contract pressure/velocity or stress/velocity in one midpoint tile."""

    def __init__(
        self,
        source: xr.Dataset,
        receiver: xr.Dataset,
        material: Mapping[str, Any] | xr.Dataset,
        dims: tuple[str, ...],
        sample: str,
        windows: tuple[_Window, _Window],
        window: _Window,
        elastic: bool,
    ):
        spectral = sample == "frequency"
        axes = (*dims, sample)
        self.elastic = elastic
        v, w = _pair(source, receiver, "velocity", "component", axes, spectral)
        names = ("rho", "vp", "vs") if elastic else ("rho", "vp")
        self.props = _materials(material, v, dims, names, window)
        comp = _labels(v, "component")
        fields = _pair(
            source,
            receiver,
            "stress" if elastic else "pressure",
            "stress_component" if elastic else None,
            axes,
            spectral,
        )
        if elastic:
            # Meridional fields include hoop stress even at azimuthal mode zero.
            radial = "r" in dims
            if radial:
                if set(comp) not in ({"r", "z"}, {"r", "t", "z"}):
                    raise ValueError(
                        "Use r, z and optionally t velocity in an axisymmetric section"
                    )
                normals = ["rr", "tt", "zz"]
            else:
                normals = [d + d for d in comp]
            if len(normals) not in (2, 3):
                raise ValueError(
                    "Use two or three velocity components for elastic energy"
                )
            stress = _labels(fields[0], "stress_component")
            ordered = list(normals)
            for i, u in enumerate(comp):
                for t in comp[i + 1 :]:
                    ordered.append(u + t if u + t in stress else t + u)
            if set(ordered) != set(stress) or len(stress) != len(ordered):
                raise ValueError(
                    f"Expected normal and shear stress components {ordered}"
                )
            self.nnormal = len(normals)
            if ordered != stress:
                fields = (
                    fields[0].sel(stress_component=ordered),
                    fields[1].sel(stress_component=ordered),
                )
        self.velocity = tuple(
            _magnitudes(a.isel(selection).transpose(*dims, "component", sample), "m/s")
            for a, selection in zip((v, w), windows)
        )
        self.fields = tuple(
            _magnitudes(a.isel(selection).transpose(*dims, ..., sample), "Pa")
            for a, selection in zip(fields, windows)
        )

        # A static material lets us apply each coefficient after reducing
        # samples. Only the traces and the static factors need caching.
        rho, vp = self.props["rho"], self.props["vp"]
        if not elastic:
            self.impedance2 = (rho * vp) ** 2
            return
        vs = self.props["vs"]
        mu = rho * vs**2
        lam = rho * vp**2 - 2 * mu
        bulk = 2 * mu + self.nnormal * lam
        self.solid = vs > 0
        self.all_solid = bool(self.solid.all())
        if np.any(self.solid & (bulk <= 0)):
            raise ValueError("Invalid elastic bulk modulus")
        self.shear_factor = 0.5 / np.where(self.solid, mu, 1.0)
        self.trace_factor = lam / np.where(self.solid, bulk, 1.0)
        self.traces = tuple(
            a[..., : self.nnormal, :].sum(axis=-2, dtype=np.result_type(a.dtype, float))
            for a in self.fields
        )

    def correlate(
        self,
        left: tuple,
        right: tuple,
        mid: tuple,
        *,
        mask: np.ndarray | None = None,
        spectra: bool = False,
        bins: slice = slice(None),
        delay: int = 0,
    ) -> np.ndarray:
        """Contract matching endpoint views with coefficients at the midpoint.

        Keep frequency when several time shifts reuse the same spectrum.
        Otherwise contract the entire window in-place with strided reads.
        """

        def dot(pair: tuple, component: slice | None = None) -> np.ndarray:
            x = pair[0][(*left, ..., bins)]
            y = pair[1][(*right, ..., bins)]
            if component is not None:
                x, y = x[..., component, :], y[..., component, :]
            if delay:
                n = max(0, x.shape[-1] - abs(delay))
                i, j = max(-delay, 0), max(delay, 0)
                x, y = x[..., i : i + n], y[..., j : j + n]
            if spectra:
                return (
                    np.einsum("...cf,...cf->...f", x.conj(), y, dtype=np.complex128)
                    if component is not None
                    else np.multiply(x.conj(), y, dtype=np.complex128)
                )
            subs = "...cf,...cf->..." if component is not None else "...f,...f->..."
            values = np.einsum(subs, x.real, y.real, dtype=float)
            if np.iscomplexobj(x) and np.iscomplexobj(y):
                values += np.einsum(subs, x.imag, y.imag, dtype=float)
            return values

        def factor(a: np.ndarray) -> np.ndarray:
            return a[mid][..., None] if spectra else a[mid]

        velocity = dot(self.velocity, slice(None))
        if not self.elastic:
            return dot(self.fields) + factor(self.impedance2) * velocity
        # sigma:S:sigma' = (sigma:sigma' - lambda/(2mu+n*lambda)
        # * tr(sigma)*tr(sigma'))/(2mu). Raw shear contributes twice.
        stress = dot(self.fields, slice(self.nnormal))
        stress += 2 * dot(self.fields, slice(self.nnormal, None))
        stress = stress - factor(self.trace_factor) * dot(self.traces)
        result = (
            -factor(self.props["rho"]) * velocity - factor(self.shear_factor) * stress
        )
        if mask is None:
            return result
        return np.where(mask[..., None] if spectra else mask, result, 0.0)
