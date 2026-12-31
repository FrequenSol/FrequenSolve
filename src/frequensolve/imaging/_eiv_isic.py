"""Fixed-density acoustic inverse-scattering condition on sampled wavefields."""

from __future__ import annotations

from typing import Any, Mapping

import xarray as xr

from ._eiv_energy import _labels, _materials, _pair
from .extended_image import HalfShifts, _evaluate


def inverse_scattering(
    source: xr.Dataset,
    receiver: xr.Dataset,
    shifts: HalfShifts,
    material: xr.Dataset | Mapping[str, Any],
    midpoints: Mapping[str, Any] | None,
    weights: Any,
    interpolation: str,
) -> xr.DataArray:
    """Contract endpoint derivatives with fixed coefficients at the midpoint.

    The derivatives are supplied by the wavefield provider. This avoids
    differentiating a cropped, subsampled or already interpolated image.
    The frequency pairing uses conj(source) * receiver. The transient
    pairing is a discrete sum, just as in pressure_eiv.
    """
    if "pressure" not in source:
        raise ValueError("Inverse scattering requires source pressure")
    p = source.pressure
    spectral = "frequency" in p.dims
    sample = "frequency" if spectral else "time"
    dims = tuple(map(str, p.dims))
    axes = tuple(d for d in dims if d != sample)
    acceleration = "pressure" if spectral else "pressure_tt"
    if acceleration not in receiver:
        raise ValueError(f"Inverse scattering requires receiver {acceleration}")
    grad_s, grad_r = _pair(
        source, receiver, "pressure_gradient", "component", dims, spectral
    )
    if set(_labels(grad_s, "component")) != set(axes):
        raise ValueError("Supply one pressure gradient component per spatial axis")

    def product(
        a: xr.DataArray,
        b: xr.DataArray,
        units: tuple[str, str],
        differentiate: bool = False,
    ) -> xr.DataArray:
        return _evaluate(
            a,
            b,
            shifts,
            "pressure_correlation",
            None,
            midpoints,
            weights,
            interpolation,
            scalar_units=units,
            spectral_acceleration=differentiate,
        )

    out = product(
        p, receiver[acceleration], ("Pa", "Pa" if spectral else "Pa/s^2"), spectral
    )
    window = {d: p.get_index(d).get_indexer(out[d].values) for d in axes}
    coeff, _ = _materials(material, p, axes, ("vp", "rho"), window)
    # Keep only the accumulator and one component image live. The extended
    # shift axes are shared by all components, never replicated in material.
    tail = (1,) * (out.ndim - len(axes))
    out.data /= (coeff["vp"] ** 2).reshape(*coeff["vp"].shape, *tail)
    for axis in axes:
        out.data += product(
            grad_s.sel(component=axis, drop=True).transpose(*dims),
            grad_r.sel(component=axis, drop=True),
            ("Pa/m", "Pa/m"),
        ).data
    out.data /= -coeff["rho"].reshape(*coeff["rho"].shape, *tail)
    out.name = "isic:acoustic"
    out.attrs["units"] = "Pa^2*m/kg"
    return out
