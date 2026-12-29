"""Cartesian geophysical Maxwell surveys and differentiable MT observations.

Coordinates are in the simulation's length units. Field arrays have trailing
axes (six solver components, source), in electric then magnetic order. The
magnetic channels are mu0 H in tesla. The phasor convention is exp(+i omega t).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

from frequensolve.geometry.frame import (
    CoordinateSystem,
    CoordinateValue,
    _simulation_frames,
)
from frequensolve.seismic import Acquisition, ReceiverNode
from frequensolve.units import ureg

MU0 = 4e-7 * np.pi
_MOMENTS = {
    "electric_current": ("A", "A*m"),
    "magnetic_current": ("V", "V*m"),
    "magnetic_dipole": ("A*m", "A*m^2"),
}
_CHANNELS = ("e1", "e2", "e3", "h1", "h2", "h3")


def conductive_scaling(
    *, conductivity_s_m: float, length_m: float, scale_frequency_hz: float
) -> dict[str, float]:
    """Return simulation extras that map a physical length to one solver unit.

    Use a representative host conductivity and a length on the scale of
    the resolved features. The frequency must match the backend scaling
    frequency. For a sweep with fixed adaptation at the highest frequency,
    use that frequency. Keep these references fixed during differentiation.
    """
    for name, value in (
        ("conductivity_s_m", conductivity_s_m),
        ("length_m", length_m),
        ("scale_frequency_hz", scale_frequency_hz),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    # Conductive units use epsilon_ref = sigma_ref / omega_ref and mu_ref = mu0.
    speed = np.sqrt(2 * np.pi * scale_frequency_hz / (MU0 * conductivity_s_m))
    return {
        "em_reference_conductivity": float(conductivity_s_m),
        "time_scale": float(speed / length_m),
    }


def _points(points: Any) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if (
        array.ndim != 2
        or array.shape[0] == 0
        or array.shape[1] not in (2, 3)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Expected finite station or transmitter rows in 2D or 3D")
    return array


def _stations(survey: Acquisition, coordinates: np.ndarray, group: str) -> Acquisition:
    device = ReceiverNode(name="em_station")
    for index, label in enumerate(_CHANNELS):
        field = "electric" if index < 3 else "magnetic"
        device.add_component(name=label, field=field + "_" + "xyz"[index % 3])
    survey.add_receiver_group(name=group, device=device, coords=coordinates)
    return survey


def magnetotelluric(
    stations: Any,
    *,
    resistivity_ohm_m: Sequence[float],
    thickness_m: Sequence[float] = (),
    surface_m: float = 0.0,
    group: str = "field",
) -> Acquisition:
    """Drive north and east polarizations from a layered isotropic background.

    Give one fewer finite thickness than resistivities. Author the actual
    interior model separately and use impedance faces. In 2D the solver frame
    is north, down, minus east. In 3D it is north, east, down.
    """
    sites = _points(stations)
    rho = np.asarray(resistivity_ohm_m, dtype=float)
    depth = np.asarray(thickness_m, dtype=float)
    if rho.ndim != 1 or depth.ndim != 1 or rho.size != depth.size + 1:
        raise ValueError("Specify finite layers followed by one half-space")
    if any(not np.all(np.isfinite(x) & (x > 0)) for x in (rho, depth)):
        raise ValueError("Resistivities and finite thicknesses must be positive")
    if not np.isfinite(surface_m):
        raise ValueError("Surface must be finite")
    layers = [{"resistivity_ohm_m": float(r)} for r in rho]
    for layer, thickness in zip(layers, depth):
        layer["thickness_m"] = float(thickness)
    east = [0, 0, -1] if sites.shape[1] == 2 else [0, 1, 0]
    excitation = {
        "_type": "MTLayered",
        "background": {"surface_m": float(surface_m), "layers": layers},
        "waves": [
            {"rhs": 1, "source": "north", "electric": [1, 0, 0]},
            {"rhs": 2, "source": "east", "electric": east},
        ],
    }
    return _stations(
        Acquisition(impedance_sources=excitation, max_batch=2), sites, group
    )


def controlled_source(
    stations: Any,
    transmitters: Any,
    *,
    direction: Any,
    moment: float,
    kind: str = "electric_current",
    group: str = "field",
) -> Acquisition:
    """Create point transmitters with unit solver-frame vectors and SI strength.

    Pass one direction or one per source. Electric current uses A m, impressed
    magnetic current V m and a physical loop A m². Divide these units by m in
    2D, where sources are invariant along strike.
    """
    sites, tx = _points(stations), _points(transmitters)
    if sites.shape[1] != tx.shape[1]:
        raise ValueError("Receiver and transmitter dimensions must agree")
    if kind not in _MOMENTS:
        raise ValueError(f"Expected a Maxwell point source from {tuple(_MOMENTS)}")
    if not np.isrealobj(moment) or not np.isfinite(moment) or moment == 0:
        raise ValueError("Source moment must be finite and nonzero")
    vectors = np.asarray(direction, dtype=float)
    if vectors.shape not in ((3,), (len(tx), 3)) or not np.allclose(
        np.linalg.norm(vectors, axis=-1), 1, rtol=1e-6
    ):
        raise ValueError("Use a three-component unit direction for each source")
    survey = Acquisition()
    survey.add_sources(
        kind=kind,
        coords=tx,
        direction=vectors,
        amplitude={"value": float(moment), "units": _MOMENTS[kind][tx.shape[1] - 2]},
    )
    return _stations(survey, sites, group)


def read_fields(path: Path, *, frequency_hz: float, group: str = "field") -> np.ndarray:
    """Read one real-frequency dense Sauce shard into SI (station, 6, source)."""
    with h5py.File(path, "r") as h5:
        if (
            not np.isrealobj(frequency_hz)
            or not np.isfinite(frequency_hz)
            or frequency_hz <= 0
            or not np.isclose(
                float(h5["frequency"][()]), frequency_hz, rtol=1e-7, atol=0
            )
            or ("laplace" in h5 and float(h5["laplace"][()]) != 0)
        ):
            raise ValueError("Expected a matching positive real frequency")
        data = h5[group]

        def labels(key: str) -> list[str]:
            raw = data.attrs["value_convention_" + key]
            return [s.strip() for s in np.asarray(raw).astype(str).ravel()]

        names = labels("components")
        units = labels("primal_units")
        if len(set(names)) != len(names) or len(names) != len(units):
            raise ValueError("Expected unique channels with one unit per channel")
        if (
            data.ndim != 4
            or data.shape[1] != len(names)
            or data.shape[3] != 2
            or 0 in data.shape
        ):
            raise ValueError("Expected dense source/component/station/complex pairs")
        order = [names.index(label) for label in _CHANNELS]
        if "value_convention_roles" in data.attrs:
            roles = labels("roles")
            if len(roles) != len(names) or any(roles[i] != "primal" for i in order):
                raise ValueError("EM fields require primal receiver values")
        scale = np.ones(len(names))
        representation = labels("representation")
        if representation in (["solver"], ["normalized"]):
            scale = np.asarray(
                data.attrs["value_convention_solver_to_physical_scale"], float
            ).ravel()
            if scale.shape != (len(names),) or not np.all(
                np.isfinite(scale) & (scale > 0)
            ):
                raise ValueError("Invalid component scale")
        elif representation != ["physical"]:
            raise ValueError("Unsupported receiver representation")
        factors = [
            scale[i] * ureg.Quantity(1, units[i]).to("V/m" if k < 3 else "T").magnitude
            for k, i in enumerate(order)
        ]
        pairs = np.asarray(data, dtype=float)[:, order]
        if representation == ["normalized"]:
            (pointer,) = labels("rhs_amplitude_scale_dataset")
            amplitude = np.asarray(h5[pointer], dtype=float).ravel()
            if amplitude.shape != (len(pairs),) or not np.all(
                np.isfinite(amplitude) & (amplitude > 0)
            ):
                raise ValueError("Invalid RHS amplitude scale")
            pairs *= amplitude[:, None, None, None]
    if not np.isfinite(pairs).all():
        raise ValueError("Nonfinite receiver sample")
    return (pairs[..., 0] + 1j * pairs[..., 1]).transpose(2, 1, 0) * np.asarray(
        factors
    )[:, None]


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve X b = a over the last two axes."""
    return np.linalg.solve(b.swapaxes(-1, -2), a.swapaxes(-1, -2)).swapaxes(-1, -2)


class DataWhitening:
    """Fixed data-space weights for complex EM residuals and sensitivities.

    Specify per-quadrature absolute and fractional standard errors, combined
    in quadrature using observed amplitudes. Alternatively, supply a real
    positive definite covariance for each block of n complex channels on the
    last axis, ordered Re0, Im0, Re1, Im1, ... . Flatten a station's MT
    transfer to six complex channels for a full 12 by 12 covariance.

    True mask entries select observations. Missing samples are marginalized
    before factorization. The output has the input shape with zeros in
    unobserved positions. Use the real part of the complex inner product.
    """

    def __init__(
        self,
        observed: Any,
        *,
        floor: Any = None,
        relative: Any = None,
        covariance: Any = None,
        mask: Any = True,
    ):
        data = np.asarray(observed, dtype=complex)
        if not data.ndim or not data.size or np.asarray(mask).dtype.kind != "b":
            raise ValueError("Expected a nonempty array and a boolean mask")
        self._mask = np.broadcast_to(mask, data.shape).copy()
        if not self._mask.any() or not np.isfinite(data[self._mask]).all():
            raise ValueError("Select at least one datum and only finite observations")
        self._factor = None
        if covariance is None:

            def errors(value: Any) -> np.ndarray:
                if not np.isrealobj(value):
                    raise ValueError("Standard errors must be real")
                x = np.broadcast_to(
                    np.asarray(0 if value is None else value, float), data.shape
                )
                if not np.all(np.isfinite(x[self._mask]) & (x[self._mask] >= 0)):
                    raise ValueError("Standard errors must be finite and nonnegative")
                return np.where(self._mask, x, 0.0)

            sigma = np.hypot(
                errors(floor), errors(relative) * np.abs(np.where(self._mask, data, 0))
            )
            if not np.all(np.isfinite(sigma[self._mask]) & (sigma[self._mask] > 0)):
                raise ValueError(
                    "Expected positive finite uncertainty on each selected sample"
                )
            self._sigma = np.where(self._mask, sigma, 1.0)
            return
        if floor is not None or relative is not None or not np.isrealobj(covariance):
            raise ValueError("Supply either real covariance blocks or standard errors")
        size = 2 * data.shape[-1]
        cov = np.asarray(covariance, dtype=float)
        if cov.shape[-2:] != (size, size):
            raise ValueError(
                "Covariance dimensions must match the interleaved real and imaginary channels"
            )
        cov = np.broadcast_to(cov, data.shape[:-1] + (size, size))
        active = np.repeat(self._mask, 2, axis=-1)
        cov = np.where(active[..., :, None] & active[..., None, :], cov, np.eye(size))
        if not np.isfinite(cov).all() or not np.allclose(
            cov, cov.swapaxes(-1, -2), rtol=1e-10, atol=0
        ):
            raise ValueError("Expected finite symmetric covariance blocks")
        try:
            self._factor = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Expected positive definite covariance blocks") from exc

    def _apply(self, values: Any, transpose: bool) -> np.ndarray:
        x = np.asarray(values, dtype=complex)
        if x.shape != self._mask.shape or not np.isfinite(x[self._mask]).all():
            raise ValueError("Expected matching arrays with finite selected samples")
        x = np.where(self._mask, x, 0.0)
        if self._factor is None:
            return x / self._sigma
        factor = self._factor.swapaxes(-1, -2) if transpose else self._factor
        pairs = np.stack((x.real, x.imag), axis=-1).reshape(x.shape[:-1] + (-1, 1))
        result = np.linalg.solve(factor, pairs)[..., 0]
        return result[..., ::2] + 1j * result[..., 1::2]

    def apply(self, values: Any) -> np.ndarray:
        """Whiten a residual or a column of the observation Jacobian."""
        return self._apply(values, False)

    def adjoint(self, dual: Any) -> np.ndarray:
        """Pull a whitened covector back to the original observation units."""
        return self._apply(dual, True)


def _station_frame(
    system: Any, stations: Any, simulation: Any
) -> CoordinateSystem | None:
    if system is None and isinstance(stations, CoordinateValue):
        system = stations.system
    if isinstance(system, str):
        frame = _simulation_frames(simulation).get(system)
        if frame is None:
            raise ValueError(
                f"Register {system!r} on the simulation and pass simulation=, or pass a CoordinateSystem"
            )
        return frame
    if system is not None and not isinstance(system, CoordinateSystem):
        raise TypeError("system must be a registered name or a CoordinateSystem")
    return system


def _mt_rotation(
    dimension: int,
    system: CoordinateSystem | None,
    stations: Any,
    components: Sequence[str] | None,
) -> np.ndarray:
    if system is None:
        if stations is not None or components is not None:
            raise ValueError("Specify a coordinate system for station transforms")
        if dimension == 2:
            return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        return np.eye(3)
    if dimension != 3:
        raise ValueError("Station frame transforms require 3D Cartesian field vectors")
    rows = system.local_basis(stations).swapaxes(-1, -2)
    if system.type == "geographic":
        axes = ("east", "north", "down")
        default = ("north", "east", "down")
    else:
        axes = default = ("x", "y", "z")
    names = tuple(components) if components is not None else default
    if (
        len(names) != 3
        or set(names[:2]) != set(axes[:2])
        or names[2] not in (axes[2], "up" if system.type == "geographic" else "-z")
    ):
        raise ValueError(
            f"Use both horizontal axes and a vertical component in {system.type} coordinates"
        )
    result = rows[..., [axes.index(names[0]), axes.index(names[1]), 2], :]
    if names[2] != axes[2]:
        result[..., 2, :] *= -1
    return result


def local_fields(
    fields: Any,
    *,
    system: CoordinateSystem | str | None = None,
    stations: Any = None,
    simulation: Any = None,
    components: Sequence[str] | None = None,
) -> np.ndarray:
    """Project solver E and mu0 H to local components, retaining SI units.

    Takes (..., 6, source) data from read_fields, including a single event.
    Pass matching (longitude, latitude[, depth]) rows for a geographic frame.
    Geographic axes default to north, east, down. A named frame must be
    registered on the supplied simulation.
    """
    values = np.asarray(fields)
    if values.ndim < 2 or values.shape[-2] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected finite (..., 6, source) EM fields")
    frame = _station_frame(system, stations, simulation)
    if frame is None:
        raise ValueError("Specify a coordinate system for station transforms")
    rotation = _mt_rotation(3, frame, stations, components)
    if np.broadcast_shapes(rotation.shape[:-2], values.shape[:-2]) != values.shape[:-2]:
        raise ValueError("Station coordinates must match the leading field dimensions")
    return np.concatenate(
        (rotation @ values[..., :3, :], rotation @ values[..., 3:, :]), axis=-2
    )


class MTResponse:
    """Full complex impedance and downward tipper from two incident polarizations.

    Supply SI fields as returned by read_fields. The derivative acts on this
    same array and returns (..., 3, 2), stacking the tipper below Z. The
    transpose uses the real part of the complex inner product.

    For Earth-centred vectors pass a geographic ``system`` and station rows
    (longitude, latitude, optional depth). Supply the registered frame or use
    ``system="geo", simulation=sim``. Both fields are projected at each site
    before forming the transfer. Geographic components default to north,
    east, down. A Cartesian frame uses its local x, y, z axes. With no frame
    the conventional flat 2D and 3D solver conventions are unchanged.
    """

    def __init__(
        self,
        fields: Any,
        *,
        frequency_hz: float,
        dimension: int,
        stations: Any = None,
        system: CoordinateSystem | str | None = None,
        components: Sequence[str] | None = None,
        simulation: Any = None,
    ):
        if dimension not in (2, 3):
            raise ValueError("MT requires Cartesian dimension 2 or 3")
        if (
            not np.isrealobj(frequency_hz)
            or not np.isfinite(frequency_hz)
            or frequency_hz <= 0
        ):
            raise ValueError("MT requires a positive real frequency")
        self.frequency_hz = float(frequency_hz)
        frame = _station_frame(system, stations, simulation)
        self._rotation = _mt_rotation(dimension, frame, stations, components)
        self._shape = np.shape(fields)
        if (
            np.broadcast_shapes(self._rotation.shape[:-2], self._shape[:-2])
            != self._shape[:-2]
        ):
            raise ValueError(
                "Station coordinates must match the leading field dimensions"
            )
        top, h = self._split(fields)
        self._scale = np.max(np.abs(h), axis=-2, keepdims=True)
        if np.any(self._scale == 0):
            raise ValueError("Zero horizontal magnetic field")
        self._basis = h / self._scale
        self.condition = np.linalg.cond(self._basis)
        if not np.all(self.condition < 1e10):
            raise ValueError("Two independent horizontal polarizations are required")
        self.transfer = _divide(top / self._scale, self._basis)

    def _split(self, fields: Any) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(fields, dtype=complex)
        if x.shape != self._shape or x.shape[-2:] != (6, 2) or not np.isfinite(x).all():
            raise ValueError("Expected finite matching (..., 6, 2) EM fields")
        e = self._rotation @ x[..., :3, :]
        h = self._rotation @ x[..., 3:, :] / MU0
        return np.concatenate((e[..., :2, :], h[..., 2:, :]), axis=-2), h[..., :2, :]

    @property
    def impedance_ohm(self) -> np.ndarray:
        return self.transfer[..., :2, :]

    @property
    def tipper(self) -> np.ndarray:
        return self.transfer[..., 2, :]

    @property
    def apparent_resistivity_ohm_m(self) -> np.ndarray:
        return np.abs(self.impedance_ohm) ** 2 / (2 * np.pi * self.frequency_hz * MU0)

    @property
    def phase_deg(self) -> np.ndarray:
        return np.angle(self.impedance_ohm, deg=True)

    def jvp(self, direction: Any) -> np.ndarray:
        """Differentiate the transfer matrix, including the magnetic denominator."""
        dtop, dh = self._split(direction)
        return _divide((dtop - self.transfer @ dh) / self._scale, self._basis)

    def vjp(self, dual: Any) -> np.ndarray:
        """Pull a complex transfer residual back to SI receiver fields."""
        weights = np.asarray(dual, dtype=complex)
        if weights.shape != self.transfer.shape or not np.isfinite(weights).all():
            raise ValueError("Expected a finite dual matching the transfer matrix")
        lhs = _divide(weights, self._basis.conj().swapaxes(-1, -2)) / self._scale
        rhs = -self.transfer.conj().swapaxes(-1, -2) @ lhs
        result = np.zeros(self._shape, dtype=complex)
        result[..., :2, :] = lhs[..., :2, :]
        result[..., 3:5, :] = rhs
        result[..., 5, :] = lhs[..., 2, :]
        result[..., :3, :] = self._rotation.swapaxes(-1, -2) @ result[..., :3, :]
        result[..., 3:, :] = self._rotation.swapaxes(-1, -2) @ result[..., 3:, :] / MU0
        return result


class MTObjective:
    """Fixed, uncertainty-weighted observations of impedance and tipper.

    Supply SI transfers (..., 3, 2) as returned by MTResponse.transfer.
    Errors and masks broadcast to that shape. Covariances are per station
    (..., 12, 12) in row-major transfer order with real/imaginary pairs.
    The objective is half the sum of squared whitened real components.
    """

    def __init__(
        self,
        observed: Any,
        *,
        frequency_hz: float,
        dimension: int,
        stations: Any = None,
        system: CoordinateSystem | str | None = None,
        components: Sequence[str] | None = None,
        simulation: Any = None,
        floor: Any = None,
        relative: Any = None,
        covariance: Any = None,
        mask: Any = True,
    ):
        self.observed = np.array(observed, dtype=complex, copy=True)
        if self.observed.shape[-2:] != (3, 2):
            raise ValueError("Expected observations with trailing shape (3, 2)")
        self.observed.flags.writeable = False
        self.frequency_hz = frequency_hz
        self.dimension = dimension
        self.system = _station_frame(system, stations, simulation)
        self.stations = stations
        self.components = components

        def channels(values: Any) -> np.ndarray | None:
            if values is None:
                return None
            return np.broadcast_to(values, self.observed.shape).reshape(
                self.observed.shape[:-2] + (6,)
            )

        self.weights = DataWhitening(
            channels(self.observed),
            mask=channels(mask),
            floor=channels(floor),
            relative=channels(relative),
            covariance=covariance,
        )

    def linearize(self, fields: Any) -> MTLinearization:
        """Freeze the transfer Jacobian at the supplied pair of SI wavefields."""
        response = MTResponse(
            fields,
            frequency_hz=self.frequency_hz,
            dimension=self.dimension,
            system=self.system,
            stations=self.stations,
            components=self.components,
        )
        if response.transfer.shape != self.observed.shape:
            raise ValueError("Incompatible station dimensions")
        return MTLinearization(response, self.observed, self.weights)


class MTLinearization:
    """Whitened transfer residual and real-adjoint actions on receiver fields."""

    def __init__(
        self, response: MTResponse, observed: np.ndarray, weights: DataWhitening
    ):
        self.response = response
        self._shape = observed.shape
        self._weights = weights
        self.residual = self._apply(response.transfer - observed)
        self.loss = float(0.5 * np.vdot(self.residual, self.residual).real)

    def _apply(self, values: np.ndarray) -> np.ndarray:
        flat = values.reshape(self._shape[:-2] + (6,))
        return self._weights.apply(flat).reshape(self._shape)

    def jvp(self, field_direction: Any) -> np.ndarray:
        """Apply W times the transfer derivative to a Born wavefield."""
        return self._apply(self.response.jvp(field_direction))

    def vjp(self, dual: Any) -> np.ndarray:
        """Pull a whitened transfer dual back to SI receiver channels."""
        if np.shape(dual) != self._shape:
            raise ValueError("Expected a dual matching the MT transfers")
        flat = np.asarray(dual).reshape(self._shape[:-2] + (6,))
        return self.response.vjp(self._weights.adjoint(flat).reshape(self._shape))

    @property
    def field_gradient(self) -> np.ndarray:
        """Data derivative for injection into the field adjoint."""
        return self.vjp(self.residual)

    def normal(self, field_direction: Any) -> np.ndarray:
        """Receiver part of Gauss–Newton, between the Born and adjoint solves."""
        return self.vjp(self.jvp(field_direction))
