"""Model-wide material attenuation configuration."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Dict, Literal, Mapping, Optional, Union, cast

import numpy as np

from frequensolve.units import (
    contract_quantity,
    is_quantity,
    quantity_to_fs,
    unit_expression,
    ureg,
    value_and_units_to_fs,
)
from frequensolve.util.mixins import ExtraFieldsMixin, merge_extra

AttenuationModel = Literal["kjartansson", "gsls", "none"]

__all__ = ["AttenuationConfig", "AttenuationModel"]


_SUPPORTED_MODELS = frozenset({"kjartansson", "gsls", "none"})
_REFERENCE_FREQUENCY_KEYS = ("f_ref", "reference_frequency", "f0")
_GSLS_FIELDS = {
    "mechanisms": "mechanisms",
    "frequency_min": "f_min",
    "frequency_max": "f_max",
    "fit_tolerance": "fit_tolerance",
}
_GSLS_MAX_MECHANISMS = 16
# Sauce's reference frequency for every attenuation law when none is given.
_DEFAULT_REFERENCE_HZ = 10.0


@dataclass(init=False)
class AttenuationConfig(ExtraFieldsMixin):
    """Model-wide Q-attenuation law, reference frequency and GSLS fit controls.

    Args:
        model: Attenuation model name. Names are case-insensitive. Supported
            values are ``"kjartansson"`` (the solver default, frequency-domain
            constant-Q), ``"gsls"`` (generalized standard linear solid relaxation
            for transient jobs and anisotropic acoustic forward jobs) and ``"none"``.
        f_ref: Positive scalar reference frequency at which the
            real-valued material parameters (phase velocities) are defined.
            Bare values are interpreted as hertz. Pint quantities and
            ``{"value": ..., "units": ...}`` mappings must have
            frequency-compatible units. When omitted, the solver uses 10 Hz
            for every model, so a ``"gsls"`` band must then contain 10 Hz.
        mechanisms: GSLS only. Number of relaxation mechanisms, an integer in
            ``1..16``. When omitted, the solver default (3) is used.
        f_min: GSLS only, required. Lower edge of the physical fitting
            band, accepted in the same forms as ``f_ref``. The
            band must contain the reference frequency (10 Hz when omitted).
        f_max: GSLS only, required. Upper edge of the physical fitting
            band. Must exceed ``f_min``.
        fit_tolerance: GSLS only. Bound on the sampled relative inverse-Q
            fitting error, in ``(0, 1)``. When omitted, the solver default
            (0.15) is used.
        reference_frequency: Compatibility alias for ``f_ref``.
        frequency_min: Compatibility alias for ``f_min``.
        frequency_max: Compatibility alias for ``f_max``.
        f0: Compatibility alias for ``f_ref``.
        extra: Additional solver fields preserved on round trip.
        **kwargs: Additional solver fields preserved on round trip.

    Raises:
        ValueError: If a supplied field is out of range, or, for ``"gsls"``,
            if the band is inverted or the reference frequency (10 Hz when
            omitted) lies outside it. A missing GSLS band is reported by :meth:`from_fs`,
            :meth:`to_fs` and :meth:`validate` rather than the constructor so
            that a model can select ``"gsls"`` before its band is attached.
        TypeError: If a supplied field has the wrong type.

    Notes:
        Specify each frequency only once. The solver keys remain
        ``reference_frequency``, ``frequency_min`` and ``frequency_max``.

        GSLS band and fit fields are exported only when ``model == "gsls"``;
        they are never written for ``"kjartansson"`` or ``"none"``. For
        ``"gsls"``, GSLS keys found in ``extra`` or ``**kwargs`` are promoted
        to the typed fields. Layer properties supply ``Qp``/``Qs``/``Q``.
        One supplied Q gives shared relaxation; isotropic elastic materials
        may supply separate ``Qp`` and ``Qs``.

        The ``"none"`` model makes the solver ignore solid-frame quality
        factors such as ``Qp``, ``Qs``, ``Qk``, and ``Qmu``. It does not disable
        JKD hydraulic dispersion.
    """

    model: AttenuationModel = "kjartansson"
    f_ref: Optional[Any] = None
    mechanisms: Optional[int] = None
    f_min: Optional[Any] = None
    f_max: Optional[Any] = None
    fit_tolerance: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        model: str = "kjartansson",
        f_ref: Optional[Any] = None,
        *,
        mechanisms: Optional[int] = None,
        f_min: Optional[Any] = None,
        f_max: Optional[Any] = None,
        fit_tolerance: Optional[float] = None,
        reference_frequency: Optional[Any] = None,
        frequency_min: Optional[Any] = None,
        frequency_max: Optional[Any] = None,
        f0: Optional[Any] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.model = _normalize_model(model)
        reference = _one_frequency(
            f_ref=f_ref, reference_frequency=reference_frequency, f0=f0
        )
        self.f_ref = (
            _normalize_reference_frequency(reference, "f_ref")
            if reference is not None
            else None
        )
        self._init_extra(extra, **kwargs)

        typed = {
            "mechanisms": mechanisms,
            "f_min": _one_frequency(f_min=f_min, frequency_min=frequency_min),
            "f_max": _one_frequency(f_max=f_max, frequency_max=frequency_max),
            "fit_tolerance": fit_tolerance,
        }
        if self.model == "gsls":
            for key in (*_GSLS_FIELDS, "f_min", "f_max"):
                if key not in self.extra:
                    continue
                attr = _GSLS_FIELDS.get(key, key)
                value = self.extra.pop(key)
                if typed[attr] is not None:
                    raise ValueError(
                        f"Specify only one value for attenuation {attr}. "
                        "The field appears in both inputs"
                    )
                if value is None:
                    raise TypeError(f"attenuation {attr} must not be null")
                typed[attr] = value

        self.mechanisms = (
            _normalize_mechanisms(typed["mechanisms"])
            if typed["mechanisms"] is not None
            else None
        )
        self.f_min = (
            _normalize_reference_frequency(typed["f_min"], "f_min")
            if typed["f_min"] is not None
            else None
        )
        self.f_max = (
            _normalize_reference_frequency(typed["f_max"], "f_max")
            if typed["f_max"] is not None
            else None
        )
        self.fit_tolerance = (
            _normalize_fit_tolerance(typed["fit_tolerance"])
            if typed["fit_tolerance"] is not None
            else None
        )
        if self.model == "gsls":
            self._check_gsls(require_band=False)

    @property
    def reference_frequency(self) -> Optional[Any]:
        """Compatibility alias for ``f_ref``."""
        return self.f_ref

    @reference_frequency.setter
    def reference_frequency(self, value: Optional[Any]) -> None:
        self.f_ref = value

    f0 = reference_frequency

    @property
    def frequency_min(self) -> Optional[Any]:
        """Compatibility alias for ``f_min``."""
        return self.f_min

    @frequency_min.setter
    def frequency_min(self, value: Optional[Any]) -> None:
        self.f_min = value

    @property
    def frequency_max(self) -> Optional[Any]:
        """Compatibility alias for ``f_max``."""
        return self.f_max

    @frequency_max.setter
    def frequency_max(self, value: Optional[Any]) -> None:
        self.f_max = value

    def validate(self) -> None:
        """Validate the configuration as the solver will read it.

        Raises:
            ValueError: If a ``"gsls"`` configuration lacks its band, has an
                inverted band, or places the reference frequency outside it,
                or if any field is out of range.
            TypeError: If a field has the wrong type.
        """

        model = _normalize_model(self.model)
        reserved = self.extra.keys() & {*_REFERENCE_FREQUENCY_KEYS, "f_min", "f_max"}
        if reserved:
            raise ValueError(
                f"Set attenuation {', '.join(sorted(reserved))} directly instead of in extra"
            )
        if self.f_ref is not None:
            _normalize_reference_frequency(self.f_ref, "f_ref")
        if model != "gsls":
            return
        if self.mechanisms is not None:
            _normalize_mechanisms(self.mechanisms)
        if self.fit_tolerance is not None:
            _normalize_fit_tolerance(self.fit_tolerance)
        self._check_gsls(require_band=True)

    def _check_gsls(self, *, require_band: bool) -> None:
        missing = [name for name in ("f_min", "f_max") if getattr(self, name) is None]
        if missing:
            if require_band:
                raise ValueError(
                    "gsls attenuation requires f_min and f_max "
                    "in Hz, missing " + ", ".join(missing)
                )
            return
        low = _frequency_hz(self.f_min, "f_min")
        high = _frequency_hz(self.f_max, "f_max")
        if not low < high:
            raise ValueError(
                "gsls attenuation requires f_min < f_max, "
                f"received {low:g} Hz and {high:g} Hz"
            )
        if self.f_ref is None:
            if not low <= _DEFAULT_REFERENCE_HZ <= high:
                raise ValueError(
                    "gsls attenuation f_ref defaults to "
                    f"{_DEFAULT_REFERENCE_HZ:g} Hz, outside the band "
                    f"[{low:g}, {high:g}] Hz. Set f_ref within it"
                )
            return
        reference = _frequency_hz(self.f_ref, "f_ref")
        if not low <= reference <= high:
            raise ValueError(
                "gsls attenuation f_ref must lie in the band "
                f"[{low:g}, {high:g}] Hz, received {reference:g} Hz"
            )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "AttenuationConfig":
        """Deserialize a solver attenuation mapping.

        Args:
            data: Solver attenuation payload.

        Returns:
            Normalized attenuation configuration.

        Raises:
            ValueError: If multiple aliases for a frequency are present, or
                a ``"gsls"`` payload is incomplete or inconsistent.
        """
        payload = copy.deepcopy(dict(data))
        reference_keys = [key for key in _REFERENCE_FREQUENCY_KEYS if key in payload]
        if len(reference_keys) > 1:
            names = ", ".join(reference_keys)
            raise ValueError(
                "Attenuation accepts only one of f_ref, reference_frequency, or "
                f"f0. Received {names}"
            )

        model = payload.pop("model", "kjartansson")
        reference_frequency = payload.pop(reference_keys[0]) if reference_keys else None
        if reference_keys and reference_frequency is None:
            raise TypeError("attenuation reference_frequency must be a positive scalar")
        config = cls(
            model=model,
            f_ref=reference_frequency,
            extra=payload,
        )
        config.validate()
        return config

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the canonical solver attenuation block.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            Solver-ready attenuation mapping.

        Raises:
            ValueError: If the configuration is invalid (see :meth:`validate`).
        """

        self.validate()
        model = _normalize_model(self.model)
        payload: Dict[str, Any] = {"model": model}
        if self.f_ref is not None:
            payload["reference_frequency"] = _frequency_to_fs(self.f_ref, "f_ref")
        if model == "gsls":
            if self.mechanisms is not None:
                payload["mechanisms"] = _normalize_mechanisms(self.mechanisms)
            payload["frequency_min"] = _frequency_to_fs(self.f_min, "f_min")
            payload["frequency_max"] = _frequency_to_fs(self.f_max, "f_max")
            if self.fit_tolerance is not None:
                payload["fit_tolerance"] = _normalize_fit_tolerance(self.fit_tolerance)

        return merge_extra(payload, self.extra, "AttenuationConfig")

    def fs_extra(self) -> Dict[str, Any]:
        """Return ``extra`` plus the exported GSLS fields as plain solver keys.

        Model containers that store only ``model``/``reference_frequency`` and
        a pass-through mapping can keep this mapping and hand it back as
        ``extra``; the constructor promotes the GSLS keys again for
        ``model == "gsls"``.

        Returns:
            Deep copy of ``extra`` merged with the GSLS band and fit fields.
        """

        payload = copy.deepcopy(dict(self.extra))
        if _normalize_model(self.model) != "gsls":
            return payload
        for key, attr in _GSLS_FIELDS.items():
            value = getattr(self, attr)
            if value is None:
                continue
            payload[key] = (
                _frequency_to_fs(value, attr)
                if key.startswith("frequency_")
                else copy.deepcopy(value)
            )
        return payload


def _one_frequency(**aliases: Any) -> Any:
    """Return the one supplied spelling, allowing omitted values."""
    supplied = [name for name, value in aliases.items() if value is not None]
    if len(supplied) > 1:
        raise ValueError(f"Specify only one of {', '.join(supplied)}")
    return aliases[supplied[0]] if supplied else None


def _normalize_model(model: Any) -> AttenuationModel:
    if not isinstance(model, str):
        raise TypeError(
            f"attenuation model must be a string, got {type(model).__name__}"
        )
    normalized = model.strip().casefold()
    if normalized not in _SUPPORTED_MODELS:
        supported = ", ".join(sorted(_SUPPORTED_MODELS))
        raise ValueError(
            f"Unsupported attenuation model {model!r}; supported models: {supported}"
        )
    return cast(AttenuationModel, normalized)


def _normalize_reference_frequency(
    value: Any, name: str = "reference_frequency"
) -> Any:
    if is_quantity(value):
        try:
            converted = value.to("Hz")
        except Exception as exc:
            raise ValueError(
                f"attenuation {name} units must be compatible with frequency"
            ) from exc
        _normalize_positive_scalar(converted.magnitude, name)
        return value

    if isinstance(value, Mapping):
        payload = copy.deepcopy(dict(value))
        unknown = set(payload) - {"value", "units"}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(
                f"attenuation {name} mapping accepts only value "
                f"and units; received {names}"
            )
        if "value" not in payload:
            raise ValueError(f"attenuation {name} mapping must contain value")
        magnitude = _normalize_positive_scalar(payload["value"], name)
        if "units" not in payload:
            return {"value": magnitude}
        units = payload["units"]
        try:
            ureg.Quantity(1.0, units).to("Hz")
        except Exception as exc:
            raise ValueError(
                f"attenuation {name} units must be compatible with frequency"
            ) from exc
        return value_and_units_to_fs(magnitude, unit_expression(units))

    return _normalize_positive_scalar(value, name)


def _frequency_to_fs(value: Any, name: str = "reference_frequency") -> Any:
    normalized = _normalize_reference_frequency(value, name)
    # Frequency is fixed at Hz, which Sauce reads bare numbers in; solvers
    # that read contract-unit quantities get it tagged.
    if is_quantity(normalized):
        return quantity_to_fs(normalized)
    if normalized is None or isinstance(normalized, Mapping):
        return copy.deepcopy(normalized)
    return contract_quantity(normalized, "Hz")


def _frequency_hz(value: Any, name: str = "reference_frequency") -> float:
    normalized = _normalize_reference_frequency(value, name)
    if is_quantity(normalized):
        return float(normalized.to("Hz").magnitude)
    if isinstance(normalized, Mapping):
        magnitude = float(normalized["value"])
        units = normalized.get("units")
        if units is None:
            return magnitude
        return float(ureg.Quantity(magnitude, units).to("Hz").magnitude)
    return float(normalized)


def _normalize_mechanisms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(
            "attenuation mechanisms must be an integer in " f"1..{_GSLS_MAX_MECHANISMS}"
        )
    count = int(value)
    if not 1 <= count <= _GSLS_MAX_MECHANISMS:
        raise ValueError(
            f"attenuation mechanisms must lie in 1..{_GSLS_MAX_MECHANISMS}; "
            f"received {count}"
        )
    return count


def _normalize_fit_tolerance(value: Any) -> float:
    if isinstance(value, (bool, str, bytes)) or np.ndim(value) != 0:
        raise TypeError("attenuation fit_tolerance must be a real scalar in (0, 1)")
    try:
        tolerance = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "attenuation fit_tolerance must be a real scalar in (0, 1)"
        ) from exc
    if not math.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError(
            f"attenuation fit_tolerance must lie in (0, 1); received {value!r}"
        )
    return tolerance


def _normalize_positive_scalar(
    value: Any, name: str = "reference_frequency"
) -> Union[int, float]:
    if isinstance(value, (bool, str, bytes)) or np.ndim(value) != 0:
        raise TypeError(f"attenuation {name} must be a positive scalar")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"attenuation {name} must be a positive scalar") from exc
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"attenuation {name} must be a finite positive scalar")
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, (int, float)) else numeric
