"""Boundary-condition models for FrequenSolve mesh boundaries."""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from frequensolve.units import (
    Q_,
    UnitInputs,
    _as_unit_defaults,
    _is_unitless,
    _scalar_in_units,
    _with_units,
    contract_quantity,
    default_units,
    is_quantity,
)
from frequensolve.util.mixins import ExtraFieldsMixin, merge_extra
from frequensolve.util.named_list import NamedList

__all__ = ["BoundaryCondition", "PML", "GravitySurfaceBC", "BoundaryConditions"]

ConditionInput = Union[str, Sequence[str]]
BoundaryLabel = Union[str, int]

_DEFAULT_PML_REFLECTIVITY = 1e-2
_REMOVED_BOUNDARY_CONDITION_FIELDS = {"kind"}


_LEGACY_PML_OPTIONS = {
    **{
        f"pml_{key}": key
        for key in (
            "wavelengths",
            "exponent",
            "constant",
            "reflectivity",
            "max_stretch",
            "stretch_guard",
            "cfs_frequency",
            "multiaxial",
            "damping",
            "grading",
            "radial",
        )
    },
    "pml_reflection": "reflectivity",
    **{
        key: key
        for key in (
            "stretch_limit",
            "size_limit",
            "domain_extension",
            "max_volume_ratio",
            "weaken_when_clipped",
        )
    },
}


def _pml_options(
    advanced: Optional[Mapping[str, Any]], extra: Dict[str, Any]
) -> Dict[str, Any]:
    """Collect explicit advanced settings and consume legacy flat aliases."""
    if advanced is not None and not isinstance(advanced, Mapping):
        raise TypeError("pml_advanced must be a mapping")
    values = {
        key: copy.deepcopy(value)
        for key, value in (advanced or {}).items()
        if value is not None
    }
    unknown = values.keys() - set(_LEGACY_PML_OPTIONS.values())
    if unknown:
        raise ValueError(f"Unknown pml_advanced options: {', '.join(sorted(unknown))}")
    for legacy, key in _LEGACY_PML_OPTIONS.items():
        if legacy not in extra:
            continue
        value = extra.pop(legacy)
        if value is None:
            continue
        if key in values:
            if legacy == "pml_reflection":
                raise ValueError(
                    "Specify only one of pml_reflectivity or pml_reflection, or use pml_advanced.reflectivity"
                )
            raise ValueError(f"Duplicate PML option {key!r}; use pml_advanced")
        values[key] = value
    return values


def _reject_removed_fields(payload: Mapping[str, Any], owner: str) -> None:
    removed = sorted(_REMOVED_BOUNDARY_CONDITION_FIELDS.intersection(payload))
    if removed:
        names = ", ".join(removed)
        raise TypeError(f"{owner} no longer accepts removed field(s): {names}")


def _normalize_condition(condition: Any) -> str:
    value = str(condition).strip().lower()
    if not value:
        raise ValueError("Boundary condition names cannot be empty")
    return value


def _normalize_conditions(value: ConditionInput) -> List[str]:
    if isinstance(value, str):
        return [_normalize_condition(value)]
    return [_normalize_condition(condition) for condition in value]


def _normalize_boundaries(
    value: Union[BoundaryLabel, Sequence[BoundaryLabel]],
) -> List[BoundaryLabel]:
    if isinstance(value, (str, int)):
        return [value]
    return list(value)


@dataclass(init=False)
class BoundaryCondition(UnitInputs, ExtraFieldsMixin):
    """One named boundary-condition assignment.

    A boundary condition applies solver condition names to mesh boundary
    labels. A plain ``"pml"`` condition uses the solver's automatic layer policy.

    Args:
        name: Optional diagnostic name.
        boundaries: One or more mesh boundary labels.
        conditions: One or more condition names, such as ``"free"``,
            ``"pml:impedance"``, or ``"sponge"``.
        pml_advanced: Expert absorber overrides such as ``size_limit``,
            ``max_volume_ratio``, ``multiaxial``, or ``cfs_frequency`` (Hz).
            A bare ``size_limit`` is read in the simulation's default length
            (metres unless the project or simulation sets another).
        extra: Additional solver-facing boundary fields. Legacy flat PML
            keywords are accepted and normalized to ``pml_advanced``.
    """

    name: Optional[str] = None
    boundaries: List[BoundaryLabel] = field(default_factory=list)
    conditions: Optional[List[str]] = None
    pml_advanced: Dict[str, Any] = field(default_factory=dict)
    extra: Dict = field(default_factory=dict)

    def __init__(
        self,
        name: Optional[str] = None,
        boundaries: Optional[Union[BoundaryLabel, Sequence[BoundaryLabel]]] = None,
        conditions: Optional[ConditionInput] = None,
        *legacy_pml: Any,
        pml_advanced: Optional[Mapping[str, Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if legacy_pml:
            names = (
                "pml_wavelengths",
                "pml_exponent",
                "pml_reflectivity",
                "pml_constant",
                "extra",
            )
            if len(legacy_pml) > len(names):
                raise TypeError("Too many positional arguments for BoundaryCondition")
            positional = dict(zip(names, legacy_pml))
            if positional.keys() & kwargs.keys() or (
                "extra" in positional and extra is not None
            ):
                raise TypeError("Duplicate arguments for BoundaryCondition")
            extra = positional.pop("extra", extra)
            kwargs.update(positional)
        _reject_removed_fields(kwargs, "BoundaryCondition")
        extra_payload = copy.deepcopy(dict(extra or {}))
        _reject_removed_fields(extra_payload, "BoundaryCondition")
        self.name = name
        self.boundaries = [] if boundaries is None else boundaries
        self.conditions = (
            None if conditions is None else _normalize_conditions(conditions)
        )
        self._init_extra(extra_payload, **kwargs)
        self.pml_advanced = _pml_options(pml_advanced, self.extra)
        self.__post_init__()

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report a bare ``pml_advanced`` ``size_limit``."""

        defaults = _as_unit_defaults(defaults)
        value = (self.pml_advanced or {}).get("size_limit")
        if _is_unitless(value):
            yield "pml_advanced['size_limit']", defaults.unit_for("length"), value

    def __post_init__(self) -> None:
        if self.conditions is None:
            raise ValueError("BoundaryCondition requires `conditions`")
        self.conditions = _normalize_conditions(self.conditions)
        self.boundaries = _normalize_boundaries(self.boundaries)

    @property
    def pml_wavelengths(self) -> Any:
        """Return the legacy width view in reference wavelengths."""
        return self.pml_advanced.get("wavelengths", 0.5)

    @pml_wavelengths.setter
    def pml_wavelengths(self, value: Any) -> None:
        self.pml_advanced["wavelengths"] = value

    @property
    def pml_exponent(self) -> Any:
        """Return the legacy profile exponent view."""
        return self.pml_advanced.get("exponent", 3.0)

    @pml_exponent.setter
    def pml_exponent(self, value: Any) -> None:
        self.pml_advanced["exponent"] = value

    @property
    def pml_reflectivity(self) -> Any:
        """Return the legacy target reflection view."""
        return self.pml_advanced.get("reflectivity", _DEFAULT_PML_REFLECTIVITY)

    @pml_reflectivity.setter
    def pml_reflectivity(self, value: Any) -> None:
        self.pml_advanced["reflectivity"] = value

    @property
    def pml_constant(self) -> Any:
        """Return the legacy explicit damping constant view."""
        return self.pml_advanced.get("constant")

    @pml_constant.setter
    def pml_constant(self, value: Any) -> None:
        self.pml_advanced["constant"] = value

    @classmethod
    def from_fs(cls, data: Dict) -> "BoundaryCondition":
        """Deserialize a boundary-condition assignment.

        Args:
            data: Serialized boundary-condition mapping.

        Returns:
            ``BoundaryCondition`` instance.
        """

        data = copy.deepcopy(data)
        if data.get("_type") == "PML":
            return PML._from_fs(data)
        serialized_conditions = data.get("conditions", [])
        if isinstance(serialized_conditions, str):
            serialized_conditions = [serialized_conditions]
        if (
            cls is BoundaryCondition
            and data.get("name")
            and [_normalize_condition(value) for value in serialized_conditions]
            == ["gravity_surface"]
        ):
            return GravitySurfaceBC._from_fs(data)
        data.pop("_type", None)
        _reject_removed_fields(data, "BoundaryCondition")
        return cls(
            name=data.pop("name", None),
            boundaries=data.pop("boundaries"),
            conditions=data.pop("conditions"),
            pml_advanced=data.pop("pml_advanced", None),
            extra=data,
        )

    def has_condition(self, condition: str) -> bool:
        """Return whether this assignment includes a condition.

        Args:
            condition: Condition name to check. The name is normalized using the
                same rules as constructor input.

        Returns:
            ``True`` when the normalized condition is present.
        """

        return _normalize_condition(condition) in (self.conditions or ())

    def to_fs(self, ctx=None) -> Dict:
        """Serialize the assignment for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible boundary-condition payload.
        """

        extra = dict(self.extra)
        advanced = _pml_options(self.pml_advanced, extra)
        if advanced.get("size_limit") is not None:
            # Sauce reads {value, units}; a bare number has the default length.
            advanced["size_limit"] = _with_units(advanced["size_limit"], "length")
        if advanced.get("cfs_frequency") is not None:
            # Hz by contract; bare numbers are already in Hz.
            advanced["cfs_frequency"] = contract_quantity(
                _scalar_in_units(advanced["cfs_frequency"], "Hz", "cfs_frequency"),
                "Hz",
            )
        conditions = self.conditions or []
        bc_dict = {"conditions": list(conditions), "boundaries": self.boundaries}
        if advanced and any(
            c.split(":", 1)[0] in {"pml", "sponge"} for c in conditions
        ):
            bc_dict["pml_advanced"] = advanced
        if self.name:
            bc_dict["name"] = self.name
        return merge_extra(bc_dict, extra, "BoundaryCondition")


class PML(BoundaryCondition):
    """Absorbing boundary with a preset for cost and reflection.

    Args:
        boundaries: Mesh boundary label or labels to absorb waves on.
        preset: "balanced" for automatic sizing, "fast" for a smaller layer,
            or "low_reflection" for a wider absorption path.
        max_thickness: Optional maximum layer thickness. Accepts a length
            quantity, or a number in the simulation's default length (metres
            unless the project or simulation sets another).
    """

    _OPTIONS = {
        "balanced": {},
        "fast": {"wavelengths": 0.25, "reflectivity": 0.1, "max_volume_ratio": 1.0},
        "low_reflection": {"wavelengths": 1.5, "max_volume_ratio": 4.0},
    }

    def __init__(
        self,
        boundaries: Union[BoundaryLabel, Sequence[BoundaryLabel]],
        *,
        preset: str = "balanced",
        max_thickness: Any = None,
    ) -> None:
        if not isinstance(preset, str) or preset not in self._OPTIONS:
            raise ValueError("PML preset must be balanced, fast, or low_reflection")
        self._preset = preset
        self._max_thickness = None
        options: Dict[str, Any] = dict(self._OPTIONS[preset])
        if max_thickness is not None:
            if isinstance(max_thickness, Mapping) and not max_thickness.get("units"):
                max_thickness = max_thickness["value"]
            if is_quantity(max_thickness) or isinstance(max_thickness, Mapping):
                # Lengths with units are written in metres, as before.
                metres = _scalar_in_units(max_thickness, "m", "max_thickness")
                self._max_thickness = metres
                # Keep the authored units so a saved preset is recognised again.
                options["size_limit"] = _with_units(max_thickness, "length")
            else:
                # A bare cap keeps the default length of the exporting scope.
                self._max_thickness = _scalar_in_units(
                    max_thickness, "1", "max_thickness"
                )
                options["size_limit"] = self._max_thickness
            if self._max_thickness <= 0:
                raise ValueError("max_thickness must be positive")
            # An explicit length cap otherwise replaces the automatic volume budget.
            options.setdefault("max_volume_ratio", 2.0)
        super().__init__(boundaries=boundaries, conditions="pml", pml_advanced=options)
        if not self.boundaries:
            raise ValueError("PML requires at least one boundary")

    @property
    def preset(self) -> str:
        """Return the selected PML preset."""
        return self._preset

    @property
    def max_thickness(self) -> Optional[float]:
        """Return the optional thickness cap in metres.

        A bare cap is read in the default length in effect (metres outside a
        simulation export).
        """
        size_limit = (self.pml_advanced or {}).get("size_limit")
        if self._max_thickness is None or size_limit is None:
            return None
        if _is_unitless(size_limit):
            size_limit = Q_(size_limit, default_units("length"))
        return _scalar_in_units(size_limit, "m", "max_thickness")

    def to_fs(self, ctx=None) -> Dict:
        """Write the preset identity and its resolved solver options."""
        return {**super().to_fs(ctx), "_type": "PML", "preset": self.preset}

    @classmethod
    def _from_fs(cls, data: Dict[str, Any]) -> BoundaryCondition:
        """Restore the shortcut when saved settings still match its preset."""
        preset = data.get("preset")
        advanced = data.get("pml_advanced", {})
        if (
            isinstance(preset, str)
            and preset in cls._OPTIONS
            and isinstance(advanced, Mapping)
        ):
            try:
                authored = cls(
                    data["boundaries"],
                    preset=preset,
                    max_thickness=advanced.get("size_limit"),
                )
            except (TypeError, ValueError):
                pass
            else:
                if data == authored.to_fs():
                    return authored
        # Preserve executable settings from manual edits or a different SDK policy.
        data.pop("_type", None)
        data.pop("preset", None)
        return BoundaryCondition.from_fs(data)


class GravitySurfaceBC(BoundaryCondition):
    """Gravity free surface with optional storm-pressure loading.

    The pressure input may be frequency-domain or time-domain xarray data.
    A DataArray ``source`` dimension defines logical right-hand sides; a
    Dataset or mapping permits each source to use an independent spatial grid.
    The pressure is exported through Acquisition while this object emits only
    the physical boundary operator.

    Args:
        boundaries: Mesh boundary label or labels.
        pressure: Frequency- or time-domain surface pressure data.
        pressure_spectrum: Explicit alias for frequency-domain ``pressure``.
        name: Stable name used to connect the boundary and its loading.
        window: Time-history window, either ``"none"`` or ``"hann"``.
        detrend: Time-history detrending, either ``"none"`` or ``"mean"``.
        unforced: Permit a homogeneous gravity surface without pressure data.
        extra: Additional solver-facing gravity-surface parameters.
    """

    def __init__(
        self,
        boundaries: Optional[Union[BoundaryLabel, Sequence[BoundaryLabel]]] = None,
        *,
        pressure: Any = None,
        pressure_spectrum: Any = None,
        name: str = "gravity_surface",
        window: str = "none",
        detrend: str = "none",
        unforced: bool = False,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if pressure is not None and pressure_spectrum is not None:
            raise ValueError("Specify only one of pressure or pressure_spectrum")
        pressure_data = pressure if pressure is not None else pressure_spectrum
        if not str(name).strip():
            raise ValueError("GravitySurfaceBC requires a non-empty name")

        self.pressure = pressure_data
        self.window = window
        self.detrend = detrend
        self.unforced = bool(unforced)
        super().__init__(
            name=str(name),
            boundaries=boundaries,
            conditions="gravity_surface",
            extra=extra,
            **kwargs,
        )

    @classmethod
    def _from_fs(cls, data: Dict[str, Any]) -> "GravitySurfaceBC":
        """Deserialize a solver boundary; its loading lives in Acquisition."""

        payload = copy.deepcopy(data)
        payload.pop("_type", None)
        payload.pop("conditions", None)
        return cls(
            name=payload.pop("name", "gravity_surface"),
            boundaries=payload.pop("boundaries"),
            unforced=True,
            extra=payload,
        )

    def boundary_loading(self) -> Optional[Any]:
        """Build the Acquisition loading represented by the pressure shortcut."""

        if self.pressure is None:
            return None
        from frequensolve.seismic.boundary_loadings import SurfacePressureLoading

        return SurfacePressureLoading(
            pressure=self.pressure,
            boundary_condition=self.name,
            window=self.window,
            detrend=self.detrend,
        )


class BoundaryConditions(NamedList):
    """Named collection of boundary conditions attached to a simulation.

    Args:
        conditions: Initial boundary conditions or serialized condition
            mappings.
    """

    def __init__(
        self,
        conditions: Optional[
            Iterable[Union[BoundaryCondition, Mapping[str, Any]]]
        ] = None,
    ) -> None:
        super().__init__()
        self._boundaries: set[BoundaryLabel] = set()
        for condition in conditions or []:
            self.append(condition)

    @staticmethod
    def _coerce_bc(
        bc: Union[BoundaryCondition, Mapping[str, Any]],
    ) -> BoundaryCondition:
        if isinstance(bc, Mapping):
            bc = BoundaryCondition.from_fs(bc)
        if not isinstance(bc, BoundaryCondition):
            raise TypeError(f"Expected BoundaryCondition, got {type(bc).__name__}")
        return bc

    def _rebuild_boundaries(self) -> None:
        self._boundaries = {boundary for bc in self for boundary in bc.boundaries}

    def __bool__(self) -> bool:
        return len(self) > 0

    def append(self, bc: Union[BoundaryCondition, Mapping[str, Any]]) -> None:
        """Append a boundary condition and update covered boundary labels.

        Args:
            bc: Boundary condition instance or serialized condition mapping.

        Raises:
            TypeError: If ``bc`` cannot be converted to ``BoundaryCondition``.
        """

        bc = self._coerce_bc(bc)
        self._boundaries.update(bc.boundaries)
        super().append(bc)

    def __setitem__(
        self,
        key: Union[str, int],
        value: Union[BoundaryCondition, Mapping[str, Any]],
    ) -> None:
        """Replace a boundary condition by name or index.

        Args:
            key: Boundary-condition name or integer index.
            value: Boundary condition instance or serialized mapping.
        """

        super().__setitem__(key, self._coerce_bc(value))
        self._rebuild_boundaries()

    def __iadd__(
        self, bc: Union[BoundaryCondition, Mapping[str, Any]]
    ) -> "BoundaryConditions":
        """Append a boundary condition and return the collection."""

        self.append(bc)
        return self

    def _preset_absorbing_resolution(self) -> Optional[Dict[str, float]]:
        """Apply fast depth grading when every absorber selects the fast preset."""
        absorbers = [
            bc
            for bc in self
            if any(
                condition.split(":", 1)[0] in {"pml", "sponge"}
                for condition in bc.conditions
            )
        ]
        if absorbers and all(
            isinstance(bc, PML) and bc.preset == "fast" for bc in absorbers
        ):
            return {"outer_frequency_ratio": 0.5}
        return None

    def verify(self, mesh: Any) -> None:
        """Verify that all labeled mesh boundaries have assignments.

        Args:
            mesh: Mesh-like object with a ``boundaries`` attribute.

        Raises:
            ValueError: If a mesh boundary label is not covered by any stored
                boundary condition.
        """

        boundaries = getattr(mesh, "boundaries", None)
        if boundaries is None:
            return
        for boundary in boundaries:
            if boundary not in self._boundaries:
                raise ValueError(f"Boundary {boundary} is not assigned a BC")

    @classmethod
    def from_fs(cls, data: List[Dict]) -> "BoundaryConditions":
        """Deserialize a boundary-condition collection.

        Args:
            data: List of serialized boundary-condition mappings.

        Returns:
            ``BoundaryConditions`` instance.

        Raises:
            TypeError: If ``data`` is not a list.
        """

        data = copy.deepcopy(data)
        if not isinstance(data, list):
            raise TypeError("BCs must be a list of boundary condition payloads")
        return cls(BoundaryCondition.from_fs(bc_data) for bc_data in data)

    def to_fs(self, ctx=None) -> List[Dict]:
        """Serialize all boundary conditions for solver input.

        Args:
            ctx: Optional export context forwarded to each condition.

        Returns:
            List of JSON-compatible boundary-condition payloads.
        """

        return [bc.to_fs(ctx) for bc in self]
