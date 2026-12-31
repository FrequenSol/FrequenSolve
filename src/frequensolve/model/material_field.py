"""Independent material inputs shared by physical properties and surveys."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .property import Property, PropertyExpression, PropertyMap, _expression_nodes

if TYPE_CHECKING:
    from frequensolve.imaging.controls import MeshParameters, ScalarParameter


class MaterialField(PropertyExpression):
    """An independent material input with a persistent identity.

    A name labels a control. Reuse the same field in every expression or
    survey that should see the same unknown. The data may be a scalar,
    quantity, labelled array or file accepted by Property.
    """

    def __init__(self, name: str, value: Any, *, units: Any = None):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("A material field name must be a Python identifier")
        self.name = name
        self._identity = uuid4().hex
        self._reference = Property.from_value(value)
        if self._reference.expression is not None or hasattr(
            self._reference, "control"
        ):
            raise ValueError("MaterialField requires independent, unparameterized data")
        if units is not None:
            from frequensolve.units import unit_expression

            self._reference = copy.copy(self._reference)
            unit = unit_expression(units)
            if self._reference.units is not None and self._reference.units != unit:
                raise ValueError(
                    f"{name} already declares units {self._reference.units}"
                )
            self._reference.units = unit
        super().__init__({"field": name})
        self._inputs = {name: self}

    @property
    def identity(self) -> str:
        """Stable identity of this independent input across model copies and loads."""
        return self._identity

    @property
    def units(self) -> str | None:
        """Explicit reference units, if any."""
        return self._reference.units

    def mesh(self, *, frequency: Any, epw: Any, **options: Any) -> MeshParameters:
        """Use an independently sized adaptive mesh for this input."""
        from frequensolve.imaging.controls import MeshParameters

        return MeshParameters(self, frequency=frequency, epw=epw, **options)

    def scalar(self, **options: Any) -> ScalarParameter:
        """Use one coefficient across the whole material support."""
        from frequensolve.imaging.controls import ScalarParameter

        return ScalarParameter(self, **options)

    def __repr__(self) -> str:
        return f"MaterialField({self.name!r}, units={self.units!r})"


class MaterialProperties(PropertyMap):
    """Lower field handles to ordinary primary references or auxiliary data.

    The binding table is saved as layer metadata. Expression trees and data
    payloads use the existing solver format. An identity only occurs once
    per layer, even when several output properties use it.
    """

    def __init__(self, values: Any, fields: PropertyMap, bindings: Any, **kwargs: Any):
        super().__init__(**kwargs)
        self.fields = fields
        self.bindings: dict[str, dict[str, str]] = {}
        if values:
            self.update(values)
        if not isinstance(bindings, dict):
            raise ValueError("material_fields must be a mapping of input descriptors")
        seen_ids = set()
        seen_keys = set()
        for name, entry in bindings.items():
            if not isinstance(entry, dict) or entry.get("kind") not in ("ref", "field"):
                raise ValueError(f"Invalid material field binding for {name!r}")
            source = self if entry["kind"] == "ref" else fields
            if entry.get("key") not in source or not isinstance(entry.get("id"), str):
                raise ValueError(f"Missing material field data for {name!r}")
            address = (entry["kind"], entry["key"])
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or not entry["id"]
                or entry["id"] in seen_ids
                or address in seen_keys
            ):
                raise ValueError(f"Ambiguous material field binding for {name!r}")
            seen_ids.add(entry["id"])
            seen_keys.add(address)
            self.bindings[name] = dict(entry)

    def validate_bindings(self, layer: str) -> None:
        """Check the final dependency graph before writing any material files."""
        if not self.bindings:
            return
        for name, entry in self.bindings.items():
            source = self if entry["kind"] == "ref" else self.fields
            if entry["key"] not in source:
                raise ValueError(f"{layer}.{name} has no material field data")
        visited: set[str] = set()
        path: list[str] = []

        def visit(key: str) -> None:
            if key in visited or key not in self:
                return
            if key in path:
                raise ValueError(
                    f"{layer} has a circular material expression: {' -> '.join(path + [key])}"
                )
            path.append(key)
            expr = self[key].expression
            if expr is not None:
                for wire in expr.field_names():
                    if wire not in self.fields:
                        raise ValueError(
                            f"{layer}.{key} references absent field {wire!r}"
                        )
                for dep in expr.depends_on():
                    visit(dep)
            path.pop()
            visited.add(key)

        for key in self:
            visit(key)

    def _binding(self, field: MaterialField) -> dict[str, str] | None:
        entry = self.bindings.get(field.name)
        if entry is not None and entry["id"] != field.identity:
            raise ValueError(
                f"Distinct inputs named {field.name!r} on one material. Give each field a unique name."
            )
        return entry

    def material_field(self, name: str) -> MaterialField:
        """Recreate a handle with the saved identity, including after loading a model."""
        entry = self.bindings[name]
        source = self if entry["kind"] == "ref" else self.fields
        data = source[entry["key"]]
        reference = getattr(data, "reference", data)
        if reference.units is None and data.units is not None:
            reference = copy.copy(reference)
            reference.units = data.units
        field = MaterialField(name, reference)
        field._identity = entry["id"]
        return field

    def _prune(self, key: str) -> None:
        """Drop replaced bindings and payloads that no expression still reads."""
        if not self.bindings:
            return
        used = {
            name
            for item in self.values()
            if item.expression is not None
            for name in item.expression.field_names()
        }
        for name, entry in list(self.bindings.items()):
            wire = entry["key"]
            if entry["kind"] == "field":
                if wire in used:
                    continue
                del self.fields[wire]
            elif wire != key or (key in self and hasattr(self[key], "control")):
                continue
            del self.bindings[name]

    def __delitem__(self, key: str) -> None:
        key = self._normalize_key(key)
        if self.bindings and any(
            item.expression is not None and key in item.expression.depends_on()
            for item in self.values()
        ):
            raise ValueError(f"Other properties still depend on {key!r}")
        super().__delitem__(key)
        self._prune(key)

    def __setitem__(self, key: str, value: Any) -> None:
        key = self._normalize_key(key)
        if isinstance(value, MaterialField):
            entry = self._binding(value)
            if entry and entry["kind"] == "ref" and entry["key"] != key:
                super().__setitem__(key, PropertyExpression.ref(entry["key"]))
                self._prune(key)
                return
            super().__setitem__(key, value._reference)
            if entry and entry["kind"] == "field":
                # A primary property can be declared after its dependents.
                for item in self.values():
                    if item.expression is None:
                        continue
                    for node in _expression_nodes(item.expression.node):
                        if node.get("field") == entry["key"]:
                            del node["field"]
                            node["ref"] = key
            self._prune(key)
            self.bindings[value.name] = dict(kind="ref", key=key, id=value.identity)
            return
        expr = value.expression if isinstance(value, Property) else value
        if isinstance(expr, PropertyExpression) and expr._inputs:
            # Resolve every input before changing the layer. A single traversal
            # avoids renaming generated addresses a second time.
            node = expr.to_fs()
            entries = {}
            for name, field in expr._inputs.items():
                entry = self._binding(field)
                if entry is None:
                    wire = "mf_" + name
                    if wire in self.fields:
                        raise ValueError(
                            f"Material field {name!r} conflicts with auxiliary field {wire!r}"
                        )
                    entry = dict(kind="field", key=wire, id=field.identity)
                if entry["kind"] == "ref" and entry["key"] == key:
                    raise ValueError(f"Circular reference to material property {key!r}")
                entries[name] = entry
            for part in _expression_nodes(node):
                if part.get("field") in entries:
                    entry = entries[part.pop("field")]
                    part[entry["kind"]] = entry["key"]
            prop = (
                copy.copy(value) if isinstance(value, Property) else Property.expr(expr)
            )
            prop.expression = PropertyExpression(node)
            for name, entry in entries.items():
                if name not in self.bindings:
                    self.fields[entry["key"]] = expr._inputs[name]._reference
                    self.bindings[name] = entry
            value = prop
        super().__setitem__(key, value)
        self._prune(key)
