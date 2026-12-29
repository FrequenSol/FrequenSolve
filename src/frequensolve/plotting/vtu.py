"""PyVista helpers for FrequenSolve VTU outputs."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from frequensolve._optional import optional_dependency_error
from frequensolve.plotting._panels import panel_shape

if TYPE_CHECKING:
    import pyvista as pv

__all__ = [
    "read_vtu",
    "vtu_fields",
    "vtu_clim",
    "plot_vtu",
    "plot_vtu_slice",
]

# VTK centres a horizontal bar's title over its tick labels, so a middle label
# collides with the title. Two labels, one at each end, leave the centre free
# for the title and still read well for symmetric wavefield limits and for
# property ranges.
_DEFAULT_SCALAR_BAR_ARGS = {
    "vertical": False,
    "position_x": 0.22,
    "position_y": 0.06,
    "width": 0.56,
    "height": 0.08,
    "n_labels": 2,
    "title_font_size": 16,
    "label_font_size": 14,
    "fmt": "%.4g",
}


def _pyvista():
    try:
        import pyvista as pv
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "VTU plotting",
            extra="visual",
            dependencies=("pyvista",),
            error=exc,
        ) from exc
    return pv


_VTK_SUFFIXES = (".vtu", ".pvtu", ".vtr", ".pvtr")


def read_vtu(path: str | Path) -> pv.DataSet:
    """Read a solver VTK output file with PyVista.

    Accepts the unstructured meshes of domain, surface and line outputs
    (``.vtu``, ``.pvtu``) and the rectilinear grids of ``VtkOutput.grid``
    (``.vtr``, ``.pvtr``). The mesh keeps the file's coordinates; field
    display names and units are read from the file.

    PyVista is imported lazily so the core FrequenSolve Python API remains
    usable without VTK.
    """

    path = Path(path)
    if path.suffix.lower() not in _VTK_SUFFIXES:
        raise ValueError(f"Expected a {', '.join(_VTK_SUFFIXES)} file, got {path}")
    mesh = _pyvista().read(path)
    _attach_vtu_metadata(mesh, _read_vtu_metadata(path))
    return mesh


def _as_vtu_mesh(vtu):
    if isinstance(vtu, (str, Path)):
        return read_vtu(vtu)
    return vtu


def _x_depth_copy(mesh: pv.DataSet) -> pv.DataSet:
    """Return a deep copy of ``mesh`` with 2D data in the (x, depth) plane.

    2D domain outputs put depth in the second coordinate, and so do 2D grid
    outputs (``.vtr``) from current solvers. Grids written by older solvers lie
    in the x-z plane with depth in the third coordinate. The plane is read from
    the coordinates themselves (which axes vary), not assumed, and an x-z grid
    is moved into the x-y plane so both layouts share one view, ``bounds`` and
    colour limits.
    """

    metadata = _vtu_metadata(mesh)
    points = np.asarray(mesh.points) if mesh.n_points else np.zeros((0, 3))
    span = np.ptp(points, axis=0) if len(points) else np.zeros(3)
    if span[0] > 0 and span[1] == 0 and span[2] > 0:
        copy = mesh.cast_to_unstructured_grid()
        if copy is mesh:
            copy = mesh.copy(deep=True)
        copy.points = points[:, [0, 2, 1]]
    else:
        copy = mesh.copy(deep=True)
    return _attach_vtu_metadata(copy, metadata)


def _rasterize_planar_field(
    mesh: pv.DataSet, scalar: str, resolution: int = 600
) -> pv.DataSet:
    """Sample cell shape functions at pixel centres before applying a colormap.

    Rendering a quad directly triangulates it, changing a bilinear scalar into
    two linear pieces. Cell-coloured pixels retain the original interpolant at
    every displayed sample without interpolating vertex colours across leaves.
    """
    if not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError("resolution must be an integer of at least 2")
    lower = mesh.points.min(axis=0)
    span = np.ptp(mesh.points, axis=0)
    axes = np.flatnonzero(span > 0)
    if len(axes) != 2:
        raise ValueError("Expected an axis-aligned planar mesh")
    counts = np.ones(3, dtype=int)
    counts[axes] = np.maximum(1, np.ceil(resolution * span[axes] / span.max())).astype(
        int
    )
    dimensions = np.ones(3, dtype=int)
    dimensions[axes] = counts[axes] + 1
    spacing = np.ones(3)
    spacing[axes] = span[axes] / counts[axes]
    raster = _pyvista().ImageData(dimensions=dimensions, spacing=spacing, origin=lower)
    sampled = raster.cell_centers().sample(mesh)
    values = np.array(sampled.point_data[scalar], dtype=float, copy=True)
    values[sampled["vtkValidPointMask"] == 0] = np.nan
    raster.cell_data[scalar] = values
    return raster


_VTU_METADATA_FIELD = "_frequensolve_vtu_metadata"


def _attach_vtu_metadata(
    mesh: pv.DataSet, metadata: Mapping[str, Any] | None
) -> pv.DataSet:
    # Field data follows the mesh through VTK filters such as clip_box and
    # slice; the attribute keeps the parsed copy for the mesh itself.
    metadata = dict(metadata or {})
    try:
        mesh._frequensolve_vtu_metadata = metadata
    except Exception:
        pass
    try:
        mesh.field_data[_VTU_METADATA_FIELD] = [json.dumps(metadata)]
    except Exception:
        pass
    return mesh


def _read_vtu_metadata(path: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        return {"point": {}, "cell": {}}

    appended_start = raw.find(b"<AppendedData")
    xml_bytes = raw if appended_start < 0 else raw[:appended_start] + b"</VTKFile>"
    try:
        root = ET.fromstring(xml_bytes.decode("utf-8", errors="ignore"))
    except ET.ParseError:
        return {"point": {}, "cell": {}}

    metadata: dict[str, dict[str, dict[str, Any]]] = {"point": {}, "cell": {}}
    for association, tags in (
        ("point", ("PointData/DataArray", "PPointData/PDataArray")),
        ("cell", ("CellData/DataArray", "PCellData/PDataArray")),
    ):
        arrays = [array for tag in tags for array in root.findall(f".//{tag}")]
        for array in arrays:
            name = array.attrib.get("Name")
            if not name:
                continue
            entry = _vtu_array_metadata_from_attrs(array.attrib)
            if entry:
                metadata[association][name] = entry
    # Point coordinates (.vtu) and grid axes (.vtr) carry their length units.
    for tag in (
        "Points/DataArray",
        "PPoints/PDataArray",
        "Coordinates/DataArray",
        "PCoordinates/PDataArray",
    ):
        units = next(
            (
                entry["units"]
                for array in root.findall(f".//{tag}")
                if (entry := _vtu_array_metadata_from_attrs(array.attrib)).get("units")
            ),
            None,
        )
        if units:
            metadata["coordinates"] = {"units": units}
            break
    # A parallel header may omit the array metadata its pieces carry.
    piece = root.find(".//PUnstructuredGrid/Piece[@Source]")
    if piece is None:
        piece = root.find(".//PRectilinearGrid/Piece[@Source]")
    if piece is not None:
        pieces = _read_vtu_metadata(path.parent / piece.attrib["Source"])
        for association, entries in pieces.items():
            metadata.setdefault(association, {})
            for name, entry in entries.items():
                metadata[association].setdefault(name, entry)
    return metadata


def _vtu_array_metadata_from_attrs(attrs: Mapping[str, str]) -> dict[str, Any]:
    display_name = _vtu_attr(
        attrs,
        "fs_display_name",
        "fs_pretty_name",
        "pretty_name",
        "display_name",
        "long_name",
    )
    units = _vtu_attr(
        attrs,
        "fs_units",
        "fs_unit",
        "units",
        "unit",
        "unit_label",
    )
    components = _vtu_attr(
        attrs,
        "fs_components",
        "fs_component_names",
        "component_names",
        "components",
    )
    metadata = {}
    if display_name:
        metadata["display_name"] = _format_vtu_display_name(display_name)
    if units:
        metadata["units"] = units
    component_names = _parse_component_names(components)
    if component_names:
        metadata["components"] = component_names
    return metadata


def _parse_component_names(value: str | None) -> list[str]:
    if not value:
        return []
    text = str(value).strip()
    if not text:
        return []
    for sep in (",", ";", "|"):
        text = text.replace(sep, " ")
    return [part.strip() for part in text.split() if part.strip()]


def _vtu_attr(attrs: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = attrs.get(name)
        if value:
            return value
    normalized = {str(key).lower(): value for key, value in attrs.items()}
    for name in names:
        value = normalized.get(name.lower())
        if value:
            return value
    return None


def _format_vtu_display_name(name: str) -> str:
    name = str(name).replace("_", " ").strip()
    if not name:
        return name
    return name[:1].upper() + name[1:]


def _vtu_metadata(mesh: pv.DataSet) -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    metadata = getattr(mesh, "_frequensolve_vtu_metadata", None)
    if metadata:
        return metadata
    try:
        stored = mesh.field_data[_VTU_METADATA_FIELD]
        metadata = json.loads(str(np.asarray(stored).ravel()[0]))
    except Exception:
        return {}
    return metadata if isinstance(metadata, Mapping) else {}


def _vtu_array_metadata(mesh, association: str, field: str) -> Mapping[str, Any]:
    metadata = _vtu_metadata(mesh)
    if association == "auto":
        return (
            metadata.get("point", {}).get(field)
            or metadata.get("cell", {}).get(field)
            or {}
        )
    return metadata.get(association, {}).get(field, {})


def _vtu_data(mesh, association: str):
    if association == "point":
        return mesh.point_data
    if association == "cell":
        return mesh.cell_data
    raise ValueError("association must be 'auto', 'point', or 'cell'")


def _vtu_field_names(mesh, association: str) -> list[str]:
    if association == "auto":
        names = list(mesh.point_data.keys())
        names.extend(name for name in mesh.cell_data.keys() if name not in names)
        return names
    return list(_vtu_data(mesh, association).keys())


VTU_FIELD_LABELS = {
    "rho": "Rho",
    "vp": "Vp",
    "vs": "Vs",
    "qp": "Qp",
    "qs": "Qs",
}


def vtu_fields(
    vtu,
    *,
    association: str = "auto",
) -> list[str]:
    """Return available point/cell data arrays in a VTU file.

    Args:
        vtu: VTK output file (``.vtu``, ``.pvtu``, ``.vtr``, ``.pvtr``) or mesh
            object accepted by ``plot_vtu`` helpers.
        association: Data association to inspect: ``"auto"``, ``"point"``, or
            ``"cell"``.

    Returns:
        Field names in display order.
    """

    mesh = _as_vtu_mesh(vtu)
    return _vtu_field_names(mesh, association)


def _select_vtu_data(mesh, field: str, association: str):
    if association == "auto":
        if field in mesh.point_data:
            return mesh.point_data, "point"
        if field in mesh.cell_data:
            return mesh.cell_data, "cell"
        available = ", ".join(_vtu_field_names(mesh, "auto")) or "<none>"
        raise KeyError(f"VTU field '{field}' not found. Available fields: {available}")

    data = _vtu_data(mesh, association)
    if field not in data:
        available = ", ".join(data.keys()) or "<none>"
        raise KeyError(
            f"VTU {association} field '{field}' not found. Available fields: {available}"
        )
    return data, association


def _normalize_component_name(component: str) -> str:
    return (
        str(component)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )


def _component_index(
    component: str | int,
    width: int,
    names: Sequence[str] | None = None,
) -> int:
    if isinstance(component, str):
        key = _normalize_component_name(component)
        if key.isdigit():
            index = int(key)
        else:
            metadata_names = list(names or [])
            metadata_lookup = {
                _normalize_component_name(name): i
                for i, name in enumerate(metadata_names[:width])
            }
            if key in metadata_lookup:
                index = metadata_lookup[key]
            else:
                index = _fallback_component_index(key, width)
    else:
        index = int(component)
    if index < 0 or index >= width:
        raise ValueError(f"component index {index} is outside field width {width}")
    return index


def _fallback_component_index(component: str, width: int) -> int:
    names = _fallback_component_names(width)
    if component in names:
        return names[component]
    accepted = sorted(names)
    raise ValueError(
        "component must be an integer or one of the supported component names "
        f"for field width {width}: {', '.join(accepted)}"
    )


def _fallback_component_names(width: int) -> dict[str, int]:
    aliases: dict[str, int] = {}
    if width == 2:
        aliases.update({"x": 0, "r": 0, "y": 1, "z": 1, "theta": 1, "t": 1})
    elif width >= 3:
        aliases.update({"x": 0, "r": 0, "y": 1, "theta": 1, "t": 1, "z": 2})

    if width == 3:
        aliases.update({"xx": 0, "rr": 0, "zz": 1, "xz": 2, "zx": 2, "rz": 2, "zr": 2})
    elif width == 4:
        aliases.update(
            {
                "rr": 0,
                "xx": 0,
                "zz": 1,
                "rz": 2,
                "zr": 2,
                "xz": 2,
                "zx": 2,
                "tt": 3,
                "thetatheta": 3,
                "yy": 3,
            }
        )
    elif width == 6:
        aliases.update(
            {
                "xx": 0,
                "rr": 0,
                "zz": 1,
                "xz": 2,
                "zx": 2,
                "rz": 2,
                "zr": 2,
                "xy": 3,
                "yx": 3,
                "rtheta": 3,
                "thetar": 3,
                "yy": 4,
                "tt": 4,
                "thetatheta": 4,
                "yz": 5,
                "zy": 5,
                "ztheta": 5,
                "thetaz": 5,
            }
        )
    return aliases


def _validate_vtu_part(part: str) -> str:
    aliases = {
        "re": "real",
        "real": "real",
        "im": "imag",
        "imag": "imag",
        "imaginary": "imag",
        "abs": "abs",
        "mag": "abs",
        "magnitude": "abs",
        "amplitude": "abs",
    }
    part = str(part).lower()
    part = aliases.get(part, part)
    if part not in {"real", "imag", "abs"}:
        raise ValueError("part must be 'real'/'re', 'imag'/'im', or 'abs'/'mag'")
    return part


def _part_array(values: np.ndarray, part: str) -> np.ndarray:
    part = _validate_vtu_part(part)
    if np.iscomplexobj(values):
        if part == "real":
            return values.real
        if part == "imag":
            return values.imag
        return np.abs(values)
    if part == "imag":
        raise ValueError("part='imag' requires a complex field or *_imag VTU array")
    if part == "abs":
        return np.abs(values)
    return values


def _strip_vtu_part_suffix(field: str) -> str:
    for suffix in ("_real", "_imag", "_re", "_im", "_abs", "_mag"):
        if field.endswith(suffix):
            return field[: -len(suffix)]
    return field


def _strip_vtu_index(field: str) -> str:
    head, sep, tail = field.rpartition("_")
    if sep and tail.isdigit():
        return head
    return field


def _vtu_source_index(field: str) -> int | None:
    base = _strip_vtu_part_suffix(field)
    _, sep, tail = base.rpartition("_")
    if sep and tail.isdigit():
        return int(tail)
    return None


def _source_indexed_vtu_base(field: str, source: int | str | None) -> str:
    if source is None:
        return field
    base = _strip_vtu_index(_strip_vtu_part_suffix(field))
    return f"{base}_{int(source)}"


def _vtu_field_key(field: str) -> str:
    return _strip_vtu_index(_strip_vtu_part_suffix(field)).lower()


def _default_vtu_label(field: str) -> str:
    key = _vtu_field_key(field)
    if key in VTU_FIELD_LABELS:
        return VTU_FIELD_LABELS[key]
    return " ".join(part.capitalize() for part in key.split("_") if part)


def _vtu_units(field: str, units: Any) -> str | None:
    key = _vtu_field_key(field)
    if isinstance(units, Mapping):
        value = units.get(field, units.get(key))
        return None if value in {None, ""} else str(value)
    if units is not None:
        return None if units == "" else str(units)
    return None


def _vtu_part_label(part: str) -> str:
    return {
        "real": "Real",
        "imag": "Imaginary",
        "abs": "Magnitude",
    }[part]


_VTU_PART_ANNOTATION = re.compile(
    r"\s*\((?:(source\s+\d+)\s*,\s*)?"
    r"(?:real|imaginary|imag|magnitude|amplitude|absolute|abs)\)",
    re.IGNORECASE,
)


def _strip_vtu_part_annotation(label: str) -> str:
    """Remove a solver part annotation such as ``(Real)`` from a display name.

    The solver writes ``Pressure (Real) [Pa]`` or ``Pressure (Source 2, Real)``
    for every part array, including transient fields that are real by nature.
    The plot adds the part back only where it means something.
    """

    def keep_source(match: re.Match[str]) -> str:
        return f" ({match.group(1)})" if match.group(1) else ""

    return _VTU_PART_ANNOTATION.sub(keep_source, label).strip()


def _vtu_part_is_meaningful(
    mesh: pv.DataSet,
    resolved_field: str,
    association: str,
    part: str,
    *,
    complex_values: bool,
) -> bool:
    """Whether the plotted part of a field deserves a label.

    The imaginary part and the magnitude always do. The real part does only for
    a complex field: a complex array, or a ``_re``/``_real`` array stored with
    its imaginary partner, as frequency-domain outputs are. Transient outputs
    store only ``_re`` arrays, and their values are simply the field.
    """

    if part != "real":
        return True
    if complex_values:
        return True
    resolved_part = _resolved_vtu_part(resolved_field, "")
    if resolved_part != "real":
        return False
    base = _strip_vtu_part_suffix(resolved_field)
    names = _vtu_field_names(mesh, association)
    return f"{base}_im" in names or f"{base}_imag" in names


def _vtu_label_has_part(label: str | None, part: str) -> bool:
    if not label:
        return False
    text = label.lower()
    aliases = {
        "real": ("real",),
        "imag": ("imaginary", "imag"),
        "abs": ("magnitude", "amplitude", "absolute", "abs"),
    }[part]
    return any(alias in text for alias in aliases)


def _vtu_display_label(label: str | None, metadata: Mapping[str, Any]) -> str | None:
    """Return the caller's label, or the solver display name without its part."""

    if label:
        return label
    display_name = metadata.get("display_name")
    if not display_name:
        return None
    return _strip_vtu_part_annotation(str(display_name)) or None


def _vtu_scalar_label(
    field: str,
    *,
    part: str,
    component: str | int | None,
    include_part: bool,
    label: str | None,
    units: Any,
) -> str:
    base = label or _default_vtu_label(field)
    unit_label = _vtu_units(field, units)
    if unit_label:
        # Native headers may include the unit in both display_name and units.
        # Normalize only an exact trailing copy; preserve meaningful label text.
        for suffix in (f"[{unit_label}]", f"({unit_label})"):
            if base.rstrip().endswith(suffix):
                base = base.rstrip()[: -len(suffix)].rstrip()
                break
    if component is not None:
        base = f"{base} {str(component).upper()}"
    if include_part:
        base = f"{base} ({_vtu_part_label(part)})"
    if unit_label:
        base = f"{base} [{unit_label}]"
    return base


def _select_vtu_component(
    values: np.ndarray,
    *,
    component: str | int | None,
    metadata: Mapping[str, Any] | None,
) -> np.ndarray:
    values = np.asarray(values)
    if component is not None:
        if values.ndim != 2:
            raise ValueError("component can only be used with vector/tensor VTU fields")
        names = None if metadata is None else metadata.get("components")
        values = values[:, _component_index(component, values.shape[1], names)]
    elif values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    elif values.ndim > 1:
        raise ValueError("component is required for vector/tensor VTU fields")
    return values


def _source_indexed_vtu_part_fields(
    mesh,
    field: str,
    association: str,
    part: str,
    source: int | str | None = None,
) -> list[str]:
    key = _vtu_field_key(field)
    source_index = None if source is None else int(source)
    matches = []
    for name in _vtu_field_names(mesh, association):
        if _vtu_field_key(name) != key:
            continue
        if source_index is not None and _vtu_source_index(name) != source_index:
            continue
        resolved = _resolved_vtu_part(name, "")
        # Real-valued (transient) samples carry no part suffix, e.g. pressure_1.
        real_samples = resolved is None and _vtu_source_index(name) is not None
        if resolved == part or (real_samples and part in {"real", "abs"}):
            matches.append(name)
    return matches


def _ambiguous_source_indexed_field_error(
    field: str,
    part: str,
    matches: list[str],
) -> KeyError:
    bases = sorted({_strip_vtu_part_suffix(name) for name in matches})
    return KeyError(
        f"VTU field '{field}' is ambiguous for part='{part}'. Matching fields: "
        f"{', '.join(matches)}. Specify one source-indexed field base instead, "
        f"for example '{bases[0]}'."
    )


# "Rank" (the MPI rank owning each element) was written as "Subdomain".
_VTU_FIELD_ALIASES = {"rank": {"rank", "subdomain"}, "subdomain": {"rank", "subdomain"}}


def _matched_vtu_field(mesh: pv.DataSet, field: str, association: str) -> str:
    """Return the array a field name means, ignoring case for unique matches.

    Property arrays are ``Vp`` in frequency-domain outputs and may be ``vp``
    in others, and ``Rank`` was formerly ``Subdomain``. An exact name always
    wins; otherwise one case-insensitive (or alias) match is used.
    """
    names = _vtu_field_names(mesh, association)
    if field in names:
        return field
    wanted = _VTU_FIELD_ALIASES.get(field.lower(), {field.lower()})
    matches = [name for name in names if name.lower() in wanted]
    return matches[0] if len(matches) == 1 else field


def _resolve_vtu_scalar(
    mesh: pv.DataSet,
    field: str,
    *,
    association: str,
    component: str | int | None,
    part: str,
    source: int | str | None,
    label: str | None,
    units: Any,
) -> tuple[str, str]:
    part = _validate_vtu_part(part)
    lookup_field = _matched_vtu_field(
        mesh, _source_indexed_vtu_base(field, source), association
    )
    candidate_fields = [lookup_field]
    if part == "real":
        candidate_fields.extend([f"{lookup_field}_real", f"{lookup_field}_re"])
    elif part == "imag":
        candidate_fields.extend([f"{lookup_field}_imag", f"{lookup_field}_im"])
    elif part == "abs":
        candidate_fields.extend([f"{lookup_field}_abs", f"{lookup_field}_mag"])

    data = None
    resolved_association = association
    resolved_field = None
    for name in candidate_fields:
        try:
            data, resolved_association = _select_vtu_data(mesh, name, association)
            resolved_field = name
            break
        except KeyError:
            continue
    if data is None or resolved_field is None:
        matches = _source_indexed_vtu_part_fields(
            mesh,
            field,
            association,
            part,
            source=source,
        )
        if len(matches) == 1:
            resolved_field = matches[0]
            data, resolved_association = _select_vtu_data(
                mesh,
                resolved_field,
                association,
            )
        elif len(matches) > 1:
            raise _ambiguous_source_indexed_field_error(field, part, matches)
    if data is None or resolved_field is None:
        if part == "abs":
            data, resolved_association = _paired_abs_vtu_data(
                mesh,
                lookup_field,
                association,
            )
            resolved_field = f"{lookup_field}_abs"
            values = data
            metadata = _vtu_array_metadata(
                mesh,
                resolved_association,
                resolved_field,
            ) or _paired_vtu_metadata(mesh, lookup_field, resolved_association)
            effective_label = _vtu_display_label(label, metadata)
            effective_units = (
                units
                if units is not None
                else metadata.get("units")
                or _paired_vtu_units(mesh, lookup_field, resolved_association)
            )
            values = _select_vtu_component(
                values,
                component=component,
                metadata=metadata,
            )
            scalar_name = _vtu_scalar_label(
                field,
                part=part,
                component=component,
                include_part=not _vtu_label_has_part(effective_label, part),
                label=effective_label,
                units=effective_units,
            )
            _vtu_data(mesh, resolved_association)[scalar_name] = np.asarray(values)
            return scalar_name, resolved_association
        _select_vtu_data(mesh, lookup_field, association)

    raw_values = np.asarray(data[resolved_field])
    values = raw_values

    metadata = _vtu_array_metadata(mesh, resolved_association, resolved_field)
    effective_label = _vtu_display_label(label, metadata)
    effective_units = units if units is not None else metadata.get("units")
    if effective_units is None and part == "abs":
        effective_units = _paired_vtu_units(mesh, lookup_field, resolved_association)
    resolved_part = _resolved_vtu_part(resolved_field, field)
    if resolved_part == part:
        pass
    elif part == "abs" and not np.iscomplexobj(values):
        try:
            values, resolved_association = _paired_abs_vtu_data(
                mesh, lookup_field, association
            )
        except KeyError:
            values = np.abs(values)
    else:
        values = _part_array(values, part)
    include_part = _vtu_part_is_meaningful(
        mesh,
        resolved_field,
        resolved_association,
        part,
        complex_values=np.iscomplexobj(raw_values),
    ) and not _vtu_label_has_part(effective_label, part)
    values = _select_vtu_component(
        values,
        component=component,
        metadata=metadata,
    )

    scalar_name = _vtu_scalar_label(
        field,
        part=part,
        component=component,
        include_part=bool(include_part),
        label=effective_label,
        units=effective_units,
    )
    _vtu_data(mesh, resolved_association)[scalar_name] = np.asarray(values)
    return scalar_name, resolved_association


def _resolved_vtu_part(resolved_field: str, base_field: str) -> str | None:
    suffix = resolved_field.removeprefix(base_field)
    for candidate in (suffix, resolved_field):
        if candidate.endswith(("_real", "_re")):
            return "real"
        if candidate.endswith(("_imag", "_im")):
            return "imag"
        if candidate.endswith(("_abs", "_mag")):
            return "abs"
    return None


def _paired_abs_vtu_data(mesh, field: str, association: str) -> tuple[np.ndarray, str]:
    for real_suffix, imag_suffix in (("_real", "_imag"), ("_re", "_im")):
        real_name = f"{field}{real_suffix}"
        imag_name = f"{field}{imag_suffix}"
        try:
            real_data, real_assoc = _select_vtu_data(mesh, real_name, association)
            imag_data, imag_assoc = _select_vtu_data(mesh, imag_name, association)
        except KeyError:
            continue
        if real_assoc != imag_assoc:
            raise ValueError(
                f"VTU fields '{real_name}' and '{imag_name}' use different associations"
            )
        return (
            np.hypot(
                np.asarray(real_data[real_name]), np.asarray(imag_data[imag_name])
            ),
            real_assoc,
        )
    available = ", ".join(_vtu_field_names(mesh, association)) or "<none>"
    raise KeyError(
        f"Could not form absolute VTU field '{field}'. Expected '{field}_real'/"
        f"'{field}_imag' or '{field}_re'/'{field}_im'. Available fields: {available}"
    )


def _paired_vtu_units(mesh, field: str, association: str) -> str | None:
    for suffix in ("_real", "_re", "_imag", "_im"):
        name = f"{field}{suffix}"
        try:
            _, resolved_association = _select_vtu_data(mesh, name, association)
        except KeyError:
            continue
        units = _vtu_array_metadata(mesh, resolved_association, name).get("units")
        if units:
            return units
    return None


def _paired_vtu_metadata(mesh, field: str, association: str) -> Mapping[str, Any]:
    for suffix in ("_real", "_re", "_imag", "_im"):
        name = f"{field}{suffix}"
        try:
            _, resolved_association = _select_vtu_data(mesh, name, association)
        except KeyError:
            continue
        metadata = _vtu_array_metadata(mesh, resolved_association, name)
        if metadata:
            return {
                key: value
                for key, value in metadata.items()
                if key in {"components", "units"}
            }
    return {}


def _apply_vtu_slice(mesh, slice_: str | Mapping[str, Any] | bool | None):
    if slice_ is None or slice_ is False:
        return mesh
    if slice_ is True:
        return mesh.slice(normal="z")
    if isinstance(slice_, str):
        return mesh.slice(normal=slice_)
    normal = slice_.get("normal", "z")
    origin = slice_.get("origin")
    return mesh.slice(normal=normal, origin=origin)


def _vtu_length_units(mesh: pv.DataSet) -> str:
    """Return the length units of the mesh coordinates (metres if unrecorded)."""

    coordinates = _vtu_metadata(mesh).get("coordinates") or {}
    return str(coordinates.get("units") or "m")


def _in_mesh_units(value: Any, units: str) -> np.ndarray:
    """Return coordinates as floats in ``units``; bare numbers are kept as is."""

    if hasattr(value, "to") and hasattr(value, "magnitude"):
        return np.asarray(value.to(units).magnitude, dtype=float)
    if isinstance(value, (list, tuple)) and any(hasattr(v, "to") for v in value):
        return np.array([_in_mesh_units(v, units) for v in value], dtype=float)
    return np.asarray(value, dtype=float)


_POINT_COLORS = ("red", "deepskyblue", "orange", "limegreen", "magenta")


def _add_vtu_overlays(
    plotter: pv.Plotter, data: Any, units: str, *, point_size: float | None = None
) -> None:
    """Overlay point sets or connected lines in mesh units or as Pint values."""

    groups = data if isinstance(data, Mapping) else {None: data}
    for index, (label, value) in enumerate(groups.items()):
        style = dict(value) if isinstance(value, Mapping) else {"coords": value}
        coords = _in_mesh_units(style.pop("coords"), units)
        coords = np.atleast_2d(coords)
        if coords.ndim != 2 or coords.shape[1] not in (2, 3):
            kind = "lines" if point_size is None else "points"
            raise ValueError(f"{kind} must be (n, 2) or (n, 3) coordinates")
        if coords.shape[1] == 2:
            coords = np.column_stack([coords, np.zeros(len(coords))])
        if label is not None:
            style.setdefault("label", str(label))
        if point_size is None:
            if len(coords) < 2:
                raise ValueError("Each line needs at least two points")
            style.setdefault("color", "black")
            style.setdefault("line_width", 2)
            plotter.add_mesh(_pyvista().lines_from_points(coords), **style)
        else:
            style.setdefault("color", _POINT_COLORS[index % len(_POINT_COLORS)])
            style.setdefault("point_size", point_size)
            style.setdefault("render_points_as_spheres", True)
            plotter.add_points(coords, **style)


def _set_vtu_view(plotter: pv.Plotter, view: str | None) -> None:
    if view is None:
        return
    normalized = view.lower()
    if normalized in {"x_depth", "x-depth", "depth", "xy_depth"}:
        plotter.view_vector((0, 0, -1), viewup=(0, -1, 0), render=False)
    elif normalized == "xy":
        plotter.view_xy(render=False)
    elif normalized in {"xy_negative", "-xy"}:
        plotter.view_xy(negative=True, render=False)
    else:
        raise ValueError("view must be 'x_depth', 'xy', 'xy_negative', or None")
    plotter.reset_camera()


def _scalar_bar_args(
    scalar_bar: bool | Mapping[str, Any],
    scalar_bar_args: Mapping[str, Any] | None,
    *,
    title: str,
) -> tuple[bool, dict[str, Any] | None]:
    if isinstance(scalar_bar, Mapping):
        args = {**_DEFAULT_SCALAR_BAR_ARGS, **scalar_bar, **(scalar_bar_args or {})}
        show_scalar_bar = True
    else:
        show_scalar_bar = bool(scalar_bar)
        args = {**_DEFAULT_SCALAR_BAR_ARGS, **(scalar_bar_args or {})}
    if not show_scalar_bar:
        return False, None
    args.setdefault("title", title)
    return True, args


def _vtu_box(mesh: pv.DataSet, bounds: Sequence[float]) -> tuple[float, ...]:
    """Return a six-value box from ``bounds`` in the mesh's coordinates."""

    values = tuple(
        float(value)
        for value in np.ravel(_in_mesh_units(bounds, _vtu_length_units(mesh)))
    )
    planar = np.ptp(np.asarray(mesh.points)[:, 2]) == 0 if mesh.n_points else True
    if len(values) == 4:
        if not planar:
            raise ValueError(
                "bounds=(xmin, xmax, zmin, zmax) applies to 2D outputs; give "
                "(xmin, xmax, ymin, ymax, zmin, zmax) for a 3D output"
            )
        z = float(mesh.bounds[4]) if mesh.n_points else 0.0
        values = (*values, z, z)
    elif len(values) != 6:
        raise ValueError("bounds must have 4 values (2D) or 6 values (3D)")
    pairs = [values[i : i + 2] for i in range(0, 6, 2)]
    checked = pairs if not planar else pairs[:2]
    if any(not np.isfinite(pair).all() or pair[0] >= pair[1] for pair in checked):
        raise ValueError(f"bounds must give increasing finite ranges, got {bounds}")
    return values


def _crop_to_box(mesh: pv.DataSet, box: Sequence[float]) -> pv.DataSet:
    """Keep the whole cells that reach into ``box``.

    Whole cells keep their element type, so higher-order cells still render
    with their curved geometry and ``show_edges`` still draws element edges.
    """

    span = max(float(np.ptp(np.asarray(mesh.points), axis=0).max()), 1.0)
    pad = 1e-9 * span
    padded = list(box)
    for axis in range(3):
        padded[2 * axis] -= pad
        padded[2 * axis + 1] += pad
    cropped = mesh.clip_box(padded, invert=False, crinkle=True)
    if cropped.n_cells == 0:
        raise ValueError(f"bounds {tuple(box)} contain no cells of the mesh")
    _attach_vtu_metadata(cropped, _vtu_metadata(mesh))
    return cropped


def _inside_box(points: np.ndarray, box: Sequence[float] | None) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    inside = np.ones(len(points), dtype=bool)
    if box is None:
        return inside
    for axis in range(3):
        low, high = box[2 * axis], box[2 * axis + 1]
        if low == high:
            continue
        inside &= (points[:, axis] >= low) & (points[:, axis] <= high)
    return inside


def _area_weighted_clim(
    mesh: pv.DataSet,
    scalar_name: str,
    percentile: float,
    box: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Colour limits at a percentile of |value|, each value weighted by area."""

    percentile = float(percentile)
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100]")
    data, association = _select_vtu_data(mesh, scalar_name, "auto")
    values = np.asarray(data[scalar_name], dtype=float)
    if values.ndim != 1:
        raise ValueError("colour limits need a scalar field; choose a component")

    sizes = mesh.compute_cell_sizes(
        length=True, area=True, volume=True, vertex_count=False
    )
    measure = (
        np.abs(np.asarray(sizes.cell_data["Length"]))
        + np.abs(np.asarray(sizes.cell_data["Area"]))
        + np.abs(np.asarray(sizes.cell_data["Volume"]))
    )
    if association == "point":
        grid = (
            mesh
            if isinstance(mesh, _pyvista().UnstructuredGrid)
            else mesh.cast_to_unstructured_grid()
        )
        counts = np.diff(np.asarray(grid.offset))
        share = np.repeat(measure / np.maximum(counts, 1), counts)
        weights = np.zeros(grid.n_points)
        np.add.at(weights, np.asarray(grid.cell_connectivity), share)
        positions = np.asarray(mesh.points)
    else:
        weights = measure
        positions = np.asarray(mesh.cell_centers().points)

    keep = np.isfinite(values) & (weights > 0) & _inside_box(positions, box)
    if not keep.any():
        raise ValueError(f"no values of '{scalar_name}' to set colour limits from")
    values, weights = values[keep], weights[keep]
    low, high = float(values.min()), float(values.max())
    magnitude = np.abs(values)
    order = np.argsort(magnitude)
    covered = np.cumsum(weights[order])
    index = min(
        int(np.searchsorted(covered, percentile / 100.0 * covered[-1])), len(order) - 1
    )
    limit = float(magnitude[order][index])
    if low < 0.0 < high:
        return -limit, limit
    if low >= 0.0:
        return low, max(limit, low)
    return min(-limit, high), high


def vtu_clim(
    vtu: Any,
    field: str | None = None,
    *,
    percentile: float = 98.0,
    component: str | int | None = None,
    part: str = "real",
    source: int | str | None = None,
    association: str = "auto",
    bounds: Sequence[Any] | None = None,
) -> tuple[float, float]:
    """Colour limits that clip a field at a percentile of its size, by area.

    Use this to put several plots on one colour scale: compute the limits once
    and pass them to each ``plot_vtu(..., clim=...)``. For a single plot,
    ``plot_vtu(..., clim_percentile=98)`` does the same in one step.

    Every value counts in proportion to the area it covers (the volume in 3D,
    the length on line outputs), not once per mesh point. Solver meshes put
    many small cells near sources, receivers and interfaces, where the field
    is often strongest, so a plain percentile over points is set by those few
    small cells. With ``percentile=98`` about 2 % of the picture is drawn in the
    end colours, however the mesh is graded.

    A field that takes both signs gets symmetric limits ``(-p, p)``, where
    ``p`` is the percentile of the absolute value. A field that is never
    negative gets ``(minimum, p)``; one that is never positive, ``(-p,
    maximum)``.

    Args:
        vtu: VTK output file or mesh object: the ``.vtu``/``.pvtu`` meshes
            of domain, surface and line outputs, or the ``.vtr``/``.pvtr``
            grids of ``VtkOutput.grid``. 2D grids are shown in the same
            x-depth view as 2D meshes, whichever plane the file uses.
        field, component, part, source, association: Select the plotted
            values, as in :func:`plot_vtu`.
        percentile: Percentile of the absolute value, between 0 and 100.
        bounds: Optional window, as in :func:`plot_vtu`; only values inside
            it count.

    Returns:
        ``(low, high)`` colour limits.
    """

    mesh = _x_depth_copy(_as_vtu_mesh(vtu))
    fields = _vtu_field_names(mesh, association)
    if not fields:
        raise ValueError("VTU file does not contain point or cell data arrays")
    scalar_name, _ = _resolve_vtu_scalar(
        mesh,
        field or fields[0],
        association=association,
        component=component,
        part=part,
        source=source,
        label=None,
        units=None,
    )
    box = None
    if bounds is not None:
        box = _vtu_box(mesh, bounds)
        mesh = _crop_to_box(mesh, box)
    return _area_weighted_clim(mesh, scalar_name, percentile, box)


# Linear pieces per curved cell edge when drawing higher-order cells: 2**3.
_NONLINEAR_SUBDIVISION = 3


def _tessellated(mesh: pv.DataSet) -> pv.DataSet:
    """Return the drawn surface of ``mesh``, curved cells split finely.

    VTK draws a quadratic cell edge as two straight pieces by default. Where a
    large cell meets two smaller ones (a hanging node), its two chords and
    their four chords cut the curve differently and leave thin slivers of
    background along the shared edge. Eight pieces per edge make the chord
    error 16 times smaller, below a pixel at ordinary sizes.
    """

    vtk = import_module("vtkmodules.vtkCommonDataModel")

    types = getattr(mesh, "celltypes", None)
    if types is None or not len(types):
        return mesh
    if all(vtk.vtkCellTypes.IsLinear(int(kind)) for kind in np.unique(types)):
        return mesh
    return mesh.extract_surface(nonlinear_subdivision=_NONLINEAR_SUBDIVISION)


def _clip_actors_to_box(actors, box: Sequence[float], scale: Sequence[float]) -> None:
    """Cut the drawing at the faces of ``box`` without changing the data.

    The cropped mesh keeps whole cells, and those reach past the window; the
    clipping planes trim what is drawn to the window itself.
    """

    vtk = import_module("vtkmodules.vtkCommonDataModel")

    for actor in actors:
        mapper = actor.GetMapper()
        for axis in range(3):
            low, high = box[2 * axis], box[2 * axis + 1]
            if low == high:
                continue
            for value, sign in ((low, 1.0), (high, -1.0)):
                plane = vtk.vtkPlane()
                origin = [0.0, 0.0, 0.0]
                origin[axis] = value * scale[axis]
                normal = [0.0, 0.0, 0.0]
                normal[axis] = sign
                plane.SetOrigin(origin)
                plane.SetNormal(normal)
                mapper.AddClippingPlane(plane)


def _frame_box(
    plotter: pv.Plotter,
    box: Sequence[float],
    *,
    exaggeration: float,
    scalar_bar_args: Mapping[str, Any] | None,
    title: str | None,
) -> None:
    """Frame a planar box clear of the panel title and colour bar."""

    camera = plotter.camera
    plotter.enable_parallel_projection()
    corners = np.array([[x, y, box[4]] for x in box[:2] for y in box[2:4]], dtype=float)
    corners[:, 1] *= exaggeration
    center = corners.mean(axis=0)
    plotter.reset_camera(
        bounds=[*box[:2], box[2] * exaggeration, box[3] * exaggeration, box[4], box[5]]
    )
    up = np.asarray(camera.GetViewUp(), dtype=float)
    direction = np.asarray(camera.GetDirectionOfProjection(), dtype=float)
    right = np.cross(direction, up)
    width = float(np.ptp(corners @ right))
    height = float(np.ptp(corners @ up))

    viewport = plotter.renderer.GetViewport()
    window = plotter.window_size
    panel_height = max((viewport[3] - viewport[1]) * window[1], 1)
    aspect = ((viewport[2] - viewport[0]) * window[0]) / panel_height
    # PyVista draws the title in screen pixels regardless of the panel height.
    top = min(0.25, 28 / panel_height) if title else 0.0
    reserve_x = reserve_y = 0.0
    if scalar_bar_args is not None:
        if scalar_bar_args.get("vertical"):
            reserve_x = min(
                0.5, max(0.0, 1.0 - float(scalar_bar_args.get("position_x", 0.9)))
            )
        else:
            bar_top = float(scalar_bar_args.get("position_y", 0.0)) + float(
                scalar_bar_args.get("height", 0.0)
            )
            if bar_top < 0.5:
                reserve_y = min(0.5, bar_top + 0.07)  # room for the title above the bar
    margin = 1.06
    scale = (
        0.5
        * margin
        * max(height / (1.0 - reserve_y - top), width / (aspect * (1.0 - reserve_x)))
    )
    focal = center + (top - reserve_y) * scale * up + reserve_x * scale * aspect * right
    position = focal - direction * np.linalg.norm(
        np.asarray(camera.position) - np.asarray(camera.focal_point)
    )
    camera.focal_point = tuple(focal)
    camera.position = tuple(position)
    camera.parallel_scale = scale


def plot_vtu(
    vtu,
    field: str | None = None,
    *,
    component: str | int | None = None,
    part: str = "real",
    source: int | str | None = None,
    association: str = "auto",
    label: str | None = None,
    units: str | Mapping[str, str] | None = None,
    slice: str | Mapping[str, Any] | bool | None = None,
    cmap: str = "RdBu_r",
    clim: tuple[float, float] | None = None,
    clim_percentile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    bounds: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
    ncols: int | None = None,
    vertical_exaggeration: float | None = None,
    show_edges: bool = False,
    edge_color: str = "black",
    edge_width: float = 1.0,
    edge_kwargs: Mapping[str, Any] | None = None,
    scalar_bar: bool | Mapping[str, Any] = True,
    background: str = "white",
    view: str | None = "x_depth",
    zoom: float | None = None,
    window_size: tuple[int, int] | None = None,
    screenshot: str | Path | None = None,
    show: bool = True,
    plotter=None,
    return_mesh: bool = False,
    lines: Any = None,
    points: Any = None,
    point_size: float = 10.0,
    title: str | None = None,
    **add_mesh_kwargs: Any,
):
    """Plot a scalar field from a solver VTK output file.

    Args:
        vtu: Path to a VTK output file (``.vtu``, ``.pvtu``, ``.vtr``,
            ``.pvtr``) or a PyVista dataset. 2D grids are shown in the same
            x-depth view as 2D meshes, whichever plane the file uses.
            Pass a mapping from panel titles to files or datasets to compare meshes.
        field: VTU data array to plot. If omitted, the first available field is
            used.
        component: Optional component for vector/tensor fields. Integers use
            zero-based component indices. String names use VTU component
            metadata when present and otherwise support FrequenSolve component
            names such as ``"x"``, ``"z"``, ``"xx"``, ``"xz"``, ``"rr"``,
            ``"rz"``, and ``"tt"``.
        part: One of ``"real"``, ``"imag"``, or ``"abs"``. The solver suffix
            aliases ``"re"``, ``"im"``, and ``"mag"`` are accepted.
        source: Optional one-based source number for solver outputs named like
            ``strain_1_im`` or ``pressure_2_re``. When supplied,
            ``field="strain", source=1, part="im"`` resolves to
            ``strain_1_im``.
        association: Data association to search: ``"auto"``, ``"point"``, or
            ``"cell"``.
        label: Optional display name for the field. Part and units are appended.
        units: Optional unit label, or a mapping from raw/base field name to
            unit label. If omitted, FrequenSolve uses unit metadata from the VTU
            header.
        slice: Optional slice specification passed through to PyVista before
            plotting.
        cmap: Matplotlib/PyVista colormap name.
        clim: Explicit color limits.
        clim_percentile: Set the color limits from a percentile of the plotted
            values instead, for example ``98``: about 2 % of the picture is
            then drawn in the end colours, so a strong source does not wash
            out the rest. Values count by the area they cover, not once per
            mesh point, so the small cells of a graded mesh do not dominate.
            Signed fields get symmetric limits. Only the plotted component,
            part and window count. See :func:`vtu_clim` to share one scale
            between several plots.
        vmin: Lower color limit when ``clim`` is not provided.
        vmax: Upper color limit when ``clim`` is not provided.
        bounds: Show only a rectangular window, ``(xmin, xmax, zmin, zmax)``
            for 2D outputs (``z`` is depth, the second VTU coordinate) or
            ``(xmin, xmax, ymin, ymax, zmin, zmax)`` for 3D outputs, in the
            mesh's coordinate units (the ``fs_units`` the file records, metres
            if none); Pint quantities are converted to them. Cells that reach into
            the window are kept whole, and 2D views are framed on the window
            with a parallel projection, leaving room for the colour bar.
            With one mesh, pass a mapping from titles to windows to compare views.
        ncols: Columns for titled panels, which default to one row. Panels
            create their own plotter and use the mapping keys as titles.
        vertical_exaggeration: Stretch the depth axis by this factor (the
            second coordinate of 2D outputs, ``z`` in 3D) for display.
        show_edges: If true, overlay edges from ``extract_all_edges()`` on the
            scalar plot. This is useful for inspecting higher-order quad/hex
            topology without relying on VTK/PyVista's rendered surface edges.
            Line-only interfaces remain scalar-colored when there are no
            additional edges to overlay.
        edge_color: Color used when ``show_edges=True``.
        edge_width: Line width used when ``show_edges=True``.
        edge_kwargs: Extra ``plotter.add_mesh`` keyword arguments for the
            edge overlay only, for example ``{"opacity": 0.5}``.
        scalar_bar: Whether to show a scalar bar, or scalar-bar keyword
            arguments.
        background: Plotter background color.
        view: Camera view. The default ``"x_depth"`` orients +x to the right and
            +y/depth downward for 2D x-depth solver outputs.
        zoom: Optional camera zoom factor applied after the view is reset.
            Values greater than 1 fill more of the screenshot/window.
        window_size: Optional PyVista window size.
        screenshot: Optional output path for a screenshot.
        show: Whether to display the PyVista window.
        plotter: Existing PyVista plotter to draw into, for example one
            subplot of a multi-panel figure. ``plot_vtu`` draws into its
            active renderer and never closes it.
        return_mesh: Whether to return ``(plotter, mesh)``. For panels, ``mesh`` is a
            mapping from panel titles to displayed meshes.
        lines: Connected points to draw over each panel, in the same format as
            ``points``. Line styles accept ``color`` and ``line_width``.
        points: Points to overlay, such as sources and receivers: an
            ``(n, 2)``/``(n, 3)`` array, or a mapping from label to array (or
            to ``{"coords": array, **add_points_kwargs}``). 2D points are
            ``(x, depth)``. Bare numbers are in the mesh's coordinate units, as
            for ``bounds``; Pint quantities are converted to them.
        point_size: Default size of overlaid points.
        title: Optional panel title drawn at the top edge.
        **add_mesh_kwargs: Extra keyword arguments forwarded to
            ``plotter.add_mesh`` for the field; the edge overlay takes
            ``edge_color``, ``edge_width`` and ``edge_kwargs`` instead.

    Returns:
        ``None`` after showing the plot. When ``return_mesh=True``, returns
        ``(plotter, mesh)`` so callers can continue customizing or inspecting
        the plot. ``show=False`` without ``return_mesh`` or ``screenshot``
        returns the open plotter it made, to add to and show later; a
        ``plotter=`` passed in is left open and ``None`` is returned.
    """

    pyvista = _pyvista()
    items: list[tuple[str, Any, Sequence[Any] | None]] | None = None
    if isinstance(bounds, Mapping):
        if isinstance(vtu, Mapping):
            raise ValueError("Supply a mapping for either vtu or bounds, not both")
        common = _as_vtu_mesh(vtu)
        items = [(name, common, box) for name, box in bounds.items()]
    elif isinstance(vtu, Mapping):
        items = [(name, mesh, bounds) for name, mesh in vtu.items()]
    if items is not None and (title is not None or plotter is not None):
        raise ValueError("Titled panels supply their own titles and plotter")

    owns_plotter = plotter is None
    bar_options = add_mesh_kwargs.pop("scalar_bar_args", None)

    def draw(
        vtu: Any,
        bounds: Sequence[Any] | None,
        title: str | None,
        field: str | None,
        clim: tuple[float, float] | None,
    ) -> pv.DataSet:
        mesh = _x_depth_copy(_as_vtu_mesh(vtu))

        fields = _vtu_field_names(mesh, association)
        if not fields:
            raise ValueError("VTU file does not contain point or cell data arrays")
        field = field or fields[0]
        scalar_name, _ = _resolve_vtu_scalar(
            mesh,
            field,
            association=association,
            component=component,
            part=part,
            source=source,
            label=label,
            units=units,
        )
        display_mesh = _apply_vtu_slice(mesh, slice)
        box = None
        if bounds is not None:
            box = _vtu_box(display_mesh, bounds)
            display_mesh = _crop_to_box(display_mesh, box)
        if clim_percentile is not None:
            if clim is not None or vmin is not None or vmax is not None:
                raise ValueError(
                    "clim_percentile cannot be combined with clim, vmin or vmax"
                )
            clim = _area_weighted_clim(display_mesh, scalar_name, clim_percentile, box)
        if clim is None and (vmin is not None or vmax is not None):
            scalar_data, _ = _select_vtu_data(display_mesh, scalar_name, "auto")
            scalar_values = np.asarray(scalar_data[scalar_name])
            clim = (
                float(np.nanmin(scalar_values)) if vmin is None else float(vmin),
                float(np.nanmax(scalar_values)) if vmax is None else float(vmax),
            )

        show_scalar_bar, scalar_bar_args = _scalar_bar_args(
            scalar_bar,
            bar_options,
            title=scalar_name,
        )

        mesh_kwargs = {
            "scalars": scalar_name,
            "cmap": cmap,
            "clim": clim,
            "show_scalar_bar": show_scalar_bar,
            **add_mesh_kwargs,
        }
        if show_scalar_bar and scalar_bar_args is not None:
            # PyVista merges bars with the same title, including across renderers.
            mesh_kwargs["scalar_bar_args"] = (
                dict(scalar_bar_args, title=title)
                if items is not None
                else scalar_bar_args
            )

        plotter.set_background(background)
        actors = [plotter.add_mesh(_tessellated(display_mesh), **mesh_kwargs)]
        if items is not None and show_scalar_bar and scalar_bar_args is not None:
            plotter.scalar_bars[title].SetTitle(scalar_bar_args["title"])
        _set_vtu_view(plotter, view)

        if show_edges:
            edge_mesh = display_mesh.extract_all_edges()
            # VTK extracts no additional edges from valid 1D interface cells.
            if edge_mesh.n_points and edge_mesh.n_cells:
                overlay_kwargs = {
                    "color": edge_color,
                    "line_width": edge_width,
                    **dict(edge_kwargs or {}),
                }
                actors.append(plotter.add_mesh(edge_mesh, **overlay_kwargs))

        exaggeration = 1.0
        if vertical_exaggeration is not None:
            exaggeration = float(vertical_exaggeration)
            if not exaggeration > 0.0:
                raise ValueError("vertical_exaggeration must be positive")
            planar = np.ptp(np.asarray(display_mesh.points)[:, 2]) == 0
            plotter.set_scale(**{"yscale" if planar else "zscale": exaggeration})
        if box is not None:
            planar = box[4] == box[5]
            scale = (1.0, exaggeration, 1.0) if planar else (1.0, 1.0, exaggeration)
            _clip_actors_to_box(actors, box, scale)
            if planar:
                _frame_box(
                    plotter,
                    box,
                    exaggeration=exaggeration,
                    scalar_bar_args=scalar_bar_args if show_scalar_bar else None,
                    title=title,
                )
            else:
                scaled = list(box)
                scaled[4:] = [box[4] * exaggeration, box[5] * exaggeration]
                plotter.reset_camera(bounds=scaled)

        if lines is not None:
            _add_vtu_overlays(plotter, lines, _vtu_length_units(mesh))
        if points is not None:
            _add_vtu_overlays(
                plotter, points, _vtu_length_units(mesh), point_size=point_size
            )
        if title is not None:
            title_actor = plotter.add_text(
                str(title), position="upper_edge", font_size=10, color="black"
            )
            title_actor.prop.background_color = "white"
            title_actor.prop.background_opacity = 0.85

        if zoom is not None:
            if zoom <= 0:
                raise ValueError("zoom must be positive")
            plotter.camera.zoom(float(zoom))

        return display_mesh

    if items is not None:
        rows, cols = panel_shape(len(items), ncols)
        plotter = pyvista.Plotter(
            shape=(rows, cols),
            border=False,
            notebook=True,
            window_size=window_size or (600 * cols, 375 * rows),
        )
    else:
        if ncols is not None:
            raise ValueError("ncols requires a mapping of meshes or bounds")
        if owns_plotter:
            plotter = pyvista.Plotter(window_size=window_size, notebook=True)

    try:
        if items is not None:
            display_mesh = {}
            for i, (name, data, box) in enumerate(items):
                plotter.subplot(*divmod(i, cols))
                display_mesh[name] = draw(data, box, str(name), field, clim)
        else:
            assert not isinstance(bounds, Mapping)
            display_mesh = draw(vtu, bounds, title, field, clim)
    except Exception:
        if owns_plotter:
            plotter.close()
        raise

    if screenshot is not None:
        plotter.screenshot(str(screenshot))
    if show:
        plotter.show()
    elif owns_plotter and screenshot is None and not return_mesh:
        return plotter  # the caller adds to it and shows it
    if return_mesh:
        return plotter, display_mesh
    if owns_plotter:
        # A plotter the caller passed in stays open for further drawing.
        plotter.close()
    return


def plot_vtu_slice(
    vtu,
    field: str | None = None,
    *,
    normal: str = "z",
    origin: Sequence[float] | None = None,
    **kwargs: Any,
):
    """Plot a planar slice through a solver ``.vtu`` file.

    Args:
        vtu: VTK output file or mesh object: the ``.vtu``/``.pvtu`` meshes
            of domain, surface and line outputs, or the ``.vtr``/``.pvtr``
            grids of ``VtkOutput.grid``. 2D grids are shown in the same
            x-depth view as 2D meshes, whichever plane the file uses.
        field: Optional field name to color by.
        normal: Slice normal axis/name.
        origin: Optional slice origin.
        **kwargs: Additional ``plot_vtu`` keyword arguments.

    Returns:
        The value returned by ``plot_vtu``.
    """

    slice_spec: dict[str, Any] = {"normal": normal}
    if origin is not None:
        slice_spec["origin"] = origin
    return plot_vtu(vtu, field, slice=slice_spec, **kwargs)
