"""Native strain-rate receiver names survive export and reload."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

import frequensolve as fs


@pytest.mark.parametrize("prefix", ["", "elastic:"])
@pytest.mark.parametrize("suffix", ["", "_all", "_xx", "_zz", "_xz", "_rr"])
@pytest.mark.parametrize("spelling", ["strain_rate", "strain-rate"])
def test_strain_rate_export_and_roundtrip(prefix, suffix, spelling):
    field = prefix + "strain_rate" + suffix
    component = fs.ReceiverComponent(name="rate", field=prefix + spelling + suffix)
    payload = component.to_fs()
    assert payload == {
        "name": "rate",
        "field": field,
    }
    restored = fs.ReceiverComponent.from_fs(payload)
    assert restored.field == field
    assert restored.to_fs() == payload


@pytest.mark.parametrize("power", [-2, -1, 1, 2])
def test_receiver_time_derivative_survives_device_reload(power):
    node = fs.ReceiverNode(name="hydrophone")
    node.add_component(name="signal", field="pressure", time_derivative=power)
    payload = node.to_fs()

    restored = fs.ReceiverNode.from_fs(payload)

    assert payload["components"][0]["time_derivative"] == power
    assert restored.to_fs() == payload


def test_typed_receiver_time_derivative_exports_measurement_units():
    from frequensolve.physics import acoustic

    pressure = acoustic(dimension=2).fields.pressure
    component = fs.ReceiverComponent(
        name="rate", field=pressure, units="Pa/s", time_derivative=1
    )

    payload = component.to_fs()

    assert payload["units"] == "Pa/s"
    assert payload["time_derivative"] == 1
    assert fs.ReceiverComponent.from_fs(payload).to_fs() == payload


def test_legacy_sdk_strain_rate_payload_migrates_without_double_derivative():
    restored = fs.ReceiverComponent.from_fs(
        {"name": "rate", "field": "strain", "time_derivative": 1, "units": "1/s"}
    )
    assert restored.to_fs() == {"name": "rate", "field": "strain_rate", "units": "1/s"}


@pytest.mark.parametrize(
    "field", ["strain", "elastic:strain_xx", "p_strain_rate", "s_strain_rate"]
)
def test_other_receiver_fields_preserve_their_semantics(field):
    component = fs.ReceiverComponent(name="measurement", field=field)
    assert component.to_fs() == {"name": "measurement", "field": field}


def test_strain_rate_preserves_component_options():
    component = fs.ReceiverComponent(
        name="rate",
        field="strain_rate",
        units="1/ms",
        direction=[1.0, 0.0],
        weight=2.0,
    )
    payload = component.to_fs()
    assert payload["units"] == "1/ms"
    assert "direction" in payload
    assert "weight" in payload
    assert fs.ReceiverComponent.from_fs(payload).to_fs() == payload


def test_fiber_strain_and_rate_share_geometry_and_validate_with_sauce():
    fiber = fs.ReceiverFiber(
        gauge_length=23.93 * fs.ureg.m,
        points_per_gauge=129,
        coordinate_mode="gauge_centers",
    )
    fiber.add_component(name="strain", field="strain")
    fiber.add_component(name="rate", field="strain_rate")
    payload = fiber.to_fs()
    assert "direction" not in payload["components"][1]
    assert payload["points_per_gauge"] == 129
    assert fs.ReceiverFiber.from_fs(payload).to_fs() == payload

    root = Path(__file__).parent / "contracts/sauce-f533e6f/trunk/contracts"
    registry = Registry()
    for file in root.rglob("*.json"):
        schema = json.loads(file.read_text())
        if "$id" in schema:
            registry = registry.with_resource(
                schema["$id"], Resource.from_contents(schema)
            )
    schema = json.loads((root / "inputs/fs-acquisition-1/schema.json").read_text())
    validator = Draft202012Validator(
        {"$ref": schema["$id"] + "#/$defs/receiverComponent"}, registry=registry
    )
    for component in payload["components"]:
        validator.validate(component)


@pytest.mark.parametrize("transient", [True, False])
@pytest.mark.parametrize(
    "physics, field, supported",
    [
        ("elastic", "strain_rate", True),
        ("elastic", "strain-rate_xz", True),
        ("coupled", "strain_rate", True),
        ("poroelastic", "strain_rate", True),
        ("coupled_aep", "strain_rate", True),
        ("anisotropic_acoustic", "normal_stress", True),
        ("acoustic", "strain_rate", False),
    ],
)
def test_receiver_fields_validate_where_sauce_samples_them(
    tmp_path, transient, physics, field, supported
):
    project = fs.Project(name="p", path=tmp_path)
    sim = project.new_simulation(name="s", physics=physics, dimension=2)
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[0.5, 0.5]])
    node = fs.ReceiverNode()
    node.add_component(name="c", field=field, direction=[1.0, 0.0])
    acquisition.add_receiver_group(name="r", device=node, coords=[[0.4, 0.4]])
    sim += acquisition
    if transient:
        sim.discretization = fs.Discretization(method="Galerkin")
        sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
        job = fs.TransientJob(
            "t",
            sim,
            time=fs.TimeIntegration(0, 1, 0.1),
            source=fs.TimeFunction.ricker(10),
        )
    else:
        job = fs.FrequencyDomainJob("f", sim, [10.0])

    codes = {issue.code for issue in job.validate().errors}
    assert ("field.unsupported" not in codes) == supported
