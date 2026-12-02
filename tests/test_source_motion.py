"""Trajectory authoring and transient contract validation."""

import numpy as np
import pytest
import frequensolve as fs


def moving_job(tmp_path, *, kind="dipole", physics="acoustic", **kwargs):
    project = fs.Project(name="motion", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics=physics, dimension=2)
    sim.model.attenuation_model = "none"
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    sim.acquisition.source_geometry = fs.SourceGeometry(
        kind=kind,
        sources=[
            fs.PointSource(
                coordinates=[0.5, 0.5],
                direction=(
                    [1, 0]
                    if kind in {"dipole", "vector"}
                    else [1, -0.3, 0.2]
                    if kind == "tensor"
                    else [1]
                ),
            )
        ],
    )
    return fs.TransientJob(
        "moving",
        sim,
        time=fs.TimeIntegration(0, 1, 0.1),
        source=fs.TimeFunction.ricker(10, delay=0.3),
        point_source="dirac",
        source_motion=fs.SourceMotion([0, 1], [[500, 500], [700, 500]], **kwargs),
    )


def test_motion_roundtrip(tmp_path):
    job = moving_job(tmp_path, directions=[[3, 0], [0, 2]])
    payload = job._time_payload()["source_motion"]
    assert payload["directions"] == [[1, 0], [0, 1]]
    assert fs.SourceMotion.from_fs(payload).to_fs() == payload
    job.save()
    restored = fs.TransientJob.from_fs(job.to_fs(), base_path=job.job_file.parent)
    assert restored.source_motion.to_fs() == payload


@pytest.mark.parametrize(
    "times,positions,directions",
    [
        ([0], [[0, 0]], None),
        ([1, 0], [[0, 0], [1, 1]], None),
        ([0, 0], [[0, 0], [1, 1]], None),
        ([0, np.nan], [[0, 0], [1, 1]], None),
        ([0, 1], [[0, 0], [np.inf, 0]], None),
        ([0, 1], [[0], [1]], None),
        ([0, 1], [[0, 0], [1, 1]], [[0, 0], [1, 0]]),
        ([0, 1], [[0, 0], [1, 1]], [[1, 0], [-1, 0]]),
    ],
)
def test_invalid_motion(times, positions, directions):
    with pytest.raises(ValueError):
        fs.SourceMotion(times, positions, directions=directions)


def test_motion_owns_samples():
    positions = np.zeros((2, 2))
    motion = fs.SourceMotion([0, 1], positions)
    positions[0, 0] = 10
    assert motion.positions[0, 0] == 0
    with pytest.raises(ValueError):
        motion.positions[0, 0] = 1


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda j: setattr(j.simulation, "physics", "thermal"), "Cartesian acoustic"),
        (
            lambda j: setattr(
                j, "source_motion", fs.SourceMotion([0.1, 1], [[0, 0], [1, 1]])
            ),
            "cover",
        ),
        (
            lambda j: setattr(
                j, "source_motion", fs.SourceMotion([0, 1], [[0, 0, 0], [1, 1, 1]])
            ),
            "dimension",
        ),
    ],
)
def test_job_motion_boundary(tmp_path, change, match):
    job = moving_job(tmp_path)
    change(job)
    with pytest.raises(ValueError, match=match):
        job.validate_outputs()


def test_scalar_orientation_rejected(tmp_path):
    with pytest.raises(ValueError, match="dipole"):
        moving_job(tmp_path, kind="pressure_monopole", directions=[[1, 0], [0, 1]])


def test_static_payload_unchanged(tmp_path):
    job = moving_job(tmp_path)
    job.source_motion = None
    assert "source_motion" not in job._time_payload()


def test_motion_contract(tmp_path):
    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator

    path = (
        Path(__file__).parent
        / "contracts/sauce-time-domain-1/contracts/inputs/fs-time-domain-1/schema.json"
    )
    schema = json.loads(path.read_text())["properties"]["source_motion"]
    Draft202012Validator(schema).validate(
        moving_job(tmp_path)._time_payload()["source_motion"]
    )


@pytest.mark.parametrize("policy", ["auto", "gaussian", "dirac"])
def test_motion_spatial_policy(tmp_path, policy):
    job = moving_job(tmp_path)
    job.point_source = policy
    job.validate_outputs()
    assert job._time_payload()["source_motion"] == job.source_motion.to_fs()


def test_motion_gaussian_support(tmp_path):
    job = moving_job(tmp_path)
    source = job.simulation.acquisition.source_geometry.sources[0]
    source.support = fs.GaussianSupport(sigma=fs.ureg.Quantity(25, "m"))
    job.validate_outputs()
    source.support = fs.GaussianSupport(sigma=fs.ureg.Quantity(25, "m"), surface="top")
    with pytest.raises(ValueError, match="volume Gaussian"):
        job.validate_outputs()


@pytest.mark.parametrize("physics", ["elastic", "poroelastic"])
@pytest.mark.parametrize(
    "kind", ["vector", "scalar", "isotropic_moment", "monopole", "tensor"]
)
def test_solid_motion_roundtrip(tmp_path, physics, kind):
    options = {"directions": [[1, 0], [0, 1]]} if kind == "vector" else {}
    job = moving_job(tmp_path, physics=physics, kind=kind, **options)
    job.save()
    restored = fs.TransientJob.from_fs(job.to_fs(), base_path=job.job_file.parent)
    assert restored.source_motion.to_fs() == job.source_motion.to_fs()


@pytest.mark.parametrize(
    "physics,kind",
    [
        ("elastic", "dipole"),
        ("poroelastic", "dipole"),
        ("poroelastic", "pressure_monopole"),
    ],
)
def test_unsupported_solid_mechanism(tmp_path, physics, kind):
    with pytest.raises(ValueError, match=f"{physics} source motion supports"):
        moving_job(tmp_path, physics=physics, kind=kind)


def test_moment_direction_rejected(tmp_path):
    with pytest.raises(ValueError, match="dipole or vector"):
        moving_job(
            tmp_path, physics="elastic", kind="tensor", directions=[[1, 0], [0, 1]]
        )


@pytest.mark.parametrize("restriction", ["pml", "attenuation", "axisymmetric"])
def test_poroelastic_transient_restrictions(tmp_path, restriction):
    job = moving_job(tmp_path, physics="poroelastic", kind="vector")
    if restriction == "axisymmetric":
        job.simulation.axisymmetric = True
        with pytest.raises(ValueError, match="Source motion requires Cartesian"):
            job.validate_outputs()
        return
    job.source_motion = None
    if restriction == "pml":
        job.simulation += fs.BoundaryCondition(
            boundaries=["x_min"], conditions="pml:fixed"
        )
        message = "poroelastic PML"
    else:
        job.simulation.model.attenuation_model = "gsls"
        job.simulation.model._attenuation_extra = {
            "frequency_min": 1,
            "frequency_max": 10,
        }
        message = "poroelastic frame attenuation"
    with pytest.raises(ValueError, match=message):
        job.validate_outputs()


@pytest.mark.parametrize("physics", ["elastic", "poroelastic"])
def test_rotating_named_moment_roundtrip(tmp_path, physics):
    job = moving_job(tmp_path, physics=physics, kind="scalar")
    point = job.simulation.acquisition.source_geometry.sources[0]
    point.direction = None
    point.mechanism = {"type": "double_couple", "strike": 20, "dip": 45, "rake": 90}
    job.source_motion = fs.SourceMotion(
        [0, 1],
        [[500, 500], [700, 500]],
        rotation_angles=[0, 2 * np.pi],
        quadrature_dt=0.002,
    )
    job.save()
    restored = fs.TransientJob.from_fs(job.to_fs(), base_path=job.job_file.parent)
    assert restored.source_motion.to_fs() == job.source_motion.to_fs()
    assert restored.source_motion.rotation_angles[-1] == 2 * np.pi
