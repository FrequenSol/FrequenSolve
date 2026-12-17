"""Job-preflight protection for material grids and borrowed extension bases."""

import pytest

from frequensolve import imaging as im
from tests.imaging_fakes import FakeImagingSite, layered_simulation


def problem(tmp_path, degree):
    sim = layered_simulation(tmp_path / "project")
    sim.save()
    space = im.ControlSpace(
        vp=im.GridParameters("vp", "sediment", shape=(6, 5), degree=degree),
        rho=im.DepthProfile("rho", "sediment", count=4),
    )
    return im.ImagingProblem(
        sim,
        controls=space,
        observed={"surface": tmp_path / "observed.h5"},
        frequencies=[4.0],
        site=FakeImagingSite(seed=10),
        name="guard",
    )


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("kind", ["space", "time", "fwi"])
def test_grid_blocked_before_job_save(tmp_path, degree, kind):
    p = problem(tmp_path, degree)
    if kind == "fwi":
        job = p._linearize_job(p.space, None, gradient=True)
    else:
        field = (
            im.HalfOffsets("vp", [[0, 0], [5, -5]], units="m")
            if kind == "space"
            else im.HalfLags("vp", count=3, origin=-5, spacing=5, units="ms")
        )
        job = p.extend(im.Extension([field], damping=1.0))._linearize_job(None)
        job.active = ["model.rho"]
    with pytest.raises(
        ValueError, match="GridParameters are disabled.*Cartesian RTM.*MeshParameters"
    ):
        job.save()
    assert "GridParameters are disabled" in str(job.validate())


def test_inactive_grid_does_not_block_other_properties(tmp_path):
    p = problem(tmp_path, 1).restrict(active=["rho"])
    job = p._linearize_job(p.space, None, gradient=True)
    job._check_inversion_controls()
    job.save()


@pytest.mark.parametrize("active", [None, ["vp"], ["rho"]])
def test_native_gradient_applies_only_to_selected_controls(tmp_path, active):
    p = problem(tmp_path, 1)
    job = im.ControlGradientJob(
        "native",
        p.simulation,
        [4.0],
        kind="rtm",
        gradient=tmp_path / "gradient.h5",
        observed={"surface": tmp_path / "observed.h5"},
        active=active,
    )
    if active == ["rho"]:
        job._check_inversion_controls()
    else:
        with pytest.raises(ValueError, match="GridParameters are disabled"):
            job.save()
