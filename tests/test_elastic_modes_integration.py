# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Check independent plane-interface predictions against a broadband two-way migration."""

import numpy as np
import pytest

import frequensolve as fs
from frequensolve import imaging as im
from tests.native_solver_fixture import native_candidate_solver
from tests.test_imaging_integration import _executable

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]


@pytest.fixture(autouse=True)
def _identified_solver():
    with native_candidate_solver(_executable()):
        yield


def zoep(
    theta, upper=(1900.0, 950.0, 1800.0), lower=(2250.0, 1180.0, 2000.0), incoming=0
):
    """Match both velocity and both traction components at an isotropic solid interface."""
    p = np.sin(np.deg2rad(theta)) / upper[incoming]

    def wave(medium, mode, sense):
        cp, cs, rho = medium
        mu = rho * cs**2
        lam = rho * cp**2 - 2 * mu
        speed = medium[mode]
        n = np.array([p * speed, sense * np.lib.scimath.sqrt(1 - (p * speed) ** 2)])
        v = n if mode == 0 else np.array([n[1], -n[0]])
        strain = -(np.outer(n, v) + np.outer(v, n)) / (2 * speed)
        stress = 2 * mu * strain + lam * np.trace(strain) * np.eye(2)
        return np.r_[v, stress[:, 1]], stress, strain

    src, stress, _ = wave(upper, incoming, 1)
    refl = [wave(upper, i, -1) for i in [0, 1]]
    cols = [t[0] for t in refl] + [-wave(lower, i, 1)[0] for i in [0, 1]]
    amp = np.linalg.solve(np.stack(cols, axis=1), -src)
    # The reciprocal velocity has the opposite orientation. Use a common sign
    # for a modeled-minus-observed experiment, tensile-positive stress.
    w = np.array(
        [
            (-upper[2] * src[:2] @ r[:2] + np.sum(stress * e)) / (2 * upper[2])
            for r, _, e in refl
        ]
    )
    return amp, w, amp[:2] * w


@pytest.mark.long
def test_signed_response(tmp_path):
    from tests.fixtures.arrivals.elastic_modes import model

    project = fs.Project(
        name="reflection", path=tmp_path / "survey", missing_units="assume"
    )
    f = np.arange(4.0, 14.0)
    weights = (f / 9) ** 4 * np.exp(-2 * (f / 9) ** 2)
    weights /= weights.sum()
    x = np.arange(100.0, 1101.0, 10.0)
    z = np.arange(150.0, 651.0, 5.0)
    grid = fs.CartesianGrid(x=x * fs.ureg.m, z=z * fs.ureg.m)
    bg = model(project, "background", 0, "moment", shots=1)
    responses = {}
    with fs.LocalSite(
        solver=_executable(),
        n_workers=1,
        threads_per_worker=2,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
        local_directory=tmp_path / "workers",
        shutdown_on_completion=False,
    ) as site:
        for label, c in (("positive", 1), ("negative", -0.5), ("null", 0)):
            truth = model(project, label, c, "moment", shots=1)
            obs = fs.FrequencyDomainJob("records", truth, f)
            site.run(obs, check=True, procs_per_job=1)
            job = im.ExtendedImageJob.from_forward(
                fs.FrequencyDomainJob("forward", bg, f),
                name="migrate_" + label,
                observed=obs,
                backpropagate="residual",
                grid=grid,
                shifts=im.HalfShifts(x=[-10, 0, 10] * fs.ureg.m),
                weights=weights,
                images={"PP": "energy:PP", "PS": "energy:PS"},
            )
            site.run(job, check=True, procs_per_job=1)
            migrated = job.images.open().sel(offset_x=0)
            responses[label] = np.stack(
                [migrated[k].sel(z=400).values for k in ("PP", "PS")]
            )
            if c == 0:
                for k in ("PP", "PS"):
                    assert np.max(abs(migrated[k])) < 1.0e-4 * np.max(
                        abs(responses["positive"])
                    )
                continue
            # The geometry determines incidence independently of the angle stack.
            for k in ("PP", "PS"):
                rms = np.sqrt((migrated[k].sel(x=slice(250, 950)) ** 2).mean("x"))
                assert abs(float(rms.idxmax()) - 400) <= 10
            theta = np.rad2deg(np.arctan2(x - 600, 320))
            lower = (1900 + 350 * c, 950 + 230 * c, 1800 + 200 * c)
            reference = np.stack([zoep(t, lower=lower)[2].real for t in theta], axis=1)
            # Restrict to specular coverage, excluding the receiver-line ends.
            # Different receiver illumination precludes an absolute amplitude test.
            for i, limit in enumerate((33, 45)):
                live = abs(theta) <= limit
                measured = responses[label][i, live]
                prediction = reference[i, live]
                cosine = (
                    measured
                    @ prediction
                    / (np.linalg.norm(measured) * np.linalg.norm(prediction))
                )
                assert cosine > 0.90
            mid = len(x) // 2
            assert np.sign(responses[label][0, mid]) == np.sign(c)
            assert abs(responses[label][1, mid]) < 0.08 * np.max(
                abs(responses[label][1])
            )
            assert np.sign(responses[label][1, mid + 20]) == np.sign(c)


@pytest.mark.long
def test_shear_receiver_reciprocity(tmp_path):
    """Check the sign and relative scale of a shear-lens directional derivative.

    Compare two distinct recording operators. The Cartesian IC has a common
    unit factor, which cancels when comparing the two directional responses.
    """
    from tests.fixtures.arrivals import elastic_lens as case

    frequencies = np.array([5.0])
    traces = case.traces
    lens = case.lens
    direction = lens(case.X[:, None], case.Z[None, :])
    ratios = []
    with fs.LocalSite(
        solver=_executable(),
        n_workers=1,
        threads_per_worker=2,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
        local_directory=tmp_path / "workers",
        shutdown_on_completion=False,
    ) as site:
        for field in ("velocity", "s_velocity"):
            project = fs.Project(
                name="lens", path=tmp_path / field, missing_units="assume"
            )
            image, obs, bg = case.migrate(site, project, field, False, frequencies)
            residual = traces(bg) - traces(obs)
            delta = 0.002
            sides = []
            for name, sign in (("plus", 1), ("minus", -1)):
                sim = case.model(project, name, field, dvs=sign * delta * direction)
                job = fs.FrequencyDomainJob("probe", sim, frequencies)
                site.run(job, check=True, procs_per_job=1)
                sides.append(traces(job))
            finite_difference = np.vdot(
                residual, (sides[0] - sides[1]) / (2 * delta)
            ).real
            x, z = np.meshgrid(image["x"], image["z"])
            response = 1500 * np.sum(image["vs"] * lens(x, z))
            assert finite_difference > 0 and response < 0
            ratios.append(response / finite_difference)
            np.testing.assert_allclose(
                sum(image[key] for key in ("PP", "PS", "SP", "SS")),
                image["full"],
                atol=1.0e-5 * np.max(abs(image["full"])),
            )
    np.testing.assert_allclose(ratios[1], ratios[0], rtol=0.02)
