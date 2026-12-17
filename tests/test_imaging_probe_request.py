"""A receiver-probe preconditioner states its probe request once."""

import pytest

from frequensolve import imaging as im
from tests.imaging_fakes import FakeImagingSite
from tests.test_imaging_workflows import _problem

pytestmark = pytest.mark.unit


def test_linearize_takes_its_probe_request_from_the_preconditioner(tmp_path):
    fake = FakeImagingSite(seed=11)
    problem = _problem(tmp_path, fake)
    diagonal = im.Diagonal(probes="receiver", probe_count=12, seed=3)

    lin = problem.linearize(receiver_diagonal=diagonal, background=True)

    assert lin.job.receiver_diagonal["probes"] == 12
    assert lin.job.receiver_diagonal["seed"] == 3
    before = len(fake.submissions)
    workflow = im.LSRTM(problem, iterations=2, method="cg", preconditioner=diagonal)
    workflow.run()
    assert workflow.linearization is lin  # the cached probes are reused
    linearizes = [
        job
        for job in fake.jobs[before:]
        if isinstance(job, im.FWIOperatorJob) and job.action == "linearize"
    ]
    assert not linearizes


def test_preconditioners_without_receiver_probes_are_not_requests(tmp_path):
    problem = _problem(tmp_path, FakeImagingSite(seed=11))
    assert im.Diagonal().receiver_probe_request() is None
    with pytest.raises(ValueError, match="does not use receiver probes"):
        problem.linearize(receiver_diagonal=im.Diagonal(probes="rademacher"))
