"""Elastic kinematics through SDK round trips and the real CPU driver."""

import json
import os
from pathlib import Path

import pytest

import frequensolve as fs
from frequensolve.simulation.jobs import BaseJob


def test_modal_contract(tmp_path):
    project = fs.Project(name="case", path=tmp_path)
    sim = project.new_simulation(name="rock", physics="elastic", dimension=2)
    src = fs.EikonalSources.explicit([{"name": "shot", "coordinates": [2.0, 3.0]}])
    rcv = fs.EikonalReceivers.explicit([{"name": "phone", "coordinates": [4.0, 5.0]}])
    line = dict(sources=src, receivers=rcv)
    face = fs.RayInterface("base", 10.0, 1, 2)
    phase = fs.RayPhase("ps", mode="P").reflect(face, outgoing="S")
    config = fs.RayTargets(**line, phases=[phase, fs.RayPhase("s", mode="S")])
    job = fs.RayJob("paths", sim, config)
    path = job.save()
    assert BaseJob.load(path).targets.to_fs() == config.to_fs()
    raw = json.loads(path.read_text())
    phases = raw["RayTracing"]["launch"]["phases"]
    assert phases[0]["events"][0]["outgoing"] == "S"
    assert face.outgoing is None
    assert phases[1]["mode"] == "S"
    phases[1]["mode"] = "SH"
    with pytest.raises(ValueError, match="mode"):
        fs.RayJob.from_fs(raw, base_path=path.parent)
    for mode in "PS":
        field = fs.EikonalJob(mode, sim, **line, mode=mode, products={"field": False})
        assert field.max_ranks_per_task == 1
        assert BaseJob.load(field.save()).eikonal.to_fs()["mode"] == mode
    for bad in [
        [fs.RayPhase("x", mode="SH")],
        [phase, fs.RayPhase("a")],
        [fs.RayPhase("ps").reflect(face, outgoing="S")],
        [phase.transmit(face, outgoing="Q")],
    ]:
        with pytest.raises(ValueError, match="mode"):
            fs.RayTargets(**line, phases=bad)
    with pytest.raises(ValueError, match="mode"):
        fs.EikonalConfig(mode="qP")
    with pytest.raises(ValueError, match="gradients"):
        fs.EikonalConfig(mode="S", inversion={})
    with pytest.raises(ValueError, match="acoustic"):
        fs.RayJob("bad", sim, fs.RayTargets(**line))
    with pytest.raises(ValueError, match="elastic"):
        fs.EikonalJob(
            "bad",
            project.new_simulation(name="water", physics="acoustic", dimension=2),
            mode="P",
            **line,
        )


@pytest.mark.integration
@pytest.mark.parametrize("dim", [2, 3])
def test_elastic_cpu(tmp_path, monkeypatch, dim):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not exe or not (Path(exe).parent / f"fs{dim}d").is_file():
        pytest.skip("Set FS_SAUCE_EXECUTABLE to a native build")
    from tests.fixtures.arrivals.elastic_checks import verify, verify_fluid

    verify(tmp_path, Path(exe).parent, 3, dim)
    if dim == 2:
        verify_fluid(tmp_path, Path(exe).parent, 3)
