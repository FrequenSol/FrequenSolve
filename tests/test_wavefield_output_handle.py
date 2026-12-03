"""The callable wavefield handle must mutate its job, not the frozen handle."""

import frequensolve as fs


def test_wavefield_handle_registers_output_and_returns_job(tmp_path):
    project = fs.Project(name="outputs", path=tmp_path / "project")
    simulation = project.new_simulation(name="fluid", dimension=2, physics="acoustic")
    job = fs.FrequencyDomainJob("harmonic", simulation, f_list=[100])
    result = job.wavefields(
        "pressure",
        name="section",
        dims=["z", "x"],
        coords=[[0, 1], [0, 1]],
        units="m",
    )
    assert result is job
    assert len(job.outputs.wavefields) == 1
    assert job.outputs.wavefields[0].name == "section"
    assert job.outputs.wavefields[0].fields == ["pressure"]
