"""Local one-rank execution settings for the larger examples."""

from shlex import quote

import frequensolve as fs

SOLVER = {
    "solver": "mumps",
    "grids": 1,
    "coarse_solver": "mumps",
    "precision": "double",
    "mumps_precision": "double",
    "solve_precision": "fp64",
    "gpu_backend": "none",
    "forms_backend": "cpu",
    "relaxed_assembly": False,
    "schur_precision": "fp64",
    "macro_precision": "native",
    "patch_precision": "native",
    "tolerance": 1.0e-3,
}


def local_site(executable, work):
    scratch = (work / "scratch").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    launcher = work / "run-local"
    command = (
        "exec "
        + quote(str(executable.resolve()))
        + " --tmp-directory "
        + quote(str(scratch))
        + ' "$@"'
    )
    launcher.write_text("#!/bin/sh\n" + command + "\n")
    launcher.chmod(0o700)
    return fs.LocalSite(
        solver=launcher,
        local_directory=work / "workers",
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        environment={
            "OMPI_MCA_btl": "self",
            "TMPDIR": str(scratch),
            "VECLIB_MAXIMUM_THREADS": "1",
        },
    )
