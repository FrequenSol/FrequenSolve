"""SolverConfig validates named settings and passes backend options through."""

import json
import warnings

import pytest

from frequensolve import SolverConfig, SuperPatch


@pytest.mark.parametrize("hierarchy", ["tree", "live", "recorded"])
def test_hierarchy_roundtrip(hierarchy):
    config = SolverConfig(hierarchy=hierarchy, grids=5)
    payload = {
        "mode": "fast",
        "precision": "single",
        "hierarchy": hierarchy,
        "grids": 5,
    }
    assert config.to_fs() == payload
    parsed = SolverConfig.from_fs(payload)
    assert parsed.hierarchy == hierarchy
    assert parsed.extra == {"grids": 5}
    assert parsed.to_fs() == payload


def test_hierarchy_default_and_legacy_roundtrip():
    assert "hierarchy" not in SolverConfig().to_fs()
    payload = {"precision": "double", "late_hierarchy": True, "refinements": ["hp"]}
    assert SolverConfig.from_fs(payload).to_fs() == payload
    tree = SolverConfig(hierarchy="tree", coarse_solver="mumps")
    assert tree.to_fs()["coarse_solver"] == "mumps"


@pytest.mark.parametrize(
    "settings",
    [
        {"hierarchy": "trees"},
        {"hierarchy": "recorded", "late_hierarchy": False},
        {"hierarchy": "tree", "solver": "mumps"},
        {"hierarchy": "tree", "refinements": []},
        *({"hierarchy": "tree", "grids": n} for n in (0, 31, False, 2.4)),
    ],
)
def test_invalid_hierarchy_settings(settings):
    with pytest.raises(ValueError):
        SolverConfig(**settings)
    with pytest.raises(ValueError):
        SolverConfig.from_fs(settings)


def test_hierarchy_rechecked_after_update():
    config = SolverConfig(refinements=["hh"])
    config.hierarchy = "tree"
    with pytest.raises(ValueError, match="refinements"):
        config.to_fs()


@pytest.mark.parametrize(
    "selector",
    ["mumps", "pcg", "gmres", "gmres(1)", "gmres(30)", "shifted_laplace", "mr"],
)
def test_selector_is_serialized(selector):
    payload = SolverConfig(selector).to_fs()
    assert payload["solver"] == selector
    assert SolverConfig(solver=selector).to_fs() == payload


@pytest.mark.parametrize(
    "selector",
    [
        "fgmres",
        "direct",
        "GMRES",
        "gmres(0)",
        "gmres(05)",
        "gmres()",
        "gmres(-1)",
        "gmres( 5)",
        "gmres(5) ",
        "",
        None,
        5,
    ],
)
def test_invalid_selector_is_rejected(selector):
    with pytest.raises(ValueError, match="solver must be one of"):
        SolverConfig(solver=selector)


def test_new_configs_request_fast_and_leave_solver_selection_automatic():
    config = SolverConfig()
    assert config.solver == "auto"
    assert config.mode == "fast"
    assert config.tolerance is config.max_iter is None
    assert config.to_fs() == {"mode": "fast", "precision": "single"}
    assert "solver" not in SolverConfig(solver="auto").to_fs()


def test_explicit_backend_default_and_legacy_input_preserve_omission():
    payload = {"precision": "single", "relaxed_assembly": False}
    assert SolverConfig(mode=None, relaxed_assembly=False).to_fs() == payload
    assert SolverConfig.from_fs(payload).to_fs() == payload
    assert SolverConfig(relaxed_assembly=False).to_fs() == {**payload, "mode": "fast"}


def test_named_fields_serialize_when_set():
    payload = SolverConfig(
        "pcg", mode="memory", tolerance=1e-4, max_iter=300, precision="double"
    ).to_fs()
    assert payload == {
        "solver": "pcg",
        "mode": "memory",
        "tolerance": 1e-4,
        "max_iter": 300,
        "precision": "double",
    }
    assert SolverConfig(max_iter=300, tolerance=1e-4).to_fs() == {
        "mode": "fast",
        "tolerance": 1e-4,
        "max_iter": 300,
        "precision": "single",
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "balanced"},
        {"tolerance": 0},
        {"tolerance": -1e-4},
        {"tolerance": float("nan")},
        {"tolerance": True},
        {"max_iter": 0},
        {"max_iter": 1.5},
        {"max_iter": True},
        {"precision": "half"},
    ],
)
def test_invalid_named_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        SolverConfig(**settings)


def test_mutated_named_field_is_validated_on_export():
    config = SolverConfig()
    config.solver = "fgmres"
    with pytest.raises(ValueError, match="solver must be one of"):
        config.to_fs()


def test_backend_options_pass_through_opaquely():
    config = SolverConfig(
        "shifted_laplace",
        laplace_shift=2.5,
        fine_system="damped",
        restart=12,
        grids=3,
    )
    assert config.extra == {
        "laplace_shift": 2.5,
        "fine_system": "damped",
        "restart": 12,
        "grids": 3,
    }
    payload = config.to_fs()
    assert payload == {
        "solver": "shifted_laplace",
        "mode": "fast",
        "precision": "single",
        **config.extra,
    }
    restored = SolverConfig.from_fs(json.loads(json.dumps(payload)))
    assert restored == config
    assert restored.to_fs() == payload


def test_multigrid_settings_round_trip_and_serialize_mutations():
    config = SolverConfig(cycle="v", pre_smooth=2, post_smooth=3)
    config.pre_smooth = 0
    payload = {
        "mode": "fast",
        "precision": "single",
        "cycle": "V",
        "pre_smooth": 0,
        "post_smooth": 3,
    }
    assert config.to_fs() == payload

    restored = SolverConfig.from_fs(payload)
    assert restored.to_fs() == payload
    restored.cycle = {"visits": [1, 2], "anchor": "coarse"}
    restored.post_smooth = 0
    assert restored.to_fs()["cycle"] == {"visits": [1, 2], "anchor": "coarse"}
    assert restored.to_fs()["post_smooth"] == 0


@pytest.mark.parametrize(
    "settings",
    [{"cycle": "invalid"}, {"cycle": {"visits": []}}, {"pre_smooth": -1}],
)
def test_invalid_multigrid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        SolverConfig(**settings)


def test_from_fs_round_trips_named_fields():
    payload = {
        "solver": "gmres(8)",
        "mode": "fast",
        "tolerance": 1e-4,
        "max_iter": 200,
        "precision": "double",
        "relaxed_assembly": True,
    }
    config = SolverConfig.from_fs(payload)
    assert (config.solver, config.mode, config.max_iter) == ("gmres(8)", "fast", 200)
    assert config.extra == {"relaxed_assembly": True}
    assert config.to_fs() == payload


def test_from_fs_rejects_retired_selector():
    with pytest.raises(ValueError, match="solver must be one of"):
        SolverConfig.from_fs({"solver": "fgmres"})


def test_from_fs_drops_legacy_solve_on_silently():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = SolverConfig.from_fs(
            {"solve_on": "final", "max_iter": 300, "precision": "single"}
        )
    assert config.to_fs() == {"max_iter": 300, "precision": "single"}


@pytest.mark.parametrize(
    "build",
    [
        lambda: SolverConfig(solve_on="final", max_iter=500),
        lambda: SolverConfig(solve_on="all", max_iter=500),
        lambda: SolverConfig("final", max_iter=500),
        lambda: SolverConfig("all", max_iter=500),
    ],
)
def test_solve_on_is_deprecated_and_never_serialized(build):
    with pytest.warns(DeprecationWarning, match="solve_on is deprecated"):
        config = build()
    assert config.solver == "auto"
    assert config.to_fs() == {"mode": "fast", "max_iter": 500, "precision": "single"}


def test_legacy_positional_settings_raise_clear_type_error():
    with pytest.raises(TypeError, match="pass max_iter, tolerance and precision"):
        SolverConfig("final", 300, 1e-4)


def test_super_patch_appends_to_extra():
    config = SolverConfig(grids=2)
    config += SuperPatch(grid=1, domain=3, warning_acknowledged=True)
    assert config.to_fs()["super_patches"] == [{"grid": 1, "domain": [3]}]


def test_execution_is_a_validated_solver_option():
    assert "execution" not in SolverConfig().to_fs()
    cpu = SolverConfig(execution="CPU")
    assert cpu.to_fs()["execution"] == "cpu"
    assert SolverConfig.from_fs(cpu.to_fs()).execution == "cpu"
    assert SolverConfig.from_fs({"execution": "gpu"}).extra == {}
    with pytest.raises(ValueError, match="execution must be"):
        SolverConfig(execution="metal")


def test_tolerance_above_the_acceptance_ceiling_is_rejected_up_front():
    # Sauce stops at the tolerance, then rejects a final residual above
    # acceptance_residual (1e-3 by default) with residual_limit.
    with pytest.raises(ValueError, match="acceptance_residual 0.001") as error:
        SolverConfig(tolerance=1e-2)
    assert "SolverConfig(tolerance=0.01, acceptance_residual=0.01)" in str(error.value)
    with pytest.raises(ValueError, match="configured acceptance_residual"):
        SolverConfig(tolerance=1e-2, acceptance_residual=5e-3)
    assert SolverConfig(tolerance=1e-3).to_fs()["tolerance"] == 1e-3


def test_acceptance_residual_is_a_typed_round_tripping_field():
    config = SolverConfig(tolerance=1e-2, acceptance_residual=1e-2)
    payload = config.to_fs()
    assert payload["acceptance_residual"] == 1e-2
    assert "acceptance_residual" not in config.extra
    assert SolverConfig.from_fs(payload) == config
    assert "acceptance_residual" not in SolverConfig().to_fs()
    with pytest.raises(ValueError, match="acceptance_residual must be"):
        SolverConfig(acceptance_residual=0.0)
