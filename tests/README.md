# FrequenSolve Tests

This directory contains the test suite for the FrequenSolve Python project. The
default lane is deterministic and avoids solver binaries, cloud services,
schedulers, manual input, and visual baselines. Tests that need those resources
use explicit pytest markers.

1. **Unit Tests**: These tests can be run independently without requiring the
   full solver code. The `unit` marker is an affirmative classification used by
   contract-tool tests; unmarked deterministic tests remain part of the same
   default lane.

2. **Opt-in Marked Tests**: These tests require extra resources and are marked
   with `integration`, `cloud`, `hpc`, `interactive`, or `visual`. They test
   solver execution, external services, scheduler access, manual workflows, or
   image baselines.

Test files can contain both unit tests and opt-in marked tests.

### Solver-backed groups

Solver-backed (`integration`) tests form two groups:

- **Release group**: every `integration` test without the `long` marker. The
  release image runs all of these, so each should finish in a few seconds and
  must stay under about 20 seconds. Use the smallest mesh, fewest frequencies
  and fewest iterations that still fail when the behavior is wrong.
- **Long group**: recovery studies, wide parameter matrices and tests of
  features that are disabled in the product. Mark these `long` as well as
  `integration`. They are deselected unless the marker expression names `long`,
  and no CI or release workflow requests them.

Point `FS_SOLVER_PATH` and `LOCAL_SOLVER_EXECUTABLE` at a solver installation,
as the release image does; `conftest.py` derives the 2D and 3D executables. The
patch and stage-mesh tests stay opt-in through `FS_PATCH_SOLVER_2D` and
`FS_PATCH_SOLVER_3D`:

```bash
export FS_SOLVER_PATH=/path/to/install
export LOCAL_SOLVER_EXECUTABLE=$FS_SOLVER_PATH/FS_seismic
python -m pytest -o addopts= -m "integration and not cloud and not hpc"
python -m pytest -o addopts= -m "integration and long"
```

## Quality Bar

Tests must exercise behavior or a real contract boundary. Good tests call the
public API, execute a parser or validator, round-trip an artifact, or run an
integration boundary with controlled dependencies. A pytest test that only
reads a tracked workflow, documentation, source, or style file and asserts that
literal strings are present does not meet this bar. Use the tool that owns the
format instead: Sphinx for documentation, `actionlint` for GitHub Actions,
pre-commit for repository policy, and a schema validator for structured
contracts.

Property-based tests are appropriate for stable invariants such as structured
solver-payload round trips. Keep strategies bounded and deterministic under the
normal Hypothesis profile so the PR-safe lane remains fast.

Marker names are strict. An unknown marker fails collection so a misspelled
`integration`, `cloud`, `hpc`, `interactive`, or `visual` marker cannot put a
resource-dependent test into the default lane.

Markers describe execution approval, not optional-package ownership. In
particular, `cloud` means a test contacts a real cloud boundary and
`interactive` means it needs input or an authenticated session. Credential-free
AWS adapter behavior is selected by the `cloud` package contract without either
approval marker. The `hpc` approval marker is reserved for live scheduler
checks. The thin real-cluster canary tracked by issue #83 is invoked manually
with `python -m frequensolve.orchestrator.sites.hpc.live_canary`; it is never
scheduled and is not part of required PR CI. It exercises public submission,
observation, fetch/load, and cancellation using the Deployment-generated
Enterprise profile. Deployment owns policy, cleanup, retention, performance,
provenance aggregation, and certification evidence.

## Writing Tests

### Test Framework

We use pytest as our testing framework. Some key features we use include:

- **Fixtures**: We make extensive use of pytest fixtures to create reusable test components. Fixtures can be used to set up test data, create test environments, or provide common test utilities.

- **Markers**: We use pytest markers to categorize tests. The default
  `python -m pytest` lane excludes `integration`, `cloud`, `hpc`,
  `interactive`, and `visual` tests.

### Writing Image Comparison Tests

We use pytest-mpl for comparing matplotlib-generated images. Here's a guide for writing image comparison tests:

1. **Test Structure**:
   - Use the `@pytest.mark.mpl_image_compare` decorator
   - Your test must return a single matplotlib figure that has not been closed
   - Example:
     ```python
     @pytest.mark.mpl_image_compare
     def test_my_plot():
         fig, ax = plt.subplots()
         plot_something(ax=ax)  # Note the ax parameter
         return fig
     ```

2. **Plotting Functions**:
   - Write plotting functions to accept an optional `ax` parameter
   - This allows tests to pass in an axis for plotting, making it easier to test
   - Example:
     ```python
     def plot_something(ax=None):
         if ax is None:
             fig, ax = plt.subplots()
         # ... plotting code ...
         return ax.figure if ax is not None else fig
     ```

3. **Reference Images**:
   - New image comparison tests will be skipped until reference images are generated
   - Reference images are stored in `tests/reference_images/`
   - Generate reference images using:
     - `make generate_reference_images` in this repo for non-integration,
       non-cloud, non-HPC visual tests
     - For solver-backed images, use the `frequensolve-test-evidence` artifact
       from an exact, pinned FrequenSolveDockerImage run. Inspect the generated
       scientific plot and record the run URL and FrequenSolve SHA in the PR
       that promotes it to `tests/reference_images/`.

4. **Test Output**:
   - Image comparison tests create output in `tests/output/`
   - Each test gets its own folder with comparison results
   - A `fig_comparison.html` report is generated
   - Open the HTML report in a browser to:
     - View generated images
     - Compare with reference images
     - See detailed differences

## Running Tests

### Using Makefile Targets

The project includes several Makefile targets for running tests:

- `make test`: Runs deterministic non-integration tests with line and branch
  coverage reporting
  - Generates XML and JSON coverage reports
  - Enforces the 64.5% combined, 69.0% line, and 51.8% branch ratchets
  - Skips integration, cloud, HPC, interactive, and visual tests

- `make validate-optional-extra-contracts`: Validates that
  `tests/optional-extra-contracts.json` covers every advertised runtime extra,
  preserves aliases, selects behavior tests, and matches the strict marker
  policy. Run it in the full test environment with `dev`, `parallel`, and
  `cloud` installed; required CI owns this validation.

- `make test-optional-extra-contract EXTRA=visual`: Runs one manifest-owned
  behavior and package-coverage contract in an environment where that extra is
  installed.

- `make test-optional-extras`: Convenience target for the local visual and
  seismic-IO contracts. Required CI derives all base and runtime-extra jobs from
  the manifest and installs each built distribution independently.

- `make generate_reference_images`: Generates reference images for matplotlib tests
  - Creates baseline images in `tests/reference_images/`
  - Skips integration, cloud, HPC, and interactive tests

## Continuous Integration

The project uses GitHub Actions for continuous integration. The
`.github/workflows/cicd-workflow.yml` workflow runs for `v2` pull requests and
pushes, and can also be started manually. It includes:

1. **Test Job**:
   - Runs on Python 3.10 through 3.14
   - Installs the package with pip using `.[dev,parallel,cloud]`
   - Runs pre-commit hooks once on Python 3.10, including `actionlint` against
     the GitHub Actions workflows
   - Executes the deterministic non-integration test lane, with coverage on
     Python 3.10
   - Preserves the Python 3.10 coverage report for a small downstream Codecov
     upload job; only that job receives OIDC permission, and upload failures
     fail the aggregate gate

2. **Optional Package Contract Matrix**:
   - Derives one Python 3.12 job per base/runtime-extra contract from
     `tests/optional-extra-contracts.json`
   - Resolves every direct requirement at its declared lower bound, installs
     the built wheel or source distribution in a clean runner, and executes an
     owning behavior path
   - Uploads per-contract coverage JSON and enforces reviewed package-level
     floors without contacting a solver, cloud service, or scheduler

3. **Native Platform Behavior**:
   - Pull requests that change package/runtime behavior install the exact built
     wheel on native `macos-15` and run the full deterministic suite against the
     installed package with the normal line, branch, and combined ratchets
   - The public-preview native `ubuntu-24.04-arm` contract is manual-only while
     runner reliability is measured; it installs only the base wheel and runs a
     representative path/process, serialization, units, geometry, validation,
     and result-loading suite
   - Both contracts fail on an unexpected OS/architecture or checkout-source
     coverage and retain exact commit/artifact, pip resolver, Python/platform,
     NumPy/BLAS, FFT, JUnit, and coverage evidence for 14 days

4. **Integration Test Job**:
   - Triggers the `FrequenSol/FrequenSolveDockerImage` CI workflow with the
     current FrequenSolve branch
   - Waits for that downstream workflow to finish
   - Downloads the downstream test artifacts into `tests/output/`
   - Requires the GitHub App secrets configured for the repository workflow

5. **Documentation Job**:
   - Builds the project documentation
   - Uploads documentation as an artifact

6. **Build And Package Smoke Jobs**:
   - Builds the Python package
   - Checks package metadata with `twine`
   - Uploads the `dist/` artifact
   - Installs and imports both the wheel and sdist on Ubuntu and macOS

7. **Required CI Job**:
   - Aggregates every PR-safe lane under the stable `Required CI` name used by
     branch rules and release evidence

## SDK Performance Evidence

`scripts/run_sdk_performance.py` measures Python-side SDK behavior only. Its
small/large scenarios cover acquisition serialization, job planning and
packing, packed trace access, validation, and result metadata loading. It does
not start the native solver, MPI, a cloud service, or a scheduler.

Pull requests run every scenario once as a correctness smoke check. Wall-time
thresholds are intentionally not enforced on that shared runner. The scheduled
and manual `SDK Performance Evidence` workflow uses `ubuntu-24.04`, Python
3.12, bounded warm-ups/samples, and a 15-minute job timeout. Every run retains
raw samples, variance statistics, peak Python heap, the exact repository
commit, dependency versions, CPU/architecture, and the complete runner image
identity.

To establish or replace `tests/performance/sdk-baseline.json`:

1. Merge harness changes before collecting baseline evidence so the repository
   identity is clean and exact.
2. Run the manual workflow at least twice with the default two warm-ups and
   seven samples. Confirm all ten scenarios ran, inspect raw values and
   coefficients of variation, and reject evidence collected after runner or
   dependency drift.
3. Set reviewed median wall-time and peak-Python-heap ceilings for every
   scenario. Record the ordered scenario names and the exact warm-up/sample
   configuration alongside the thresholds. Keep the recorded comparison runner identity (all `runner` fields
   except the ephemeral `runnerName`) and exact third-party `dependencies`
   mapping. The measured FrequenSolve build remains bound by `repository.commit`
   instead of forcing a rebaseline after every dynamic package-version change.
4. Submit the baseline as a separate review. Scheduled/manual runs then pass it
   through `--baseline` and fail on missing scenarios, empty measurements,
   runner/dependency drift, or an exceeded ceiling.

Rebaseline only after explaining the regression or intentional improvement in
the reviewing pull request. Retain the old and new workflow artifact links,
exact commits, raw samples, variance, dependency delta, and runner delta so a
higher ceiling cannot be introduced silently.

## Important Notes

- While you can run tests directly in this repository for quick checks, it's
  recommended to run the full solver-backed suite through the
  FrequenSolveDockerImage workflow before releasing.
- Local `python -m pytest` and `make test` intentionally skip solver, cloud,
  HPC, interactive, and visual lanes unless you select those markers
  explicitly.
- Solver-backed integration tests are crucial for ensuring the solver works
  correctly in a production environment. The manual release-candidate workflow
  requires that exact-SHA evidence before it creates a tag.

## Risk coverage and warning budgets

`make test` also enforces `risk-coverage-baseline.json`. It covers validation,
solver contracts, orchestration, Cloud, HPC, geometry/mesh and core seismic I/O.
Each area has separate line and branch floors, named modules that cannot vanish
from the report, and positive per-module minima. A newly untested module cannot
hide behind a healthy area average. A report without branch data, a missing
required module, invalid counters or an invalid/disabled floor fails closed.
Modules without executable branches count as fully covered for that metric;
their line floor still applies.

The initial measurements use Python 3.10 and the CI dependency extras
`dev,parallel,cloud` in a fresh macOS environment. Area floors retain at least
five percentage points of margin. These are regression constraints, not a claim
that a low-covered module is adequately tested. For example, grid helpers remain
a low-coverage area even when their minimum passes. Hosted Linux confirmation is
separate evidence; local passing does not claim that the CI workflow ran.

The risk areas exclude generated Versioneer code and third-party packages. The
historical whole-package ratchet keeps its existing denominator and floors, so
this change does not improve its score by deleting generated or difficult code.
Optional scientific behavior has a separate denominator: each schema-v2
`optional-extra-contracts.json` entry owns a line **and branch** floor and emits a
separate coverage artifact. Visual contracts additionally require each named plotting
module to meet its own positive line and branch floors; one healthy plot module
cannot hide a missing or untested required module. Do not add those percentages together or silently
merge source and installed-package measurements. The inversion contract now also
runs model/data packing, selected-run imaging and Hermitian dot/Taylor behavior
with the installed PyLops extra, rather than relying only on an import/operator
smoke test. Native scientific and image-baseline acceptance remain separate.

The budget for unexpected warnings is **zero**,
including runtime, resource and deprecation warnings. Expected warning behavior
must be asserted explicitly in its test. The filter also catches SDK warnings
that use `stacklevel` to point at caller code. Third-party warnings fail too; any
exception must be narrowly scoped and documented. There are currently no third-party
exceptions and no broad ignore rule. Fake local/SSH sites that do not contain a solver
explicitly use the existing compatibility `off` policy in those transport-only
test fixtures; real compatibility policy tests and product defaults are unchanged.
An autouse fixture closes figures created by each test after assertions/image
comparison without importing plotting dependencies into a lean installation.

To review a rebaseline, retain the exact source, Python/dependency installation,
selected lane, raw JSON coverage and test result. Explain every proposed decrease,
missing-module change or warning exception in the PR and link its tracked risk.
Prefer executable behavior coverage to lowering a floor. Run a positive candidate
and negative fixtures that prove omitted modules, zero-covered new modules,
branch regressions and malformed reports still fail. Optional visual failures
must keep their actual failing result; do not regenerate baselines or increase
tolerances just to satisfy these coverage gates.

## Native elastic acceptance

`tests/test_native_elastic_workflow.py` adds a bounded public-API 2D elastic
reciprocity case for #80. Its authoring/contract round-trip is in the offline
lane; native execution is explicitly opt-in. See
[the physics evidence matrix and run instructions](../docs/source/user_guide/native_physics_acceptance.rst)
for source/dimension limits, numerical calibration, resource bounds and the
remaining release provenance/physics gaps.

## Required native cases in release evidence

The versioned [`heavy_evidence_scenarios.v1.json`](../scripts/heavy_evidence_scenarios.v1.json)
now requires the named 3D acoustic and 2D elastic reciprocity cases in addition
to the original 2D acoustic, acquisition initialization/sizing and solver-backed
visual cases. The validator reads retained JUnit XML and requires each identity
exactly once with no skipped or failed outcome. Renaming a test requires an
explicit manifest update. The existing count and coverage floors are unchanged.

Both new cases already belong to the manual heavy profile's `integration`
selection; this requirement adds no scheduled workflow or PR-native execution.
Each has a 420-second test timeout, a 300-second job wait, one worker/thread,
and a 512-MB worker budget. The sequential two-case timeout envelope is 14
minutes; this is a bound, not measured performance or a whole-workflow budget.
The full image workflow still needs its independently approved runner/minute
cap before dispatch. Do not relax this requirement to accommodate an unsupported
solver/image; repair and validate that release pair first.

Local installed-wheel Linux acceptance verifies these two cases on a development
solver pair. It does not replace the new immutable no-push production-image run
required by #70, complete cross-repository provenance, the other required cases,
or full retained coverage/visual evidence. No workflow is dispatched by updating
this manifest.
