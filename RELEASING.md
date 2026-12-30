# Releasing

FrequenSolve releases use the standard PyPA build tools and trusted
publishing through GitHub Actions.

## Solver pairing for 0.10.0

Publish the final Sauce `v0.10.0` release first. For the SDK candidate,
select `version=0.10.0`, `solver_release=v0.10.0` and the exact SDK commit
with passing Required CI. Use `validation_profile=solver-backed` to exercise
the pair and support strict runtime checks.

The `release_targets` map in
[`solver_compatibility.json`](src/frequensolve/solver_compatibility.json)
records intended pairings by final SDK version. Candidate creation checks
the explicit solver input against the target commit's map. Versions without
an entry keep the explicit selection. Source checkouts remain unpinned.
Only the package build records the released solver commit and validation
result from sealed evidence.

## Prerequisites

- A `v`-prefixed PEP 440 version tag for the release. Release candidate tags
  look like `v0.10.0rc1`; final release tags look like `v0.10.0`.
- FrequenSolve intentionally does not use a checked-in `VERSION` file.
  Versioneer reads the package version from the exact Git tag being built, with
  the leading `v` removed by `tag_prefix = "v"` in `pyproject.toml`.
- The `Create Release Candidate` workflow for creating the next release
  candidate tag and GitHub prerelease.
- The `Create Release` workflow for promoting a release candidate tag to the
  final release tag.
- The `Publish Package` workflow in `.github/workflows/release.yml` for
  building distributions and publishing to the selected package index.
- An immutable, published final Solver GitHub release (`vX.Y.Z`) chosen
  for the package release. Drafts, prereleases, branches, and mutable refs are
  not accepted as the preferred runtime.
- A PyPI project owner must configure trusted publishing for the package
  indexes and workflows that will be used:

| Index | Repository | Workflow | Environment |
| --- | --- | --- | --- |
| TestPyPI | `FrequenSol/FrequenSolve` | `release.yml` | `testpypi` |
| PyPI | `FrequenSol/FrequenSolve` | `release.yml` | `pypi` |

Do not add PyPI passwords or API tokens to the repository.

CI and release workflows prefer the repository secrets
`FS_SOLVER_BUILDER_CLIENT_ID` and `FS_SOLVER_BUILDER_APP_PRIVATE_KEY`, falling back to
`FREQUENSOLVER_BUILDER_CLIENT_ID` and `FREQUENSOLVER_BUILDER_APP_PRIVATE_KEY`.
Existing builder secrets continue to work without migration. Candidate creation,
final promotion, and package publication each require an explicit
`solver_release` input. Select the intended current stable Sauce tag before
starting; maintainers with Sauce access can inspect it with
`gh api repos/FrequenSol/Sauce/releases/latest --jq .tag_name`.
The release workflows do not inherit a solver choice from an older candidate.

Runtime compatibility checks prefer `FS_SOLVER_POLICY`, then fall back to
`FREQUENSOLVE_SOLVER_POLICY` and `FREQUENSOLVE_FREQUENSOLVER_POLICY`, in that
order. An explicit Python policy argument takes precedence over all three.

Docker evidence consumers accept `solver-identity.json`, falling back to the
legacy `frequensolver-identity.json` filename emitted by the pinned producer.
Both use the backend identity contract `fs-solver-identity-1` and product
`FS_solver`; identity and archive-checksum validation remain mandatory.
New release evidence uses schema `frequensolve-release-evidence/v4` and
`solver*` fields. Readers retain the original field definitions for sealed v2/v3
evidence, normalize only an in-memory copy, and preserve the published bytes.

Python integrations should import `frequensolve.solver` and use the `Solver*`
compatibility classes/functions. In existing site profiles and Python constructor
arguments, rename `frequensolver_policy` to `solver_policy`. These API/configuration
renames are intentional; the environment-variable fallbacks above remain supported.

Both validation profiles require read-only Solver Builder GitHub App
access to resolve the immutable release and commit in the internal Sauce
repository. The default `standard` profile does not dispatch a Docker build or
mint an App token with write access. The optional `solver-backed` profile also
uses narrowly scoped App tokens to dispatch and read the private
organization-owned FrequenSolveDockerImage workflow. FrequenSolve is public, so
GitHub does not permit a direct reusable-workflow call into that private
repository. The dispatcher requires DockerImage `main` to resolve to the
reviewed commit before it starts, passes exact dependency commits with a
high-entropy request ID, and rejects duplicate or returned runs whose identity
differs from that pin. Long-running builds are polled through bounded windows
with fresh read-only App tokens; the dispatch token has write access only to
DockerImage.

## Local Checks

Run packaging checks before publishing:

```bash
python -m build
python -m twine check dist/*
```

For a full release candidate, the exact source commit must already have a
successful `Required CI` job. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
local equivalents.

## Publishing Paths

Use the release workflows for the normal maintainer flow:

- Run `Create Release Candidate` with a final base version such as `0.10.0` and
  the final `solver_release` tag selected for that package line, such as `v0.10.0`.
  Choose
  one explicit validation profile:

  - `standard` (the default) requires successful exact-tree `Required CI` for
    the immutable source commit and records the immutable preferred
    Solver release and commit. It does not dispatch Docker or claim that
    the solver pairing was exercised. Its GitHub prerelease contains exactly
    one release evidence asset, `release-evidence.json`, and no heavy archive.
  - `solver-backed` requires the same exact-tree CI and immutable
    Solver identity, then API-dispatches the pinned private
    FrequenSolveDockerImage workflow with the exact FrequenSolve, Sauce, and
    FS_MUMPS commits. The returned evidence must bind the request, workflow,
    commits, no-push mode, and passing heavy-test contract. Its GitHub
    prerelease contains `release-evidence.json` plus one checksum-bound
    `frequensolve-test-evidence.tar.gz` archive.

  After the selected profile passes, the workflow creates the next tag in the
  release line, such as `v0.10.0rc1`, and publishes a GitHub prerelease. That
  workflow explicitly dispatches `Publish Package`, which builds the package,
  attaches the distributions, and publishes `0.10.0rc1` to TestPyPI.
- Run `Create Release` with an approved release candidate tag such as
  `v0.10.0rc1` and the explicitly selected `solver_release=v0.10.0`. The workflow
  rejects a candidate whose sealed solver pin differs from that choice before
  creating a final tag. Create a new candidate when its solver pin is stale.
  It derives the validation profile from the sealed evidence, revalidates
  exact-SHA CI and the profile-specific asset set, creates
  `v0.10.0` on the same commit, and carries that asset set unchanged into the
  final GitHub Release. The workflow explicitly dispatches `Publish Package`,
  which validates the evidence again, rebuilds from the final tag, attaches
  the distributions to the GitHub Release, and publishes `0.10.0` to PyPI.

Release creation treats the profile-specific assets as one sealed set. A retry
may replace the complete set while the GitHub Release is still a draft. A
published release is reused only when its assets exactly match the newly sealed
set. Standard releases require exactly one `release-evidence.json` and zero
heavy archives; solver-backed releases require exactly one of each. A stale,
extra, or incomplete published set fails before release notes or assets are
changed. The v2 evidence shape remains supported with the current solver field names.

`Publish Package` also supports manual `workflow_dispatch` for maintainers who
need to retry publishing intentionally. Set both required inputs: `release_tag`
to the immutable package tag and `solver_release` to the intended Sauce tag.
The workflow checks out that exact tag and reads its
matching release evidence before building. Keep `--ref` on the same tag so the
reviewed workflow definition and the package source are aligned. Choose
the publication target by publishing the matching GitHub Release: prereleases
route to TestPyPI and final releases route to PyPI. The retry workflow derives
that target from the release metadata; it has no separate repository input.

Retry a release-candidate publish:

```bash
gh workflow run release.yml \
  --repo FrequenSol/FrequenSolve \
  --ref v0.10.0rc1 \
  -f release_tag=v0.10.0rc1 \
  -f solver_release=v0.10.0
```

Retry a final release publish:

```bash
gh workflow run release.yml \
  --repo FrequenSol/FrequenSolve \
  --ref v0.10.0 \
  -f release_tag=v0.10.0 \
  -f solver_release=v0.10.0
```

`Publish Package` is dispatch-only, so a release event cannot omit the explicit
solver selection. Both release-creation workflows forward the selected tag.
It rejects an evidence pin that differs from that tag and verifies the installed
wheel's preferred solver release and commit before any package upload.
It requires the exact profile-specific evidence asset set and
reruns exact-SHA CI validation before it builds or publishes. For
solver-backed evidence it also verifies the archive checksum and
machine-readable heavy results. It materializes
`solver_compatibility.json` from that sealed evidence in a git-free
staging tree, so the wheel and sdist carry the preferred immutable
Solver release, commit, validation profile, and evidence URL without
making Versioneer report a dirty version. It also runs
`scripts/validate_release_version.py`. The version validator requires a tag ref
named `v<Versioneer version>` and rejects
dirty, untagged, branch-derived, local-version, or non-PEP-440 builds such as
`0.0.1+278.gccbbd6f` or `0.2.0-rc.1`.

## Runtime Solver Compatibility

`LocalSite` and `SlurmSite` query the configured executable directly with
`--identity-json` once before the first submission. `frequensolve site check`
performs the same check for an SSH-backed profile. No query or warning occurs
when the Python package is imported, and individual solver tasks do not repeat
the check. Remote identity probes time out after 15 seconds so a legacy solver
cannot leave site validation or submission blocked indefinitely.

The `solver_policy` site setting supports:

- `warn` (default): continue but warn when the identity is unavailable or the
  release/commit differs from the preferred pair, or when a standard release
  did not run solver-backed validation.
- `strict`: refuse submission unless solver-backed evidence confirms the exact
  release and commit. An identity match from a standard release remains
  `untested` and is rejected.
- `off`: skip the identity query explicitly.

The environment variable `FS_SOLVER_POLICY` supplies the
policy when a site does not set one. Different versions are described as
untested rather than necessarily incompatible.

## Installing A TestPyPI Release Candidate

Release candidates published to TestPyPI are not visible to normal PyPI
installs. To install one, explicitly select TestPyPI for the FrequenSolve
package and use PyPI as the secondary index for dependencies:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  frequensolve==0.10.0rc1
```

You can also put the same index configuration in a temporary requirements file:

```text
--index-url https://test.pypi.org/simple/
--extra-index-url https://pypi.org/simple/

frequensolve==0.10.0rc1
```

Then install it with:

```bash
python -m pip install -r requirements-testpypi.txt
```

Do not add TestPyPI as a normal global pip fallback. `--extra-index-url` mixes
candidate packages from multiple indexes, and pip chooses the best matching
version rather than treating the extra index as a strict fallback. Keep TestPyPI
usage explicit and temporary for release validation.
