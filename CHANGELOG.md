# Changelog

Notable changes to FrequenSolve should be documented here when a release is
prepared.

## Unreleased

- Time-domain FWI uses the frequency-domain vocabulary. `im.ImagingProblem`
  with time-domain observed data (a `TransientJob`, or a trace store with
  `time=` and `source=`) builds a `TransientImagingProblem`;
  `ImagingProblem.from_forward(job, ...)` is the explicit form. Stages select
  a trace passband with `Stage(band=(2, 8) * u.Hz)`, `Stage.passbands(...)`
  or `problem.restrict(band=...)`. `im.Misfit.wasserstein()` and
  `windows=[im.TimeWindow(...)]` (on every misfit) select the trace
  comparison and time intervals. Unsupported settings raise before any job
  runs. Line-search trials skip the adjoint only on solvers that advertise
  `imaging.transient.waveform`. `TransientJob(control_sensitivities=...)`
  accepts elastic physics. On solvers that advertise
  `imaging.transient.regularization`, transient FWI accepts Tikhonov
  `regularization=` (FWI and stages) and `smoothing=` (problem and stages):
  Sauce adds the native regularization inside each job, with the stage
  context of the frequency route, and the history records data and
  regularization separately. `problem.regularized(...)` returns the
  regularized view; `TransientJob.control_objective_terms` reads the parts.
  Older solvers raise naming the needed build. On solvers that also advertise
  `imaging.transient.proximal_regularization`, TV/TGV take proximal gradient
  steps whose energy and constrained proximal maps Sauce solves in `--smooth`
  regularization jobs on the transient job, as in the frequency domain;
  `RegularizationJob` accepts a `TransientJob` source with an explicit input
  vector. `capabilities()` reports boundaries the transient adjoints reject
  (any PML on explicit clocks, elastic media or generalized-alpha; a PML
  without `pml:fixed` termination) before any job runs. Observed traces on a
  CFL-chosen clock whose end is not a step multiple are checked against the
  solver's whole-step count instead of a rounded one.
- Submitting a job reports dimensional inputs given as bare numbers, such as
  a material density, an adaptivity frequency or a source position, with the
  units the solver will read each one in. `Project(missing_units=...)` picks
  what happens: `"warn"` (default) issues a `MissingUnitsWarning` with the
  table, `"error"` raises `MissingUnitsError` before anything is saved, and
  `"assume"` accepts the assumed units. `simulation.check_units()` and
  `job.check_units()` return the report ahead of time. The setting is saved
  with the project only when it is not the default; solver inputs and task
  fingerprints are unchanged.
- Solver warnings reach Python. When a run finishes, every site (local, SLURM,
  cloud) reads the warning files the solver writes under `results/_fs_run` and
  emits each distinct message once as the new `fs.SolverWarning` category,
  with its count and the tasks or operations that reported it, e.g.
  `... in layer: sediment (8 times in tasks 1-8)`. The same objects are kept
  as `RunResult.solver_warnings` (`message`, `code`, `count`, `sources`).
  Warnings left by an earlier attempt of a task are ignored; skipped and
  timed-out runs report none; failed runs report theirs before
  `RunFailedError`. Task fingerprints and output reuse are unchanged.
- Extension time lags are symmetric half lags, matching `HalfOffsets`:
  `HalfLags(control, count, origin, spacing)` correlates the incident field at
  `t - tau` with the adjoint field at `t + tau`, so each tap delays the
  scattering source by `2 * tau`. `HalfLags` replaces `Lags` (full source
  delay `lag = 2 * tau`); `Lags(...)` now raises with the migration.
  `HalfLags(c, n, origin / 2, spacing / 2)` gives the same taps as
  `Lags(c, n, origin, spacing)`; halve `lag_scale` too when `lag_penalty` is
  set. `ExtensionVector.to_xarray` names the lag dimension `tau` (seconds).
  Requests carry `half_lags`; solvers without the
  `imaging.extension.half_lags` capability (FS_v0.9.0 and older) receive the
  equivalent full-delay `lags` request until they are retired.
- Native transient shards (`fs-time-step-1`, `fs-time-steps-1`) from current
  solvers store real float32 samples without the real/imaginary axis and say so
  with `/value_kind = "real"`, halving their size. `TransientDataset.read`
  follows `/value_kind` and still reads older shards with a zero imaginary
  plane; results are unchanged.
- `traces.td(..., wavelet)` with a `SampledWavelet` treats the recording as
  a continuous signal and moves its spectrum onto the synthesis clock
  `1/(2*f_max)`, so trace amplitudes no longer depend on the wavelet's `dt`
  or `normalization`. Before, a `"dft"` wavelet sampled at `dt` gave traces
  `1/(2*f_max*dt)` times too large and an `"integral"` wavelet `2*f_max`
  times too small. Drop hand-applied corrections such as multiplying by
  `2*f_max*dt` (for example the `2*f_max*1e-3` factor for a 1 ms recording).
  Analytical wavelets such as `RickerWavelet`, `GainDelay`, `traces.fd` and
  exported source signatures are unchanged, as is a `"dft"` wavelet already
  sampled at `1/(2*f_max)`.
- `TimeFunction.sampled(wavelet, ..., taper=True)` tapers a recording whose
  first or last sample exceeds `1e-4` of its peak magnitude and warns which
  samples it changed; `taper=False` keeps the recording unchanged. The new
  `SampledWavelet.tapered()` applies the same taper explicitly: the shortest
  half-cosine ramp whose own slope and curvature stay within the
  recording's, setting the end sample to exactly zero. Acoustic volume
  injection and isotropic moments, which load the source's derivatives,
  accept end samples within `1e-4` of the peak instead of requiring exact
  zeros. Solvers without the matching change still require exact zeros, so
  such a nearly quiet end fails there.
- `LayeredModel` reads gridded surface and property coordinates that have no
  `units` attribute in the model's units for that axis. Plots in other axes
  units (kilometres by default) and `sample_uniform(axes_units=...)` place
  them correctly; before, they were compared by value. The 3D surface and
  borehole overlays also honour surface coordinates that carry units.
- `LayeredModel.plot(acquisition=...)` draws sources and receivers in the
  plot's `axes_units`, with surface-carpet receivers on their surface.
- Gridded properties hold their edge values outside the data span in any
  number of dimensions, as the solver does, so a 2D property in a
  surface-relative coordinate system no longer fails in `sample_uniform` and
  `plot`.
- `MeshManager.blending_rate` (default `None`, a number in `[0, 1]`) writes
  the solver's opt-in `Mesh/blending_rate`: the modal extension of curved
  element edges and faces, which lets their relief die out inside the element
  instead of being blended linearly across it. Unset, nothing is written and
  the solver keeps the linear blend.
- SLURM sites run a solver installation with the runtime it was built with:
  when the installation ships `runtime/env.sh` next to `FS_seismic`, jobs and
  `frequensolve site check` source it instead of loading the site `modules`
  and the partition's new `runtime_environment` table, so a GCC build of the
  solver no longer runs under the preset's Intel modules. Installations
  without the script keep the modules. `solver_runtime = false` always uses
  the modules; a profile that lists its own `modules` keeps them unless it
  sets `solver_runtime = true`. The Stampede3 `pvc` preset moves its Intel
  MPI runtime settings to `runtime_environment`; `KMP_BLOCKTIME = "0"` stays
  in its `environment`. `site check` prints the runtime in use.
- `SolverConfig` follows the solver's single `Solver/solver` selector:
  `SolverConfig(solver="auto", *, mode=None, tolerance=None, max_iter=None,
  precision="single", cycle="auto", pre_smooth=1, post_smooth=1, **extra)`.
  `solver` accepts `"auto"`, `"mumps"`,
  `"pcg"`, `"gmres"` (restart 5), `"gmres(N)"` with `N >= 1`,
  `"shifted_laplace"` and `"mr"` (transient); `mode` accepts `"fast"`,
  `"robust"` or `"memory"`. Only settings you set are written: `solver` is
  omitted when `"auto"`, and `mode`, `tolerance` and `max_iter` when `None`, so
  the backend defaults apply (`max_iter` no longer defaults to 300);
  `precision` is always written. Every other keyword, including the
  `shifted_laplace` options such as `laplace_shift`, passes through
  unchanged in `extra`. `cycle`, `pre_smooth` and `post_smooth` remain
  validated settings and can be updated on the config object. `solve_on` is
  deprecated: passing it, or `"final"`/`"all"` as the first positional
  argument, emits a `DeprecationWarning` and it is not serialized;
  `SolverConfig.from_fs` drops a saved `solve_on` silently. The positional
  `SolverConfig(solve_on, max_iter, tolerance, precision)` form raises
  `TypeError`; pass those settings as keywords. The solver now rejects the
  retired `galerkin_multigrid`, `fgmres_restart`, `fgmres`,
  `preconditioner_damping` and `preconditioner_fine_operator` options and the
  `"fgmres"` and `"direct"` selectors (use `"mumps"`). The knowledge catalog
  lists `solver_values` and `defaults.solver` in place of `solve_on_values`
  and `defaults.solve_on`, with `defaults.max_iter` now `null`.

- Local and SLURM sites read the solver backend's `--capabilities-json`
  operation catalog before using features older builds would silently ignore
  or reject. A job with an `extrapolate="hold"` control map fails with
  `SolverFeatureError` unless the backend lists
  `physics.control_map.extrapolate_hold`, and `kernel_derivative` normals with
  several directions fall back to one job per direction unless it lists
  `imaging.normal.kernel_derivative_directions`. Solver policy `off` skips the
  query.
- `TransientJob` rejects `shard_samples` or `rate_operator` on
  `output_schedule` when a `trace_schedule` is set; the solver configures
  traces from the trace schedule alone, so set them there.
- Persistent sessions can be reused across scripts.
  `site.session(reuse=project, linger="30m")` adopts a compatible session
  that the same user started with the same reuse scope and that no client is
  attached to, instead of queueing a new allocation; `share=True` also joins
  one in use. Only the user's own `FS_session` jobs recorded under the site's
  work directory qualify. `linger` (default 0) keeps the allocation that long
  once nothing is attached or running, so the context only detaches on exit;
  `session.release()` and `site.release_sessions(...)` end it and
  `site.sessions(...)` lists sessions. `site.attach_session(reuse=...)` adopts
  without queueing, and `PersistentAllocation` takes the same options.
- `SlurmSite.provision()` and `attach_allocation()` are deprecated in favor of
  `site.session(...)`. `provision()` now starts a persistent session (`tasks`
  ranks spread evenly over `nodes`) that `site.run`/`site.submit` in `"auto"`
  or `"attached"` mode and attached curvature use until `deprovision()` or
  `close()`; `attach_allocation(job_id)` reconnects only to a FrequenSolve
  session's allocation. The SSH-launched attached sweep is removed: on
  Stampede3 an SSH shell on a held node lacks the job's Slurm and module
  environment, so `ibrun` could not launch there. `compute_client`,
  `compute_host` and `run_compute`/`run_compute_cmd` are removed with it.
- Persistent sessions on GPU partitions export the partition environment, size
  workers by device memory and give each `ibrun` step's ranks the device under
  their slot. GPU placement runs through an `fs-gpu-place` wrapper file
  because TACC's `ibrun` re-splits launch arguments.
- Background checkpoints follow Sauce's `fs-background-state-2`: one HDF5 file
  per MPI rank (`"rank"`) or one file per task written by every rank
  (`"shared"`). The new site option and `site.toml` key `background_layout`
  (`LocalSite` and SLURM sites; default `"rank"`) reaches background-capturing
  linearize jobs as `fwi_operator.background_layout`
  (`FWIOperatorJob(background_layout=...)`); Sauce's `FS_BACKGROUND_LAYOUT`
  overrides it. `background_checkpoint_files`, `Backend.release_background`
  and the background budget cover both layouts and version-1 checkpoints, and
  `remove_result_files` on local and SLURM sites also removes the directories
  (`<stem>/generations/<run>/` and its parents) it leaves empty, never
  recursively. Consumers keep their non-required pin to the producer's rank
  count. Version-2 checkpoints need a matching solver; Sauce treats version-1
  manifests as a cache miss.
- Imaging reads Sauce's `fs-objective-linearization-5` states and reads and
  writes `fs-objective-vector-5` vectors: one manifest and one canonical HDF5
  file per task, with every dataset identified by its `fs-block-sha256-1`
  digest flattened to one axis (`f4` now supported) instead of whole-file
  SHA-256. Versions 3 and 4 are still read. Operator duals of a version-5
  state carry no partition and store values in the state's precision;
  `ObjectiveState.vector_options()` supplies a state's dual format, and
  `write_task_objective_vectors` gains `schema` and `dtype`. Version-5 states
  are no longer pinned to the linearize task's MPI rank count (Sauce rejects
  one only when its realized mesh differs), so sites size their consumer tasks
  normally; background checkpoints still prefer their recorded count, and
  `ObjectiveState.n_ranks` is `None` for states without a partition (version
  4 and current version 5). Manifest fingerprints hash floats exactly as
  Sauce's nlohmann/json prints them. Remote staging no longer re-uploads a
  state or vector (manifest and cache/data file) that a completed run on the
  same site wrote, and SLURM submissions upload operator inputs once instead
  of twice (`BaseSite.stages_job_inputs`). Control-registry manifests without rank
  descriptors (current Sauce) or their per-rank `file` entries are accepted.
  `objective_layout_fingerprint` is O(N log N) instead of quadratic in the row
  count.
- `NativeCurvature` deletes each operation's staged `input.h5` once its
  result is verified, unless the result has an HDF5 external link into it
  (warm-start factors link their unchanged `/modes`); a failed operation
  keeps its input. The optimizers pass the SDK's own objective,
  preconditioner and proximal adapters read-only views of their vectors and
  adopt the arrays they return (about 6 fewer model-sized allocations per
  L-BFGS iteration, 17 per Newton-CG iteration with 5 CG steps); user
  callables still receive private copies and their results are copied.
  With `scaling`, the physical-coordinate iteration records passed to
  callbacks rescale each vector on first access. Native proximal
  regularization rewrites a staged metric or bound file only when its content
  changes.
- `SeismicSimulation.save()` (called by every `job.save()`) skips rewriting
  the simulation JSON when the serialized content equals what the object last
  wrote and the file is unchanged since; inline `DepthProfile`/`GridParameters`
  coefficients made every job pay an O(controls) re-save. Remote staging
  copies one mapped simulation JSON per content and remote project
  (preserving its mtime, so rsync skips it) and scans input references
  without the coefficients. Job, task and compatibility fingerprints hash a
  saved JSON document once per file state.
- Added persistent SLURM allocation sessions with an allocation-resident
  scheduler, adaptive frequency workers, per-run cancellation and reconnectable
  run handles. Initialization, smoothing, packing and curvature share the same
  resource pool. `FWI.run(execution=PersistentAllocation(...))` owns a session
  through the complete inversion and releases it on exit; an open session may
  also be borrowed. Controller liveness is judged by an advancing heartbeat
  sequence on the client's monotonic clock (`heartbeat_timeout`, default the
  site's `scheduler_heartbeat_timeout`), never by comparing hosts' clocks;
  leases renew during uploads and tolerate clock skew. Owned sessions drain
  without `scancel` while the controller is alive (`cleanup_timeout=None` by
  default), and cleanup failures after successful work warn instead of
  discarding results. `FWI.run` saves the final result before releasing its
  allocation.
- `scheduler_heartbeat_timeout` now defaults to 300 seconds (was 60) for
  adaptive-scheduler batch runs and persistent sessions, and the starter site
  configuration writes 300: shared scratch filesystems can stall heartbeat
  writes for minutes. Explicitly configured values are honoured; a session
  whose window is below 120 seconds logs a warning when it starts.
- Persistent-session filesystem commands on the login node (session directory
  creation and the `mv`/`ln` that publish lease renewals, requests and
  commands) are bounded by the new `run_config.session_command_timeout`
  (default 120 s; also `site.session(session_command_timeout=...)` and
  `PersistentAllocation(session_command_timeout=...)`) instead of the 15 s
  solver identity-query bound, which failed sessions on slow work
  filesystems. A timeout or failure names the command and remote path instead
  of reporting "Enterprise HPC preflight could not verify operate allocation
  session".
- SLURM uploads and downloads retry stalls and SSH connection failures:
  `transfer_attempts` (site profile, default 3) attempts with a short backoff,
  after checking that the login connection still answers and switching to
  another live `~/.ssh/control` socket if it does not (the user's control
  master is never closed). `transfer_stall_timeout` (default 120 s) sets how
  long a transfer may make no progress; rsync now also passes it as
  `--timeout`, and rsync retries resume partial files. OpenSSH SFTP
  connection failures raise `ConnectionError` and control-socket status 255
  raises `SSHTransportError` (both subclasses of the previous `OSError` and
  `RuntimeError`).
- SLURM profiles can run on the scratch filesystem: `storage = "scratch"`
  (site profile or `SlurmSite(storage=...)`) moves the default `work_dir` from
  `$WORK/frequensolve` to `$SCRATCH/frequensolve`, and with it persistent
  session directories, heartbeat/status files and curvature mirrors. The
  default stays `"work"`. `work_dir`, `scratch_dir` and `tmp_dir` may start
  with a remote variable such as `$SCRATCH` or `${WORK}`, resolved once in the
  login shell, cached and logged; a `$` elsewhere in these paths is rejected.
- A dying session controller leaves a trace: it enables `faulthandler`, so
  fatal signals dump every thread's traceback to `controller.log`, and it logs
  an unhandled error's traceback before cleanup, so a failing final status
  write no longer hides the cause. Client statuses for a lost heartbeat, a
  failed controller or an ended Slurm job include the remote `controller.log`
  path (`session.controller_log`).

- Optimizer iteration records (`InexactNewtonIteration`) share the accepted
  model, gradients and steps as read-only views instead of copying five
  vectors per iteration; callbacks must copy a vector before modifying it.
  `NativeCurvature` deletes a staged BFGS history once its operation finishes
  (`NativeCurvature.retain(history)` keeps it for several operations). Native
  regularization caches key the optimizer vector by a parallel block digest
  without forming the full model. `CurvatureTransfer.refresh` and
  `NativeCurvature.refresh_curvature` accept Sauce's `symmetry_tolerance`;
  refreshed factors must report `hessian_asymmetry`, which the transfer
  provenance records.
- FWI checkpoints (`fs-imaging-fwi-checkpoint-2`) keep L-BFGS restart arrays
  as float64 HDF5 files in a bounded `<stem>.restart` directory instead of
  JSON metadata, writing each secant pair once; `fs-imaging-fwi-checkpoint-1`
  checkpoints are rejected. `minimize_lbfgs` reports `LBFGSRestart` states
  (`fs-lbfgs-restart-2`) that reference the optimizer's arrays; dict restart
  states are no longer accepted. A stage interrupted during its end-of-stage
  curvature/uncertainty factorization is finished on resume, and each stage
  factorizes at most once. Fingerprints identify arrays with at least 4096
  elements by their bytes, so large-array fingerprints change once.
- `LSRTM` runs native `Tikhonov` with CG for every `method` (no proximal
  jobs, no gradient job at the zero image, no final residual product). TV/TGV
  proximal iterations start from `1/lambda_max` (two power iterations) and
  stop relative to the initial proximal-gradient mapping, so they no longer
  depend on data or image units. CG is an in-house safeguarded PCG: a non-SPD
  preconditioner raises, nonpositive curvature stops with `status == -1`, and
  convergence on the last iteration counts. `info["jobs"]` and
  `info["background"]` report job counts and checkpoint reuse/misses.
  Background reuse also requires `site.supports_background_reuse`; the run
  deletes the checkpoint it created unless `keep_background=True`, evicted
  linearizations delete theirs, and `LinearizationCache.background_budget`
  bounds retained checkpoint bytes. `minimize_proximal_gradient` gains
  `initial_step`, `relative_tolerance` and `curvature_steps`. FWI requests
  receiver probes for `Diagonal(probes="receiver")`; patch FWI rejects them.
- Deferred the experimental HV and AWI objectives; removed their Python
  configurations and `ImagingProblem` adapters.
- Receiver linearization, JVP and VJP cover multiple groups sharing the same
  PDE solves; group adjoint loads are combined before solving.

- Added frequency-coherent time-reversal focusing objectives:
  `imaging.Focusing` (Gaussian lag window), `ImagingProblem.focus(...)` /
  `imaging.FocusingProblem` (a problem view `FWI` accepts, objective
  `1 - mean focusing ratio`) and `imaging.SourceAperture` for spatial softening
  with `strategy="linear"` (extended source) or `"pointwise"` (WEFT-style node
  energies). `Linearization` gains `simulated()`, `observed()`,
  `residual_sign`, `modeled_vjp(g, per_task=...)` and `vjp_tasks(r)`.
- Removed `TimeReversalFocus` and `ControlGradientJob(kind="focus")`: Sauce no
  longer provides the per-frequency `focus` workflow, whose energies were not
  focusing objectives. Use `imaging.Focusing`.

- Removed the old imaging/FWI job layer in favour of `frequensolve.imaging`,
  which is now re-exported from the root namespace (`fs.ImagingProblem`,
  `fs.Misfit`, `fs.FWI`, ...). Deleted without replacement aliases:
  `frequensolve.simulation.jobs.imaging` (`ImagingJob`, `LSRTMGradientJob`,
  `LSRTMNormalJob` -> `ImageKernelJob`; `Misfit`, `MisfitComparison`,
  `MisfitGroup`, `PreprocessHook` -> `imaging.Misfit`/`imaging.Preprocess`;
  `HDF5TraceStore`, `ObservedTraceDerivatives` -> `imaging.TraceStoreRef`;
  `ImageDatabase` -> `imaging.ImageSet`), `frequensolve.simulation.jobs.fwi`
  (`FWIProblem`, `ModelSpace`, `DataSpace`, `FrequenSolveJacobian`,
  `ImageSpec`, `build_imaging_job` -> `imaging.ImagingProblem`,
  `imaging.ControlSpace`, `imaging.DataSpace`, `imaging.Jacobian`,
  `imaging.ImageSpec`), `frequensolve.simulation.jobs.control_sensitivity`
  (`ControlBlock`, `ControlSpace` -> `imaging.ControlSpace`;
  `RTMControlSensitivityJob`, `BornControlSensitivityJob`,
  `TimeReversalFocusJob` -> `imaging.ControlGradientJob`),
  `SeismicSimulation.fwi/imaging_job/imaging`, and
  `frequensolve.model.representation.VariationalSmoothing`
  (-> `imaging.SmoothingConfig`). Execution sites now drive image and
  gradient products through the artifact catalog roles (`image`, `gradient`,
  `objective`, `state`, `objective_vector`, `extension`) and the job
  postprocess protocol: `site.fetch_image` accepts any job with
  `load_images()`, `fetch_outputs` fetches every postprocess role, and
  `site.submit` honours a job's `postprocess_only` class attribute (set on
  `imaging.SmoothJob`) so smooth jobs run only the `--smooth` step. The
  SLURM sweep templates take `postprocess_job` instead of `imaging_job`.
  `frequensolve.inversion` least-squares adapters accept any control space
  with `size` and `pack` (`ControlSpaceLike`).

- Current development targets the `v2`/`v2_sam` line.
- Expanded the public authoring API with symbolic property expressions,
  coordinate-aware remapping, attenuation configuration, layered-model and
  borehole helpers, and VTK output builders.
- Added simulation studies that materialize Cartesian products or explicit
  cases from named parameter choices with configurable simulation name
  templates.
- Added generic `frequensolve.load(...)` dispatch and strengthened project,
  simulation, job, trace-store, relocation, and HDF5 lifecycle handling.
- Refined acquisition, imaging, trace, and output contracts to match the
  current Sauce solver schemas, including encoded sources and nested trace
  shards.
- Added data-driven local and Slurm execution profiles, secure reusable HPC
  credentials and transports, resumable task planning, and adaptive scheduling.
- Added release-evidence-backed preferred Solver metadata plus
  warn/strict/off identity checks for local and HPC execution sites.
- Renamed `frequensolve.simulation.numerics_manager` to
  `frequensolve.simulation.solver`; direct imports from the old module path must
  be updated.
- Added the `hpc` optional dependency group; `parallel` remains an equivalent
  compatibility alias.
- Public Python docs are published through the `FrequenSol/cloud-amplify` docs
  application instead of the removed `docs/host` Terraform stack.
- CI verifies Python 3.10 through 3.14.
- Versioned the customer Cloud readiness contract to `2.0.0`; readiness now
  reports authoritative Solver Compute Unit availability and usage instead of
  the retired legacy compute-credit balance.

## 0.0.1

- Initial tagged FrequenSolve Python API baseline.
