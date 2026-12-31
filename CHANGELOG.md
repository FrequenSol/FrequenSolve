# Changelog

Notable changes to FrequenSolve should be documented here when a release is
prepared.

## 0.10.0 (unreleased)

This SDK release targets Sauce `v0.10.0`. When migrating a project, check
the units of bare numbers, the source strength and the integration rule.

- **Plain 2D sources.** The default out-of-plane length is now **1 m** for
  all point loads. The line density is the total strength divided by
  `line_length`. For the same total strength, forces and moments previously
  spread over 1 km now give 1,000 times the line density. Set
  `project.new_simulation(..., dimension=2, line_length=1 * u.km)` to retain
  that scaling. Acoustic volume injections and pressure monopoles already
  used 1 m. `AirgunSignature.acquisition` supplies the total volume rate.
  The setting applies only to plain 2D simulations.
- **Source representation.** Use `"force"` for a vector force. The spelling
  `"vector"` remains an alias. New Cartesian seismic forward jobs use
  compact Gaussian loads for eligible point sources in frequency sweeps
  and standard `TimeDomainJob` reconstruction. Widths adapt at each solve
  frequency. Explicit supports keep their dimensions. For a singular load,
  pass `point_source="dirac"`. Saved sweeps without a point-source policy
  retain their original singular loads. Imaging problems use the point loads
  of the observed forward job, or Gaussian loads for other data. Pass
  `point_source="dirac"` to `ImagingProblem` to keep singular loads.
- **Meshed materials.** Frequency-domain seismic solves with Gauss
  quadrature and automatic or CPU assembly now split integration at material
  cell boundaries, including meshed extensions. For the previous rule use
  `fs.Discretization(material_quadrature="wavefield")`. The default FWI
  sensitivity rule follows the chosen assembly rule.

- **Reusable model presets.** Start with folded layers, Marmousi or PREM
  through `fs.presets.models`. Use `fs.presets.properties` to work with
  individual velocity fields or the Püthe conductivity profile, and
  `fs.presets.topography.earth_relief()` for bundled geographic relief.
  Marmousi requires an explicit `download=True` on first use. Existing
  Earth constructors and saved projects remain supported.

- **More inputs follow the default units and reach the solver in them.**
  **Breaking for bare numbers** that relied on these per-input conventions:
  - `MeshManager.set_adapt(hmax=, hmin=, geometry_error=)` lengths are
    written with units; bare values were read as km.
  - Property expressions: a plain-number result carries the property's
    units, literals added to, compared with or selected against property
    values carry matching units, and coordinate symbols carry the axis
    default. Bare values were read in the solver's registered units
    (km/s, g/cm^3, GPa) or in nondimensional coordinates.
  - `ParameterizedProperty` with a bare reference: identity and inverse
    control coefficients are in the reference's units and converted with
    it. They were written unconverted, so 2000 m/s with `[100]` reached the
    solver as 102 km/s. Imaging installs its block values accordingly.
  - `RadialModel` lengths resolve in the simulation's default length at
    export instead of metres fixed at construction, and
    `add_inclusion(properties=)` values follow the property defaults.
    Bare `ModelSubdomain(fields=)` that an expression uses as a property's
    value are written in that property's units.
  - `reconstruct_azimuthal_pressure` and `read(delta_theta=)` read bare
    angles in the default angle (degrees) instead of radians; quantities
    keep their units instead of being stripped.
  - DAS gauge centres read bare fiber paths in the default length (were km);
    source and receiver coordinate files without units get the default length.
  - Source mechanism angles from `add_sources(mechanism=, defaults=)` and
    `SourceGeometry.points(mechanism=)` are read at export, in the
    simulation's default angle.
  - `SmoothingConfig(reference_wavelength=)` is a length in the default
    units and accepts quantities (bare values were km).
  - `NativeRegularization(fractional_scales=)` and
    `ReceiverBlockDiagonal(scales=)` read bare scales in the property's
    default units (the reciprocal for inverse blocks), accept quantities and
    convert to the block's units; bare scales were in the registered units.
  - `MeshParameters(limits=)` converts its bounds like other material bounds,
    `MeshAdaptationJob(smoothing_length=)` and illumination half-widths use
    the default length, and `HVAttribute` gains a unit-neutral `sigma`.
  - Lengths with units combined with bare depths in `SimpleSurface.perturb`,
    `Layer.perturb` and `sampling_grid`, and bare `Motion.frequency_acquisition`
    inputs, raise when exported under another default length instead of
    being silently rescaled.
- **`check_units` reaches more inputs.** It now reports bare receiver-carpet
  axes, coordinate files without units, encoded-source reference
  coordinates, VTK output grids and planes, `horizontal_spacing` mappings,
  transducer start angles, implicit-surface shapes, imaging control spaces
  (block spacing, limits, displacement and feasibility bands), misfit
  preprocessing, gradient tapers and windows, extensions, transfer and stage
  smoothing lengths, HV scales, illumination widths and HV-attribute
  coordinates. `ImagingProblem.check_units()` reports a problem's inputs.
- **Mesh generator bounds are global.** The solver meshes `l_bound`/`u_bound`
  as a box in the global frame and ignores a generator `system`, so a
  generator `system` other than `"global"` is now a validation and export
  error instead of being treated as that system's coordinates by the SDK.
- **Angles in cylindrical, spherical and geographic systems always carry
  units.** Every angular `CoordinateSystem` now writes `angle_units` (the
  default angle, degrees unless the project or simulation changes it, or the
  new `angle_units=` argument). Points, receivers, sources, grids, xarray
  property coordinates, wavefield output grids and planes, VTK grid targets,
  surface loadings, borehole radius profiles, source mechanisms and fiber
  angles write the unit of each component: a shared unit applies only to the
  axes of its dimension, a Pint quantity keeps its own unit, and a unit of the
  wrong dimension (`"m"` on `theta`, `"deg"` on `z`) raises naming the axis.
  The frame is taken from the coordinate system object, not its name, so
  renamed systems and reduced 2-D points work. `check_units` reports bare
  angle components under the default angle. Systems loaded from saved input
  without `angle_units` keep radians. Borehole radius profiles are written
  with `theta` and `z` dimensions (`azimuth`/`angle` and `depth` are renamed),
  `CartesianGrid` stores one unit per axis when axes differ in dimension and
  round-trips units and system through `as_xarray`/`from_xarray`, frame
  previews read angles in their units, and mesh generators reject angular
  systems, whose bounds the solver reads as lengths.
- **Jobs check that the solver reads per-axis units.** Before a run, a job
  whose inputs use an angular coordinate system needs a solver listing
  `units.tagged_quantities`, and a job with a `tensor_hat` units list or
  per-axis `tensor_bspline` units needs one listing
  `physics.control_map.axis_units`. Older solvers ignore those units, so the
  job now fails with `SolverFeatureError` instead of running with misplaced
  angles.
- **Material controls on angle axes write their units.** Hat, B-spline and
  tensor controls on `theta`, `phi`, `lon`, `lat` and the other angle axes
  now write an angle unit, so bare positions there are degrees (the default
  angle) instead of being read by the solver as radians. Each axis takes units
  of its own dimension and a mismatch such as `units="m"` on `theta` raises.
  Tensor controls that mix angle and length axes take one unit per axis
  (`units=("m", "deg")`) or Pint quantities per axis, and `axis_units` lists
  them. Controls loaded from files keep radians where their angle positions
  had no units. `check_units` reports bare angle positions under the default
  angle. Per-axis tensor units need a solver with the same change.
- **Model mesh bounds follow the simulation's default length.** Bounds from
  `LayeredModel.hex_mesh_generator()` and `tet_mesh_generator()` are re-read
  from the model's limits and depths when the simulation is exported or
  validated. A model that mixed bare and unit-tagged limits and depths under
  `Project(units={"length": "km"})` got a box with its bare values read in
  metres; it now meshes the box it serializes. Bounds you assign or edit are
  kept. A bare depth no longer takes the units of tagged depths, `z_limits`
  no longer mixes units, and `sampling_grid` counts samples correctly when an
  axis and the spacing use different units.
- **Receiver `strain_rate` validates wherever `strain` does.** Transient and
  frequency-domain jobs accept `strain_rate` and its component suffixes for
  every physics with strain receivers, as the solver samples them on the
  strain plan, so transient elastic DAS strain-rate jobs validate. Transient
  poroelastic jobs accept `strain`, and transient `anisotropic_acoustic` jobs
  accept `normal_stress`, `pressure_horizontal`, `pressure_axial` and
  `pressure` receivers.
- **Transient control sensitivities: focusing misfit and per-receiver
  windows.** `control_sensitivities["misfit"]` accepts
  `comparison="focusing"` with `focus_half_width` (seconds around zero lag),
  and time windows may name one-based `receiver_ids` with start and end
  vectors shared by all shots, or source-by-receiver matrices. The IDs list
  every acquisition receiver once, in any order; the job checks them against
  the acquisition's receiver count and the matrix rows against its source
  count when it is saved (fibers whose channels the solver places along the
  cable path are checked by the solver). Wasserstein comparison takes
  `transport_density="softplus"` (default) or `"signed_energy"`. Sites with
  a known solver catalog reject focusing, Wasserstein and `signed_energy`
  misfits that the solver does not list before the run.
- **Receiver components take `time_derivative`.** `ReceiverComponent` and
  `add_component` accept an integer power of the time derivative from -2 to
  2, which the solver already reads; the component's `units` then describe the
  differentiated measurement. Galerkin elastic and coupled receivers validate
  `strain`, and tensor fields validate their `_all` (all components) selector.
- Removed the `examples/` directory (`mixed_parameterizations_2d.py`,
  `meshed_controls_2d.py`); the tutorials are the runnable examples.
- **Default units are SI, set per project, and always written out.** A bare
  number for a dimensional input is read in the default unit for its
  dimension, from one table: `simulation.units.defaults`, else the new
  `fs.Project(units={"length": "km", "velocity": "km/s", ...})`, else SI
  (`fs.units.BUILTIN_DEFAULT_UNITS`: m, m/s, kg/m^3, Pa, ...; time and
  frequency are fixed at s and Hz). Angles are the one exception to SI: bare
  angles are degrees, and `Project(units={"angle": "rad"})` or
  `sim.units.defaults["angle"]` changes that. The project setting is saved with
  the project and reaches loaded and copied simulations;
  `sim.unit_defaults().table()` shows what is in effect. The SDK writes every
  resolved value into the solver input with its units, so the solver's own
  km / registered-unit fallbacks no longer decide anything. `check_units` and
  `MissingUnitsWarning` name the assumed unit and where it came from.
  **Breaking for bare numbers:** inputs that used to read bare values in km
  (model limits, depths, mesh bounds and sizes, gradings, source and receiver
  coordinates, fiber lengths, receiver-array offsets, borehole radii, RBF
  surfaces, coordinate-system origins, output planes and grids), in the
  solver's property units (`vp` km/s, `rho` g/cm^3, moduli GPa, viscosity cP,
  `kappa` darcy, `sp` s/km) now read them in SI. Bare angles keep their old
  meaning, degrees (dips, strikes, fiber `angle`, borehole sector and crack
  angles, transducer `start_angle`); bare anisotropy angles `phi` and `theta`
  and `Motion(rotation_angles=...)`, which were radians, are now degrees too.
  Bare borehole `add_sector`/`add_radial_crack` angles and `Motion`
  `rotation_angles` are kept and read in the simulation's default angle at
  export, like bare lengths; bare sector and crack angles are checked
  against the quadrant seeds then rather than when added.
  `dipping_plane_2d`/`_3d` dip and strike and
  `CircularTransducerArray.acquisition()` build geometry when called, so they
  read bare angles in the defaults in scope then: wrap the call in the new
  `with fs.using_unit_defaults(project):` to use a project's. Exporting such
  geometry under a different default angle raises `ValueError`. Pass `Project(units={"length": "km", "velocity": "km/s", "density":
  "g/cm^3", "pressure": "GPa"})` to keep km-based scripts, or give the values
  Pint units. Inputs given as quantities are unchanged. Simulations saved
  before this change load with their old meaning automatically: a simulation
  file without the SDK's new `<name>.fsmeta` metadata reads its
  bare numbers in `fs.units.LEGACY_DEFAULT_UNITS` (lengths km, velocities
  km/s, densities g/cm^3, pressures GPa, angles deg) ahead of any project or
  simulation default, bare material properties in the solver's registered
  units (`phi`/`theta` radians), and the fields that were SI then
  (coordinate-system origins, borehole fluid interfaces, linear-slip
  stiffnesses, borehole wall sizes) in SI. Receiver coordinates written in the
  then `units.defaults["length"]` keep those units, saved `Motion` paths stay
  metres and radians, and saved output requests pass to the solver as
  written. Bare coordinates in an angular coordinate system raise
  `LegacyUnitsError`, since their lengths and angles cannot be told apart.
  Saving such a simulation writes every value with its units and the
  metadata, so it loads as a current file afterwards; until it is reopened,
  bare numbers added to it read in the legacy table too (`check_units()`
  reports them with source `"legacy"`). A property with a material control is written
  in the solver's property units (km/s, g/cm^3, GPa): its bare reference is
  read in the default units and converted, and its control coefficients are
  read in those solver units, until the solver optimizes controls in authored
  units.
- **Imaging inputs follow the default units too.** Bare lengths in imaging
  controls and workflows are read in the simulation's default length (m unless
  `Project(units=...)` says otherwise) instead of km or a fixed metre:
  `DepthProfile`/`GridParameters` spacings and extents, interface
  displacements, source-position controls, `ControlVector.to_grid` grids
  without units, `SourceAperture` offsets and bounds, half-offset and
  `Extension(offset_scale=...)` values, `Transfer`/mesh smoothing lengths,
  source tapers and spatial windows, mesh exports, HV coordinates and HV
  `scale` (pressure), and the distances and velocities of `Preprocess`
  hooks (`offset_taper` `d0`/`d1`, `scholte_notch`, `slow_velocity_mute` and
  `slow_velocity_pass`), which are now written with their units. Material
  control `limits=` are converted into the block's units: a bare limit is in
  the property's default units, a quantity keeps its own, and the block is in
  the reference's own units or, for a bare reference, the solver's registered
  units (km/s, g/cm^3, GPa). Limits given in different units than the
  reference were compared as raw numbers before.
- **Solver inputs carry their units for every dimensional value.** When the
  solver's capability catalog lists `units.tagged_quantities`, the SDK writes
  the values Sauce used to read in fixed units as `{"value", "units"}`: mesh
  adaptation frequencies, PML `cfs_frequency`, job `f_list`, transient start,
  end, time step, alignment, mass damping, PML sizing frequency, `f_0`,
  `fit_band`, output intervals and times, time-function delay, frequency,
  width, `dt` and `t0`, point-source `f_max`, source and receiver motion
  times, positions and rotation angles, surface-pressure frequencies, time
  origin and step, convolution-filter `dt`, fracture and borehole fluid
  constitutive values, linear-slip stiffnesses, borehole sector and crack
  angles and attenuation frequencies. Bare numbers in an angular coordinate
  system are written with one unit per axis. Older solvers get the same values
  as bare numbers in the units they read.
  Saving an unchanged project, simulation or job after a run keeps the form
  the run wrote, so its results stay current.
- **Explicit regularization weights on finely-authored blocks change
  meaning.** The solver now keeps material control vectors in the units their
  property is authored in, not always in its registered km/s, g/cm^3 or GPa.
  For a block authored in finer units (m/s, kg/m^3, Pa), whose values are
  larger by a factor `r` (1000 for m/s against km/s), an explicit Tikhonov
  `alpha` therefore acts `r**2` more strongly and an explicit TV or TGV
  weight `r` more strongly. Divide explicit weights by `r**2` (Tikhonov) or
  `r` (TV/TGV) to keep a tuned regularization.
  `NativeRegularization(fractional_scales=...)` and `ReceiverBlockDiagonal`
  `scales` are likewise in the block's units: a kg/m^3 density block needs
  `{"rho": 2000.0}`, a bare-authored one (written in g/cm^3) `{"rho": 2.0}`.
- Wavefield reconstruction inversion runs through the ordinary imaging
  workflows: `problem.wri(penalty=1, scale=None, curvature=None,
  formulation="centered", data_scale="auto")` returns an
  `imaging.WRIProblem` that `im.FWI` and `im.Stage` accept like the problem
  itself. `penalty` is the dimensionless weight of wave-equation violations
  relative to the data misfit: `1` makes the two terms equal at the starting
  model, larger values move towards FWI, so continuation increases it
  (`Stage.bands(..., penalty=[0.1, 1, 10])`; `None` keeps the previous
  stage's). The scale behind `penalty=1` (Sauce's data weight, which is
  `scale / penalty`) is calibrated once per problem with a few
  objective-only jobs at the starting model, shared by all stages, stored with
  the observed energies and recorded in FWI checkpoints; `wri.calibration`
  reports its cost and `scale=` skips it. `lin = wri.linearize()` gives
  `lin.value`, `lin.gradient`, `lin.report` (PDE/data split, relative data
  residual, per-frequency values), `lin.normal` (a SciPy `LinearOperator`) and
  `lin.diagonal()`; each action is one job over all frequencies.
  `wri.balance([0.1, 1, 10])` reports the PDE/data split per penalty at the
  current model. Unsupported misfits, controls, preprocessing and receivers
  are rejected before any job runs.
- `FWIOperatorJob` (and with it every `ImagingProblem` gradient, JVP, VJP and
  normal action) requests `sensitivity_quadrature="wavefield"` by default, so
  `J.H` and `J` use the same integration points, including any material
  intersections. The same holds for `"auto"` on FWI operators.
  RTM images can also use nodal tensor sampling.
- `diff_gathers(..., stack="vertical")` labels the shared receiver axis once
  under the bottom panel and the time axis on every panel, and defaults to a
  (10, 9) figure, so each panel is as wide as side by side. `plot_gather` and
  `diff_gathers` take `receiver_coord=` and `time_units=`.
- `plot_vtu` frames part of a model with `bounds=` (in the file's coordinate
  units, metres, or as Pint quantities; cells reaching into the window are
  kept whole) and stretches depth with `vertical_exaggeration=`; it overlays
  labelled `points=` and a panel `title=`, sets `clim_percentile=` colour
  limits by area (`fs.vtu_clim` shares them across panels), keeps field
  keyword arguments off the `show_edges` overlay (`edge_kwargs=`), and never
  closes a `plotter=` passed in. `read_vtu`/`plot_vtu` read `.pvtu`, `.vtr`
  and `.pvtr` files; 2D grids are shown in the x-depth view whichever plane
  the file uses.
- Extension (FWIME) inner fits scale their damping automatically.
  `Extension(...)` defaults to `damping="auto"`: at the start of each stage the
  solver estimates the largest eigenvalue `rho` of the inner normal `B^H W B`
  (a Lanczos iteration of at most 20 normal products) and sets
  `lambda = relative_damping * rho` with `relative_damping=1e-3`. `lambda` is
  frozen for the stage, stored under `<workdir>/extension/` and in FWI
  checkpoints, and reported by `.inner_damping`. Default tolerances are now
  `1e-3` relative (extension fits and Schur responses) with at most 200 CG
  iterations (was 100); `require_convergence=False` warns and returns the
  fixed-coefficient gradient instead of raising. Auto damping needs the solver
  capability `imaging.inner_fit.relative_damping`; pass a number for older
  solvers.
- **Breaking:** a numeric `Extension(damping=...)` is now `lambda` in
  `B^H B + lambda I` (objective `+ lambda/2 ||x||^2`). It used to be an
  amplitude that entered squared; pass the old value squared (`damping=0.1`
  becomes `damping=0.01`). `ExtensionSolveReport.damping` reports `lambda` as
  well.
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
  before any job runs. Observed traces on a CFL-chosen clock whose end is not
  a step multiple are checked against the solver's whole-step count instead
  of a rounded one.
- Transient FWI takes coupled acoustic-elastic physics and `pml:fixed` layers
  on solvers that advertise `imaging.transient.fwi.<route>.<physics>` and its
  `.pml` entry (route `implicit` or `explicit`; physics `acoustic`, `elastic`
  or `coupled`): explicit `central_difference` and `rk4`
  (coupled: `central_difference` only), implicit `newmark` and
  `generalized_alpha` with `rho_infinity=1`, and acoustic `gauss`/`radau`.
  `imex4`, sponges and impedance terminations stay rejected. Solvers without
  these entries keep the earlier limits (acoustic or elastic; a PML only on
  implicit acoustic Newmark, Gauss or Radau). `capabilities()` and sites with
  a known catalog raise before any job runs, naming the missing entry and what
  works instead; `TransientJob(control_sensitivities=...)` accepts coupled
  physics.
- Submitting a job reports dimensional inputs given as bare numbers whose
  units nothing declared, such as a material density or a source position
  in a dimension the project and simulation set no default for, with the
  built-in units the solver will read each one in. Bare numbers read in a
  declared default (`Project(units=...)`, `simulation.units.defaults`) and
  times and frequencies (always s and Hz) are not flagged, so a project that
  declares its units needs no `"assume"` and still hears about a dimension
  it left out. Material values that are implausible in SI (wave speeds
  below 20 m/s, densities below 25 kg/m^3 and the like) make the table name
  the km, km/s, g/cm^3 units bare numbers had before 0.10.0 and the
  `Project(units=...)` that declares them. `Project(missing_units=...)` picks
  what happens: `"warn"` (default) issues a `MissingUnitsWarning` with the
  table, `"error"` raises `MissingUnitsError` before anything is saved, and
  `"assume"` accepts the built-in units. `simulation.check_units()` and
  `job.check_units()` list every bare input ahead of time;
  `report.undeclared` holds the ones the setting applies to. The setting is
  saved with the project only when it is not the default; solver inputs and
  task fingerprints are unchanged.
- Model authoring takes tabulated depths with units directly:
  `model.add_surface(name="dome", x=x, depth=depth)` with Pint arrays, or
  `fs.depth_curve(x, depth)` for any depth or aperture `DataArray` (also
  fracture `depth=`/`gap=`). `model.sampling_grid(10 * u.m)` returns the
  zero grid that `layer.perturb(..., grid=...)` needs for a constant property,
  which now raises a clear error without one.
- `MeshManager.set_adapt` names its guided-wave sizing options: `scholte=True`
  and `gravity_surface=True` (or mappings with `enabled`, `lower_bound`,
  `normal`, `tangential`), and `krauklis=` / `stoneley=` grading mappings,
  sent as `Mesh/adapt/<name>` and checked against the keys the solver reads.
- `TimeFunction.as_wavelet()` turns a Ricker, Gaussian or sampled source
  function into a wavelet for `time_domain(wavelet=...)`; Ricker and Gaussian
  spectra are evaluated exactly at real and damped frequencies.
  `TimeIntegration.dt_quantity` gives the step as a Pint quantity, and a step
  chosen from `period_error`/`window_error` is no longer reported as a bare
  input by `check_units`, so `dt=gauss.dt` can be passed on as is.
- An `InterfaceParameters` block takes its id from its `ControlSpace` key like
  every other block: `ControlSpace(salt=InterfaceParameters("salt_boundary"))`
  is `model.salt` in `space.sizes`, not `model.salt_boundary` (an explicit
  `id=` or a control id already on the surface still wins).
- `ReflectivityField` takes the layer by name and the chart axis by
  coordinate name, inferring it from the field name:
  `ReflectivityField("ip", layer="sediment", basis="vp")`. Integer indices
  keep working.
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
- SLURM jobs and `frequensolve site check` no longer fall back to the site
  `modules` when a solver installation's `runtime/env.sh` exists but cannot be
  read, or when the installation's `FS_seismic` cannot be reached: a shared
  file system that has dropped off a compute node used to start the solver
  under modules it was not built for (for example, a missing
  `libmkl_intel_lp64.so.3`). They now look again for up to 30 s and then stop
  with `FrequenSolve: cannot read the solver runtime ...` or `cannot reach the
  solver ... on <node>`. Installations that ship no runtime script still use
  the modules.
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
- Replaced the first experimental HV and AWI objective configurations and
  their `ImagingProblem` adapters. Both objectives are available again as
  experimental views: `problem.awi(im.AWI(...))` (band-coupled adaptive
  waveform inversion) and `problem.hv(im.HV(...))` (native receiver-line HV,
  with `FS_ENABLE_HV=1` solvers); see the imaging guide.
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
- FrequenSolve no longer uses Gmsh, and the `meshing` optional dependency group
  is removed. `RadialModel.mesh(path)` writes only the native curved seed
  (`sectors`, `core`, `core_radius`; four sectors by default) and leaves the
  resolution to adaptive refinement; `element_size` and `curvature_points` are
  gone. The seed covers 2D models with concentric circular layers. For a 3D
  pipe or elliptical layers, attach a mesh made elsewhere with
  `MeshManager(file=...)`; `RadialModel.mesh` raises with that advice.
- `RadialModel.add_inclusion` no longer takes `fitted` or `physics`. An
  inclusion changes its host layer's properties inside the disk or sphere,
  keeps the host's physics and adds no mesh entities.
- `EikonalJob` and `EikonalConfig` accept an optional `mesh` section with
  `aspect_limit` and `speed_variation`, the frequency-independent sizing Sauce
  applies before an Eikonal solve.
- RWI (`ImagingProblem.rwi`) is disabled for now: calling it raises
  `NotImplementedError`, and `RWIProblem`/`RWILinearization` are no longer
  exported from `frequensolve.imaging`. It will return after its inner fit
  is reworked.

## 0.0.1

- Initial tagged FrequenSolve Python API baseline.
