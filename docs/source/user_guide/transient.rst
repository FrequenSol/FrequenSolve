Direct time-domain simulation
=============================

``TransientJob`` advances acoustic pressure, elastic displacement, poroelastic
solid/fluid displacement, or coupled acoustic–elastic waves in physical time. ``TimeDomainJob`` retains its harmonic
sweep and reconstruction API. A transient job defaults to one solver task containing all encoded sources.
For acoustic angular sweeps, ``n_modes`` creates one task per mode. Both use
native time samples with no frequency packing step.

For an existing Cartesian 2D/3D or axisymmetric 2D simulation ``sim``,
``TransientJob`` supplies unset Galerkin and lossless attenuation settings as
job-specific simulation overrides. Explicit settings are preserved and incompatible choices
are rejected. Set a physical bandwidth using ``time.f_max`` or an existing
``mesh.adapt.f_adapt``:

.. code-block:: python

   import numpy as np
   import frequensolve as fs

   u = fs.ureg
   snapshots = fs.TimeOutput(times=[0.3, 0.5, 0.75])
   job = fs.TransientJob(
       "pulse",
       sim,
       time=fs.TimeIntegration(start=0, end=1, dt=fs.Q_(1, "ms"), f_max=30),
       source=fs.TimeFunction.ricker(frequency=10, delay=0.3),
       outputs=fs.TraceOutput(schedule=snapshots),
       checkpoint=fs.CheckpointSchedule(stride=100),
   )
   job += fs.WavefieldOutput(
       name="pressure", field="pressure",
       schedule=snapshots,
       grid=fs.CartesianGrid(
           x=np.linspace(0, 1, 81) * u.km,
           z=np.linspace(0, 0.5, 41) * u.km,
       ),
   )
   job.save()
   result = site.run(job, check=True)  # a configured LocalSite, SlurmSite or AWSSite

If mesh adaptivity is unset, ``time.f_max`` creates it with
``elems_per_wave=2`` and ``order=2``. Existing mesh settings are retained; only
an unset ``f_adapt`` is filled from ``f_max``. A source peak frequency is never
used to guess bandwidth. The shared ``sim`` remains the authored definition;
``job.effective_simulation`` shows the merged runtime settings. Inferred settings
are resolved when exporting, so jobs sharing a simulation can use different
``time.f_max`` values without overwriting one another. An explicit job override
has precedence over both the simulation setting and the inferred default:

.. code-block:: python

   job.override_simulation({"Mesh/adapt/f_adapt": 5.6})

The same mapping can be supplied as ``simulation_overrides=...`` when constructing
the job. It serializes inside ``simulation.overrides`` in a Sauce File reference.
Assign a complete transient attenuation law with its physical fitting band:

.. code-block:: python

   model.attenuation = fs.AttenuationConfig(
       "gsls",
       f_ref=10 * fs.ureg.Hz,
       f_min=10 * fs.ureg.Hz,
       f_max=200 * fs.ureg.Hz,
   )

Choose ``f_min`` and ``f_max`` to cover the source spectrum. The fitting band
must include ``f_ref``, the frequency at which the model velocities apply.
It defaults to 10 Hz. The ``f_max`` on ``TimeIntegration`` controls the
transient bandwidth independently.

Layer properties supply ``Qp`` and ``Qs``. GSLS applies to Cartesian 2D/3D and axisymmetric 2D acoustic,
elastic and coupled transients; axisymmetric elastic and coupled models relax the
hoop strain of azimuthal mode 0 only, and axisymmetric PML layers stay lossless.
Kjartansson is a frequency-domain law: a transient job with a Kjartansson model runs
without attenuation and validation reports a ``model.attenuation.ignored`` notice, so
one model file serves frequency-domain and transient jobs.

Waiting for a transient job on a local or SLURM site displays completed/total
time steps and an estimated finish time once a measured step rate is available.
Sauce publishes a small ``progress.json`` at roughly 5% increments, independent
of field/trace output cadence; intermediate steps perform no progress-file I/O.
Restart estimates use only advances performed after loading the checkpoint and
exclude setup time. Estimates assume similar cost per step and do not include
final output/teardown work. Angular-mode jobs sum step counts across tasks and
show an estimate once every unfinished task has a measured rate. Older solver
builds show "waiting for solver progress" until completion.

Use ``field="displacement"`` for elastic wavefields. A scalar receiver
component measuring displacement also needs a direction, for example
``ReceiverComponent(name="ux", field="displacement", direction=[1, 0])``.
Receiver geometry and source
strengths stay in ``sim.acquisition``; its spectral source signatures are not
used by this workflow. All encoded sources must fit in one acquisition batch.
``f_adapt`` is the highest frequency the mesh should resolve and serializes as
``Mesh/adapt/f_adapt``. Choose it for the source bandwidth; ``f0`` remains the
nondimensionalization reference. A fixed timestep advances to the last full step
at or before ``end``. Use ``actual_end`` on the resolved integration to inspect
the time reached.
Average-acceleration Newmark has no explicit element-crossing CFL bound for
the linear wave system. Choose the timestep by halving it and comparing
arrival times, phase and amplitudes over the full interval of interest.
The source bandwidth, dispersive guided waves and accumulated phase error
can require substantially more samples per cycle than a stability argument
would suggest. A fixed ``dt`` is preserved when scheduling outputs.

Time inputs accept plain seconds or Pint quantities, including ``start``,
``end``, ``dt``, source ``delay``/``width``, and output ``times``/``interval``.
Frequency inputs accept plain hertz or quantities such as ``fs.Q_(0.03, "kHz")``.
Stored configurations use seconds and hertz. To refine a frozen configuration, use
``refined = job.time.with_dt(job.time.dt / 2)``. More general edits use
``job.time.replace(end=2)`` or ``job.time.replace(window_error=0.01)``. These helpers
reconcile resolved selectors: an explicit ``dt`` clears error targets, and an
error target recomputes ``dt``. For fitted Gauss and Radau schemes, changing ``dt``
refits the same physical frequency or band. Use these helpers instead of ``dataclasses.replace``.


Convolution arrays
------------------

``ConvolutionFilters`` defines real causal FIR coefficients for native transient
source and receiver beam forming. Tap ``k`` multiplies the input at
``t - k*dt``; coefficients are dimensionless and there is no implicit ``dt``
factor. Existing real encoding weights multiply the filters. Complex weights,
frequency-dependent source weights, and receiver spectral responses are rejected
by transient acquisition validation.

.. code-block:: python

   import numpy as np

   # One source beam: fire source 0 immediately and source 1 two samples later.
   source_taps = np.zeros((1, 2, 3))  # encoding, physical source, tap
   source_taps[0, 0, 0] = 1
   source_taps[0, 1, 2] = 0.8
   sim.acquisition.source_encoding = fs.SourceEncoding.filtered(
       source_taps, dt=0.001, names=["transmit_beam"],
   )

   # One pressure beam from two sensors; apply different causal filters.
   receiver_taps = np.zeros((1, 1, 2, 3))  # encoding, component, receiver, tap
   receiver_taps[0, 0, 0, 2] = 1
   receiver_taps[0, 0, 1, 0] = 1
   device = fs.EncodedReceiver(
       components=[fs.ReceiverComponent(name="p", field="pressure")],
       filters=fs.ConvolutionFilters(receiver_taps, dt=0.001),
       encoding_names=["receive_beam"], reduction="sum",
   )
   sim.acquisition.add_receiver_group("beam", device, [[0.2, 0.3], [0.4, 0.3]])

Set the job integration timestep to the receiver filter ``dt``. Receiver filters
advance on every accepted step even with sparse trace output. Pre-start receiver
samples are zero; extend the simulation end time to record a delayed tail.
Source filters sample the common ``TimeFunction`` at delayed integration-stage
times and may use a different ``dt``. Derivative source channels use the same
delays. Arbitrary real FIR taps allow tapering, fractional-delay approximations,
and pulse shaping; use a common added delay when a beam design needs advances.

Source spatial loads are cached per contributing physical source, while each
encoded beam retains one solver RHS. Sparse source filters skip zero taps;
dense banks use batched BLAS contractions with reusable buffers and omit inactive
derivative columns. Receiver banks automatically select sparse accumulation,
grouped direct sums, or partitioned FFT tails according to filter density and
length. FFT tails add no signal delay and use precomputed plans and spectra.
There is no whole-trace buffering or per-step FIR allocation.

Short and sparse receiver filters retain only pending beam outputs, with history
proportional to beam channels, source RHS count, and maximum active delay.
Long dense filters also retain bounded local sensor/channel input rings and FFT
workspaces, trading memory for faster convolution. Storage is independent of the
number of simulation steps. Receiver sample buffers are reused between steps.
``filters.apply(samples)`` provides offline matrix convolution with the full tail
for three-axis banks; ``filters.frequency_response(frequencies)`` evaluates their
complex response for design and verification.

Filters are serialized into the acquisition HDF5 store. Receiver FIR checkpoints
retain pending outputs and partially filled FFT input blocks, and require the
same receiver definition and MPI partition on restart. MPI reductions operate on beam outputs only when those outputs are
written.
Use dense receiver sampling with ``sum`` or ``mean`` reduction. Filtered acoustic
isotropic moments with GSLS relaxation are currently rejected; pressure-monopole
and elastic forcing use the normal transient paths. Native FIR operators are
available for forward ``TransientJob`` runs; they are not time-domain adjoint
operators and cannot be used in frequency-domain jobs.

Integration scheme and temporal accuracy
----------------------------------------

Select a collocation method with ``scheme="radau"`` or ``scheme="gauss"``
and the desired ``order``. With only an order, FrequenSolve resolves the
method as follows.

.. list-table::
   :header-rows: 1

   * - Order
     - Method
   * - 2
     - Average-acceleration Newmark
   * - 3 or 4
     - Radau-3 (legacy order-4 alias)
   * - 5 or 7
     - Radau-5 or Radau-7, respectively
   * - 6 or 8
     - Gauss-6 or Gauss-8, respectively

Omitting both selectors chooses Radau-3. Use ``scheme="gauss"`` for Gauss-4.

Use ``scheme="generalized_alpha"`` with an explicit ``dt``, ``period_error`` or
``window_error`` for second-order implicit stepping on the CPU. ``rho_infinity`` controls high-frequency
damping and defaults to 0.8. Choose 1 for average-acceleration coefficients,
as required with stretching PML or GSLS. The scheme also supports reduced
fracture carriers and checkpoints with the same spectral radius.
All of the collocation methods accept an explicit timestep or a phase-error
target. For example:

.. code-block:: python

   time = fs.TimeIntegration(0, 5, dt=0.01, scheme="radau", order=5)
   time = fs.TimeIntegration(0, 5, scheme="gauss", order=8,
                             f_max=40, window_error=0.05)

Radau-3 and Gauss-4 use one complex solve per step. Radau-5 and Gauss-6
use one complex solve and one real shift. Radau-7 and Gauss-8 use two
complex solves. All retain a real accepted state. Radau damps high-frequency
modes. Compare amplitudes after halving the timestep if damping in the signal
band matters. The timestep targets measure phase error only.

The three- and four-stage methods require a Sauce build supporting the
selected order and fixed monolithic second-order physics. They support
stationary sources with a shared time function, checkpoint/restart at the same
order and method, and acoustic, elastic and low-frequency Biot PML within
the backend's physics restrictions. Cartesian acoustic, elastic, and coupled
acoustic–elastic jobs support GSLS with all three- and four-stage methods.
Axisymmetric elastic relaxation
requires azimuthal mode zero. Device history support depends on the material,
boundary, and backend. ``Solver/gpu_history_fallback=true`` allows unsupported
histories to run on the host while the shifted linear solves run on the GPU.
Use Radau-3 or Gauss-4 for source motion.
For the two-stage methods, SYCL supports resident field and history updates
with MPI and restart. Metal supports complex stages and resident GSLS.
Select a complex Krylov solver for collocation.

**Fitting a signal band at fixed dt.** Set ``fit_band=(low_hz, high_hz)``
to minimize the largest absolute temporal phase error over the band. Both
endpoints accept Hz or Pint frequency quantities. Sauce chooses the fitted
coefficients once and reuses the same number of stage solves per timestep.

.. code-block:: python

   time = fs.TimeIntegration(0, 2, dt=0.005, scheme="gauss", order=6,
                             fit_band=(10, 40))
   print(time.estimated_band_error)  # Worst accumulated phase error in radians
   tone = time.replace(f_0=25)       # Fit one frequency instead
   finer = time.with_dt(0.0025)      # Refit the same physical band at the new dt

A positive ``f_0`` selects the single-frequency case. Gauss-4 retains its
original phase fit. All Gauss and Radau orders support either selector with
an explicit timestep. The upper frequency must be below Nyquist. Gauss
preserves the amplitude of undamped modes. Radau damps them, and Radau-3
can retain phase lag even at the target frequency near Nyquist. Compare
amplitudes when choosing a timestep for long Radau runs.

``estimated_band_error`` measures the fitted temporal response over the whole
run. With ``f_max`` specified, ``estimated_window_error`` still reports the
signed error at that frequency. Fitting a band or tuning higher orders
requires a Sauce build that supports these inputs.

Instead of ``dt``, specify one of two harmonic phase-error targets:

.. code-block:: python

   # At most 0.1% phase lag per period at the highest resolved frequency.
   time = fs.TimeIntegration(
       start=0, end=5, order=4, f_max=4, period_error=0.001,
   )

   # At most three degrees of accumulated phase lag over the whole window.
   time = fs.TimeIntegration(
       start=0, end=5, scheme="radau", f_max=4,
       window_error=fs.Q_(3, "degree"),
   )
   # Equivalent angle units are accepted; a plain number means radians.
   time = fs.TimeIntegration(
       start=0, end=5, order=4, f_max=4, window_error=0.05,
   )
   print(time.scheme, time.order, time.dt, time.steps)
   print(time.estimated_period_error, time.estimated_window_error)

``period_error`` is dimensionless: the numerical phase lag divided by the
physical phase advance over one period, not a percentage value. ``window_error``
is an accumulated phase lag in radians, or a scalar Pint quantity in radians
or degrees (including quantities from another Pint registry). Internally it
is normalized to radians. For a duration ``T`` and frequency ``f_max``, the
window estimate equals the period estimate multiplied by ``2*pi*f_max*T``.

Specify exactly one of ``dt``, ``period_error`` or ``window_error``. The error
selectors require an explicit positive ``f_max`` in Hz; no frequency is inferred
from the source peak or from ``f0``. It can match the mesh's ``f_adapt`` bandwidth.
Selection uses the exact harmonic amplification phase for the chosen scheme,
rounds the step count upward, and sets ``dt=(end-start)/steps``. It also enforces
at least two samples per highest-frequency period. This is fixed-step selection
performed once before submission, not runtime adaptivity. Custom Newmark
coefficients require explicit ``dt``. Generalized-alpha selection uses its
``rho_infinity``.

For a five-second window with ``f_max=4`` and ``window_error=0.05``,
Radau-3, Radau-5 and Radau-7 select 219, 78 and 43 steps, respectively.
Gauss-4, Gauss-6 and Gauss-8 select 171, 67 and 40 steps.
Average-acceleration Newmark selects 1,818 steps.
These are undamped
harmonic temporal-dispersion estimates, not bounds on total wavefield error:
spatial discretization, iterative solves, source sampling, attenuation and PML
introduce other errors. ``estimated_period_error`` and ``estimated_window_error``
are available when ``f_max`` and ``dt`` are known, for every implicit and explicit
scheme; they return ``None`` for a CFL-selected explicit step before the run,
for an unstable step, or for an implicit step above the two-samples-per-period
limit. A negative value is a phase lead, as for central differences.

``TimeIntegration.amplification(steps_per_period)`` returns the complex factor
``lam`` by which one step multiplies an undamped oscillation with that many
steps per period (exact value ``exp(2j*pi/N)``), using the scheme's own
coefficients; it is NaN where the step is unstable. The phase error per period
is ``1 - np.angle(lam) * N / (2*pi)`` and the amplitude lost per period is
``1 - np.abs(lam)**N``:

.. code-block:: python

   N = np.geomspace(2, 100, 200)
   lam = fs.TimeIntegration.implicit(0, 1, 0.01, scheme="radau").amplification(N)
   phase_error = 1 - np.angle(lam) * N / (2 * np.pi)
   amplitude_loss = 1 - np.abs(lam) ** N

Saving a job retains the selection target in frontend ``time_selection``
metadata. Sauce receives the resolved method, timestep and any requested
fitting frequency or band in ``Time``.
Output times must still align with the chosen grid; use a step-based ``stride``
when allowing automatic timestep selection. Restart uses the same resolved grid
and integration scheme as the original run.

Solver tolerance
----------------

Set the linear-solve tolerance on ``sim.solver.tolerance``. Leaving it unset
uses the backend default: ``1e-3`` for both Newmark and Gauss transient solves,
and ``1e-4`` for frequency-domain solves. Explicit values are preserved.

Snapshot schedules
------------------

Choose one of three schedules, in physical seconds or completed steps:

.. code-block:: python

   outputs = [
       fs.TraceOutput(schedule=fs.TimeOutput(interval=0.0002), shard_samples=128),
       fs.VtkOutput(name="pressure", fields=["pressure"],
                    schedule=fs.TimeOutput(times=[0.3, 0.5, 0.75])),
   ]

``TraceOutput``, ``VtkOutput``, and ``WavefieldOutput`` accept their own
``schedule``. Receiver devices can supply a ``sampling_interval`` in seconds or
as a time quantity. An explicit schedule takes precedence over the device
interval. Otherwise, outputs use every completed step. Omitting ``outputs``
creates default receiver traces. Pass ``outputs=None`` or ``outputs=[]`` to
disable trace and spatial output. To keep spatial outputs and disable receiver
traces, pass ``outputs=fs.JobOutputs(traces=False, vtk=[...])`` to a direct
transient job. Call ``job.traces(...)`` or add a ``TraceOutput`` to enable traces
again. Output definitions retain their schedules when serialized and
loaded on their own. Frequency-domain job payloads omit time schedules.

``interval`` and ``stride`` include the initial state. ``times`` selects the
listed times. The default ``align="auto"`` selects the nearest completed step
for a specified time and the nearest regular step stride for an interval.
``align="exact"`` requires a grid that can preserve the authored cadence.
For automatic timesteps, physical output times can reduce the accuracy or CFL
step by up to 10 percent. With the default alignment the adjusted step also
divides ``end - start``, so the run still reaches ``end``; when no such step is
within 10 percent, the automatic grid is kept and samples go to the nearest
steps. An ``interval`` shorter than the integration step is rejected: use an
interval of at least ``dt``, or a smaller ``dt``. Use a step stride to select
samples on the resolved grid without imposing a physical-time alignment
constraint.

Python arguments ``output_schedule``, ``trace_schedule``, ``output_stride``,
and ``write_initial`` are deprecated and will be removed from the Python API.
Move the schedule to each output request and put receiver tuning on
``TraceOutput``. To preserve a particular endpoint when migrating, list it in
``TimeOutput(times=...)``. Existing saved jobs retain their original schedules
and endpoint behavior.

Explicit wave stepping
----------------------

Use ``TimeIntegration.explicit(start=0, end=0.2, cfl=0.5)`` for centered
differences on standalone lossless Cartesian 2D/3D acoustic and elastic
tensor meshes or coupled acoustic–elastic meshes. Select ``scheme="rk4"`` for
classical fourth-order Runge–Kutta, which also supports low-frequency Biot and
acoustic–elastic–Biot coupling on matching interface nodes. Standalone
acoustic and elastic RK4 support Cartesian stretch PML and GSLS attenuation.
Conforming Cartesian elastic RK4 supports linear-slip, reduced inviscid and
viscous fractures, and a reduced 3D borehole tube in an elastic formation.
For standalone acoustic, elastic, and Biot jobs, ``scheme="imex4"`` keeps the
wave update explicit and integrates supported losses through local implicit
stages. It can use a larger step when acoustic GSLS or Biot Darcy drag limits
RK4. Acoustic PML retains a timestep cap for its coupling to the wave.
Coupled acoustic–elastic runs use a uniform GLL degree and
support characteristic impedance boundaries. Sauce computes the timestep bound
from the prepared operators and checks a supplied ``dt`` against the same CFL
cap. Stationary acquisition uses the usual field and trace writers. ``job.result_time()`` returns the resolved
integration grid from the committed result. Use ``TimeIntegration.implicit``
to select Newmark, Gauss, or Radau explicitly in the Python API.

For a physical upper bound, omit ``dt`` and supply ``max_dt`` in seconds
or time units. For example, the following allows up to 0.25 ms per global
step. Add ``regional=fs.RegionalTimeStepping("local_explicit")`` to apply
the same limit to the coarsest local step.

.. code-block:: python

   time = fs.TimeIntegration.explicit(0, 5, max_dt=0.25 * fs.ureg.ms)

The solver takes the smaller of the CFL-scaled stability limit and
``max_dt`` before aligning outputs. A fixed ``dt`` must satisfy both limits.
When the adaptive regional clock is subdivided, ``max_dt`` limits each
integration step within that clock tick.

Central differences can use different timesteps on different cells. Choose
``local_explicit`` for dyadic subcycling with at most one level between
neighboring elements, including hanging faces. Add ``WavefieldAdaptivity`` to
the same integration to rebuild the regional schedule at each moving-mesh
update. Sauce recomputes the CFL limit from the current mesh and chooses a
stable integer subdivision of the common output clock. With adaptive regional
stepping, a supplied ``dt`` sets that clock. ``job.result_time()`` returns the
output grid, and the ``time_grid`` artifact also records the first mesh's
integration step as ``initial_macro_step``.

.. code-block:: python

   # sim already contains the coupled material, source geometry, and receivers.
   sim.model.attenuation = fs.AttenuationConfig("gsls", f_ref=8, f_min=2, f_max=32)
   sim.BCs.append(fs.BoundaryCondition(
       name="bottom", boundaries=["zmax"], conditions=["pml:fixed"]))
   regional = fs.RegionalTimeStepping(
       "local_explicit", max_levels=3, write_mesh=True)
   time = fs.TimeIntegration.explicit(0, 0.5, f_max=32, cfl=0.6, regional=regional)
   job = fs.TransientJob("pulse", sim, time=time, source=fs.TimeFunction.ricker(8, delay=0.2))

With ``local_explicit``, ``max_levels`` caps the automatic macro step increase
at a factor of ``2**max_levels``. On a fixed mesh, a supplied ``dt`` can select
a smaller macro step. Shared
acoustic–elastic coupling also limits this step. The same output clock applies
to all receivers. On meshes eligible for repartitioning, MPI weights local work
by update count. An already compact distributed mesh keeps its partition.
``write_mesh=True`` exports a VTU piece per rank with each leaf's timestep,
level, material physics, and volume CFL bound.

For second-order centered local stepping, the solver normally chooses the
macro step from stability bounds, the regional schedule and output times.
To limit phase error, specify a minimum number of macro steps per period
at the mesh adaptation frequency. For example,
``fs.RegionalTimeStepping("local_explicit", steps_per_period=160)`` caps
the automatic macro step at 0.5 ms for 12.5 Hz. A value of 320 reproduces
the previous limit. An explicit zero removes it, including on older solvers
that default to 320. Compare traces at finer time resolution to check phase
accuracy for long records. A fixed ``dt`` and fourth-order centered stepping
ignore this setting.

Local explicit stepping supports fixed acoustic and elastic volumes with GSLS and
Cartesian PML, plus conforming low-frequency Biot volumes with Darcy drag and
Cartesian PML. The memory and interface updates use the macro clock, which
can impose a tighter step. Mode-zero axisymmetric ``central_difference``
supports local stepping with cylindrical stretch PML and characteristic
impedance on a fixed mesh. Stretch acts on both displacement fields at
open-pore interfaces. Seal a face inside a stretch layer with its normal
aligned with a stretch direction.

Coupled acoustic–Biot–elastic local stepping uses matching nodes at the Biot
interfaces. The resident GPU step supports MPI exchanges of the shared traces
touched by each level. Biot frame attenuation is unavailable.

Use ``fs.RegionalTimeStepping("local_implicit", max_levels=3)`` to keep up to
three explicit timestep halvings and advance finer acoustic and elastic cells
with an experimental midpoint patch on the macro clock. This option requires a
quiet start, fixed 2D mesh, diagonal phase inertia, and resident GPU execution.
Each patch must be local to one MPI rank. Biot cells must fit within the
explicit levels.

Dissipative explicit stepping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Select ``explicit_generalized_alpha`` for fixed Cartesian acoustic, elastic, or
coupled acoustic–elastic volumes. It advances displacement and velocity by
increments and evaluates the macro stiffness and source force at the accepted state.
``rho_b`` controls the high-frequency dissipation. It defaults to 0.5 and
accepts values from zero to one.

.. code-block:: python

   regional = fs.RegionalTimeStepping("local_explicit", max_levels=4)
   time = fs.TimeIntegration.explicit(
       0, 0.5, scheme="explicit_generalized_alpha",
       rho_b=0.25, cfl=0.6, regional=regional,
   )

The regional operator corrects the acceleration on the macro clock. Static
hp meshes can use this method with MPI and resident single-precision GPU
execution. Linear damping such as characteristic impedance enters the
half-step inertia of the acceleration increment. The CFL bound follows
the wave stiffness. Where a fine region touches impedance rows, the step
iterates the local half-step inertia solve with the dyadic stiffness correction.
The impedance law still advances on the macro clock. Stretch PML and GSLS
require a different time scheme.

ParaView time series
--------------------

Add visualization fields with the regular output API:

.. code-block:: python

   job += fs.VtkOutput(name="pressure", fields=["pressure"], format="vtu")
   # To store mesh coordinates and connectivity only once:
   job += fs.VtkOutput(name="compact", fields=["pressure"], format="xdmf")

Open ``ParaView/pressure.pvd`` or ``ParaView/compact.xmf`` after the run.
VTU snapshots embed standard ``TimeValue`` metadata in physical seconds; the
collection preserves irregular times and negative starts. Appended binary
(default) and ASCII VTU are supported. Restart collections contain only samples
emitted by the resumed run.

Transient visualization writes explicitly requested fields, registered material
properties, and mesh information, with real parts by default. Material properties
and mesh diagnostics such as ``Order`` and ``Domain`` must be requested explicitly.
Imaginary parts are rejected; ``parts=["abs"]`` requests magnitude explicitly. Encoded sources
produce separate field arrays, optionally filtered with ``sources=[...]``.

Each independent VTU snapshot contains its own mesh. XDMF stores coordinates
and connectivity once in ``compact.h5`` and references that geometry from each
time sample; subsequent HDF5 groups contain fields only. XML snapshots retain
small time and dataset references. Volume and surface targets are supported,
subject to existing XDMF restrictions (single cell type for quadratic elements,
no 2D edge surfaces). Transient VTR and post-processing are unsupported.

Velocity and Helmholtz decomposition
------------------------------------

Request ``fields=["velocity"]`` for native particle velocity without a
projection. Only the decomposed ``p_velocity`` and ``s_velocity`` fields
automatically enable Helmholtz projection.

For acoustic, elastic, or coupled transients, including axisymmetry, request
native, P, and S velocity fields explicitly:

.. code-block:: python

   job += fs.VtkOutput(
       name="elastic_velocity", fields=["velocity", "p_velocity", "s_velocity"],
   )

The projection runs at spatial output times and at trace times that need projected
fields. Ordinary pressure, displacement and strain traces do not trigger extra
projection solves.
In solids, ``velocity`` is the accepted Newmark rate. In fluids it is
``-grad(integral(p dt))/rho``, starting from zero fluid velocity. The pressure
integral advances at every accepted step and is checkpointed, regardless of output
cadence. Older checkpoints without that integral cannot recover fluid velocity.
The default S component is the complement ``velocity - p_velocity``. Use
``field="displacement"`` in standalone elastic jobs with ``displacement``, ``p_displacement`` and
``s_displacement`` to decompose displacement instead. Decomposed outputs must use the selected field family. Ordinary pressure,
displacement, strain, and material-property outputs remain available alongside
the projection and sample the physical solution. To include native velocity,
select velocity decomposition. Scalar vector receiver components need
a measurement direction. Explicit advanced configurations use ``parts=["p", "s"]``
to retain the native field; the legacy single ``part`` replacement mode is
unsupported by ``TransientJob``. For example, displacement decomposition uses
``sim.extra["helmholtz_projection"] = {"field": "displacement", "parts": ["p", "s"]}``.
The automatic velocity default sets only the field family; it does not enable
projection until decomposed outputs are requested.

Section 8.3 of the tutorials
(``tutorials/08_outputs/03_wave_mode_decomposition.ipynb``) runs a complete P/S
velocity decomposition. The fluid-filled, steel-cased borehole of Section 7.3
(``tutorials/07_interfaces_and_boreholes/03_cased_borehole.ipynb``) uses
``model.add_borehole(...)`` with radial ``add_layer``/``add_surface`` calls for
acoustic mud, elastic casing, and a cement or mud annulus in a homogeneous formation. Axisymmetric fields use physical radial and axial
components; ``_r`` and ``_x`` select the radial component. The cylindrical
projection uses the volume weight ``2*pi*r``. S is the complement of P; direct
solenoidal and torsional projections are unsupported. Axisymmetric acoustic and isotropic elastic transients support axis-aligned PML
with impedance termination. Implicit mode-zero low-frequency Biot and coupled
acoustic–elastic–Biot also support radial and axial stretch PML and characteristic
impedance.

Reading native samples
----------------------

After a local run, or fetching remote output through the site's normal fetch
methods:

.. code-block:: python

   fields = job.wavefields.open()
   print(fields.groups, fields.times)
   pressure = fields.read("pressure", steps=[300, 500])
   traces = job.traces.open()  # when receiver groups are configured
   recorded = traces.time_domain("surface")

``TransientDataset`` returns xarray arrays with physical ``time`` and integer
``step`` coordinates. Dense outputs retain source, component, and receiver axes;
sparse outputs retain trace IDs. Component units and available receiver
coordinates come from the committed metadata. Reading loads the selected group
and steps; use ``steps`` to bound memory for large wavefields. There is no
frequency synthesis or temporal upscaling. The reader requires the successful
operation manifest and every requested shard, checks its input fingerprints,
and ignores stray files from older runs.

Sources, integration and restart
--------------------------------

``TimeFunction`` supports Ricker, Gaussian, sine, constant and delayed-step
functions, with analytic first and second derivatives available through
``evaluate(time, derivative=...)``. Its amplitude multiplies the physical
source strengths. Forces and elastic moments load its value; acoustic volume
injection loads its first derivative; acoustic scalar/monopole moments load its
second derivative times compressibility. Impulsive step derivatives are
unsupported.

``delay`` is a physical time in seconds or a time quantity. A Ricker or Gaussian
pulse peaks at that time on the simulation clock. For example,
``fs.TimeFunction.ricker(10, delay=200 * fs.ureg.ms)`` peaks at 0.2 seconds.
Without ``delay``, ``ricker`` and ``gaussian`` use the smallest delay at which
the value and its first two derivatives are quiet at time zero: ``1.24 / f``
for a Ricker and ``4.98 * width`` for a Gaussian. ``fs.RickerWavelet`` uses the
same default center, so frequency-domain synthesis lines up with transient
traces. A sampled waveform starts at its first-sample time plus ``delay``.

Fresh runs start from a zero wavefield. FrequenSolve checks the effective
waveform for each authored source before export. If a source is active above
the startup tolerance, the error identifies the source, the value or derivative
that failed, the limit, the start time, the delay and, for Ricker and Gaussian
pulses, the smallest delay that passes. Start earlier to preserve the pulse's
timing, or increase its delay to move the pulse later.
``TimeFunction.minimum_delay(start, derivative=...)`` returns that smallest
delay; a Ricker needs about ``1.12/f`` for its value, ``1.18/f`` for its first
derivative and ``1.24/f`` for its second derivative.

Recorded signatures reuse the existing ``SampledWavelet`` through
``TimeFunction.sampled``; synthetic ``KlauderWavelet`` definitions can also be
sampled explicitly with ``wavelet.sample(times)``. For a measured wavelet:

.. code-block:: python

   recording = fs.SampledWavelet(samples, dt=0.001, t0=-2.0)
   source = fs.TimeFunction.sampled(recording, delay=0.008)
   # Include the negative-time side and a quiet initial state.
   time = fs.TimeIntegration(start=-2.002, end=6.0, dt=0.002)
   job = fs.TransientJob("recorded", simulation, time=time, source=source)

The recorded clock is preserved; Fourier ``normalization`` does not rescale
physical-time samples. No filtering, causal shift, or resampling is implicit.
The values are kept except at an end that is not quiet (see below). Samples
must be dimensionless multipliers of the
acquisition strengths; use ``recording.relative_to(strength, units=...)``
explicitly for physical recordings. The job embeds the samples, so packaging
and fingerprints include them without a separate file.

The backend and ``source.evaluate`` use a clamped quintic spline on the
recording clock. The spline passes through every sample with continuous
derivatives through fourth order at the interior knots. Endpoint slope
and curvature are zero. Outside the record the multiplier is zero, so an
end sample that is not zero is a jump. End samples within ``1e-4`` of the peak
magnitude are small enough for the stepper and are kept. ``TimeFunction.sampled``
tapers a louder end with ``recording.tapered()`` and warns which samples it
changed. The taper is a half-cosine ramp, the shortest one whose own slope and
curvature stay within the recording's. ``TimeFunction.sampled(recording,
taper=False)`` keeps the recording unchanged. Forces and elastic moments load
its value and accept it. Acoustic volume injection and isotropic moments load its
derivatives and reject it.
Choose the integration step and mesh adaptation frequency for the recorded
bandwidth. Sampled sources do not infer a PML frequency floor.

``TimeIntegration`` defaults to L-stable Radau-3. Set ``scheme="newmark"`` for
average acceleration or ``scheme="gauss"`` for Gauss-4. Set custom Newmark
coefficients directly, for example ``TimeIntegration(0, 1, 0.01, scheme="newmark",
beta=0.4, gamma=0.6)``. The coefficients must satisfy the backend's unconditional-stability constraint.
Acoustic and elastic PML require the default coefficients and axis-aligned layers. ``pml_cfs_frequency`` specifies a
nonnegative complex-frequency shift in Hz; zero retains the unshifted form.
Use the same shift on overlapping PML directions. Nonzero shifts use CPU
memory updates. They can improve late-time stability in strongly layered models,
but check reflection error and decay for the chosen shift. Reduced borehole PML
currently requires zero shift. Axisymmetric PML runs on
the CPU. Coupled interfaces inside PML require a monolithic solve and at most
one nonzero tangential stretch (including fluid–casing interfaces in axial PML).
Interfaces at corners with two tangential stretches are unsupported. Cartesian 2.5D,
frequency-domain attenuation laws, spectral signatures, boundary loadings and harmonic velocity or
acceleration recovery are outside this SDK API. Request primary or supported
constitutive fields. Native transient imaging workflows are not exposed here.

Checkpoints contain rank-local state and any PML sidecars. Copy the entire
checkpoint directory before resuming. Keep the original interval, method,
mesh, materials, acquisition and rank count; the backend validates integrator
compatibility but cannot establish physical equivalence of changed inputs.

Each checkpoint directory holds only the latest checkpoint: every new
checkpoint replaces the previous one. Implicit jobs write rank-local
``newmark_manifest_R*.h5`` manifests and one shared ``transient_state_S*.h5``
container, removing the earlier container; explicit jobs replace a single
``explicit_state.h5`` atomically. To keep an earlier state, copy the directory
before the run writes the next checkpoint.

Fixed-mesh explicit volume jobs also support checkpoints. Preserve the start
time, timestep, mesh layout and rank partition. An explicit restart may extend
the end time. Centered GSLS, reduced facets and FIR-filtered receiver histories
are outside the explicit checkpoint path.

.. code-block:: python

   resumed = job.with_restart("/path/to/checkpoint-copy", name="resumed")
   resumed.save()
   site.run(resumed, check=True)

Relative restart paths resolve below the original job's result directory.
Restart inputs are fingerprinted and must stay immutable; select a separate
checkpoint output directory when writing new checkpoints. Remote staging copies
local restart inputs with the job. Checkpoints are not ordinary durable output
artifacts: preserve them on the execution site or explicitly copy the complete
directory before using a local restart. A resumed dataset contains only
scheduled samples at or after the checkpoint. Restart does not reconstruct
missing earlier samples. Reuse is strict for the complete trajectory;
``force=True`` requests a new run. Transient jobs require
``tolerate_failures=0``; an incomplete trajectory is a failed run.

Off-axis acoustic point sources
-------------------------------

An axisymmetric acoustic model can represent an off-axis scalar point source by
running real angular modes. This requires a rotationally invariant geometry,
materials and boundary conditions. Keep ``dimension=2`` and select
``physics="acoustic_axisym"`` (or ``physics="acoustic", axisymmetric=True``).
Set ``n_modes=N`` on the job to solve orders 0 through N-1. This requires a
Sauce build with transient mode-task support.

For an existing acoustic axisymmetric simulation and configured site:

.. code-block:: python

   job = fs.TransientJob(
       "point_source", sim, n_modes=9,  # orders 0, ..., 8
       time=fs.TimeIntegration(start=0, end=1, dt=0.001),
       source=fs.TimeFunction.gaussian(width=0.03, delay=0.3),
   )
   job += fs.WavefieldOutput(name="pressure", field="pressure", grid=grid)
   site.run(job, check=True)

   fields = job.wavefields.open()
   pressure = fields.read("pressure", delta_theta=40)
   around_borehole = fields.read("pressure", delta_theta=[0, 90, 180])
   coefficients = fields.read_modes("pressure")  # leading mode dimension
   mode_two = job.wavefields.open(mode=2).read("pressure")

The backend maps task 1 to order 0, task 2 to order 1, and so on. Existing local,
Slurm and AWS task scheduling handles the sweep without copying simulations or
writing a run loop. Each task publishes its own result manifest. Samples and
ParaView collections live below ``results/modes/mode_000000/``, etc.; checkpoint
and restart roots likewise contain ``modes/mode_000000/`` subdirectories. Custom
sample and visualization output paths must be relative to the result root.

Reconstruction requires every requested mode, matching coordinates and time
samples, and successful results for the current inputs. Missing or failed tasks
can be rerun independently: a normal rerun retains successful modes. ``force=True``
reruns all modes. Copy the entire checkpoint root to restart all modes using
``with_restart``. The normal saved-job loader restores ``n_modes`` automatically;
the same modal access is available through ``job.traces.open()``.

Omitting ``n_modes`` preserves the original single-task layout. The low-level
``simulation.azimuthal_mode`` selector remains available for individual-mode
experiments, but cannot be combined with job-owned ``n_modes``.

``delta_theta`` is receiver azimuth minus source azimuth. Bare angles are in the
simulation's default angle (degrees unless ``Project(units={"angle": ...})``
says otherwise); Pint quantities such as ``np.pi * u.rad`` keep their units. The
reader computes ``P0 + 2*sum(Pm*cos(m*delta_theta))`` using signed real pressure samples.
The standalone ``fs.reconstruct_azimuthal_pressure`` helper also accepts NumPy
arrays or aligned xarray DataArrays; an angle vector adds a
leading ``azimuth`` dimension. It rejects missing modes, complex fields and
mismatched coordinates. Keep the same source strengths and samples in every
mode; do not divide strengths by the number of modes or sum magnitudes. Sources
at different azimuths must be reconstructed separately before their pressures
are summed.

Use scalar/monopole moment or volume-injection sources. Order zero retains the
ring-source solution. Use ``axis`` or ``symmetric_r`` at the axis; positive
orders enforce zero pressure there. Increase both the number of modes and mesh
resolution until receiver traces converge, especially near the source. The
existing bandwidth adaptation does not estimate an angular truncation order.
Cylindrical PML and checkpoint/restart are supported; preserve the complete
checkpoint directory and the same angular order.

Positive orders currently support pressure output, not vector velocity or
Helmholtz projection. Elastic casing, coupled fluid-solid angular modes and
frequency-domain angular modes require further implementation.

Acquisition-owned motion
------------------------

Attach ``motion=fs.Motion(...)`` to each ``PointSource`` or ``ReceiverGroup``.
Each source may have its own ``time_function``; sources without a motion remain
fixed. Receiver groups move independently of sources and of each other::

    pulse = fs.TimeFunction.ricker(12, delay=0.2)
    source_path = fs.Motion(
        [0, 1], [[400, 500], [700, 500]], quadrature_dt=0.001,
    )
    receiver_path = fs.Motion(
        [0, 1], [[800, 600], [600, 600]], rotation_angles=[0, 90],
    )
    simulation.acquisition = fs.Acquisition(
        source_geometry=fs.SourceGeometry(kind="pressure_monopole", sources=[
            fs.PointSource([0.4, 0.5], motion=source_path, time_function=pulse),
            fs.PointSource(
                [0.6, 0.4], time_function=fs.TimeFunction.ricker(8, delay=0.3),
                emission_window=(0, 1), quadrature_dt=0.001,
            ),
        ]),
        receivers=[fs.ReceiverGroup(
            "rover",
            fs.ReceiverNode(components=[
                fs.ReceiverComponent(name="p", field="pressure"),
                fs.ReceiverComponent(name="along", field="velocity", direction=[1, 0]),
            ]),
            np.array([[0.8, 0.6], [0.82, 0.6]]),
            motion=receiver_path,
        )],
    )
    transient = fs.TransientJob(
        "moving", simulation,
        time=fs.TimeIntegration(0, 1, 0.001, scheme="radau", f_max=40),
        outputs=fs.TraceOutput(schedule=fs.TimeOutput(stride=5)),
    )
    harmonic = fs.FrequencyDomainJob(
        "moving_frequency", simulation, np.arange(161) * 0.5 - 1j,
        receiver_times=np.arange(201) * 0.005,
    )
    # After solving the frequency job:
    pressure = harmonic.moving_receiver_trace("rover", "p")

``Motion`` accepts Pint time, length, and angle arrays. Bare values use seconds,
the default length (metres unless set), and degrees. ``quadrature_dt`` controls frequency source
integration. Transient jobs sample at their integrator load nodes.
``SourceMotion`` remains an alias, and the job-level ``source_motion`` option
is shorthand for a single moving source.
A receiver group's path gives the absolute position of its first receiver.
Other authored coordinates define offsets from that anchor, using their explicit
units or the simulation's default length units. Rotations move those
offsets and rotate explicitly directional components. In 2D, use unwrapped
``rotation_angles`` (bare numbers are degrees); in 3D, use unit ``rotations`` quaternions in
``[w, x, y, z]`` order, interpolated by the shortest spherical arc. Full vector
outputs remain in the global Cartesian frame.

An acquisition with source motion or per-source time functions represents one
coherent experiment: all physical source loads add into one RHS. Stationary
sources in that experiment participate in the sum. Ordinary stationary catalogs
without these fields keep their existing independent-shot encoding and batching.
Transient ``source=`` remains a shared waveform fallback. Frequency experiments
require a ``time_function`` on every source. Set
``emission_window=(start, end)`` and ``quadrature_dt`` on a stationary emitter
to define its frequency integration in seconds or as Pint quantities. Sampled
waveforms default to their recording interval when no moving source supplies a
quadrature interval. In a mixed acquisition, omitting the stationary window
uses the earliest start and latest end of the moving sources.
Existing encodings, source signatures, boundary loads and surveys cannot be
combined with this coherent source API.

Moving receivers support Cartesian 2D/3D point nodes with explicit global
coordinate arrays, scalar fields and explicitly directional channels. Sparse
surveys, DAS/array devices, instrument transfer functions, material diagnostics
and averaged receiver rows are currently excluded. The entire sampled trajectory
must remain inside the physical mesh. Transient receiver mappings are prepared
once at the trace output cadence; stepping evaluates only the current frame.
Stationary source and receiver execution paths remain unchanged. Job-owned
compiled acquisitions are cached and regenerated when their definitions change;
the simulation retains its editable source and receiver motions.

Moving sources
--------------

Use ``source_motion=fs.SourceMotion(times, positions, directions=...)`` on a
``TransientJob`` with ``point_source="dirac"``. Times are seconds and positions
are Cartesian metres, independent of the acquisition's coordinate units::

    motion = fs.SourceMotion(
        times=[0.0, 0.4, 0.8],
        positions=[[500, 500], [800, 500], [1100, 600]],
        directions=[[1, 0], [1, 1], [0, 1]],
    )
    job = fs.TransientJob(
        "moving_dipole", simulation,
        time=fs.TimeIntegration(0, 0.8, 0.002),
        source=fs.TimeFunction.ricker(10, delay=0.2),
        point_source="dirac", source_motion=motion,
    )

Cartesian acoustic jobs support ``pressure_monopole`` and ``dipole``; elastic
and poroelastic jobs support ``force``, ``scalar``/``isotropic_moment``,
``monopole`` and ``tensor``. Poroelastic sources load the solid frame. The legacy job-level spelling supports one source with identity encoding;
acquisition-owned motion supports multiple coherent sources. Directions rotate dipoles or point forces
and preserve their physical strength; moment tensors translate with their authored mechanism unless a rotation is supplied. Positions interpolate linearly; directions use normalized linear
interpolation. Add intermediate directions for turns of 180 degrees or more.
The path must cover the complete time interval and stay in the physical mesh,
outside absorbing layers. It overrides the acquisition point position during
propagation; the acquisition still defines source kind and strength.

The solver maps every integrator load-node position and caches sparse element
loads before stepping, including both stages of Gauss and Radau. Memory scales
with trajectory samples and incident element DOFs, not total wavefield DOFs per
timestep. Static jobs retain their existing cache and device execution path.
Moving loads work with CPU and GPU solves. Cached sparse forcing is staged from
the host; acoustic and elastic jobs retain device history assembly where available.
Poroelastic history assembly remains on the host. Source convolution,
extended/surface sources, acoustic volume-rate/isotropic-moment motion,
coupled or axisymmetric motion are unsupported by ``Time.source_motion``.
Poroelastic jobs require Cartesian geometry without PML or frame attenuation.
Restart rebuilds the cache from the original trajectory and interval.
For smoother moving loads, attach a volume ``GaussianSupport`` to the acquisition
point, for example ``support=fs.GaussianSupport(sigma=25 * fs.ureg.m)``. Explicit
supports override ``point_source``. Sauce integrates the compact kernel over mesh
cells at every load node during setup and preserves its total strength, including
when using ``boundary="truncate_renormalize"``. The support radius (``sigma``) is
fixed throughout the trajectory. Automatic Gaussian widths are resolved at the
acquisition point; choose an explicit width for heterogeneous paths.
Biot automatic widths use the material adaptation speed (``vadapt``, or legacy ``Vs``).

Moving Dirac loads can excite short wavelengths as they cross elements, especially
for dipoles with discontinuous finite-element gradients. ``scheme="radau"`` adds
high-frequency numerical damping; a smooth spatial support reduces excitation at
its origin. Both can affect resolved-wave amplitudes. Check spatial and temporal
convergence using the Doppler-shifted bandwidth ahead of the source. This API
requires a backend implementing ``Time.source_motion``.

Frequency-domain moving sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supply the same ``TimeFunction`` and ``SourceMotion`` directly to a
``FrequencyDomainJob``. Put the maximum Fourier quadrature interval on the motion;
transient jobs use their own load-node times and ignore ``quadrature_dt``::

    import numpy as np

    motion = fs.SourceMotion(
        [0, 0.6, 1.2], [[500, 750], [860, 750], [1220, 750]],
        quadrature_dt=0.002,
    )
    signal = fs.TimeFunction.ricker(12, delay=0.3)
    frequencies = np.arange(161) * 0.25 - 0.4j
    job = fs.FrequencyDomainJob(
        "moving_source", simulation, f_list=frequencies.tolist(),
        source=signal, source_motion=motion,
    )

The simulation's acquisition defines the source kind, physical strength and
spatial support. The job preserves that shared acquisition and owns its compiled
override. Saving/loading retains the motion and waveform; editing either
invalidates compilation. Frequencies can change without recompiling the path.

The medium remains stationary. Each frequency solve uses one combined RHS:

.. math::

   b(f) = \int_{t_0}^{t_1} q(t)\,e^{-2\pi i f t}\,b(X(t),R(t);f)\,dt.

FrequenSolve splits Gauss quadrature at trajectory and waveform knots. It uses
three points per interval for sampled waveforms and two for other waveforms.
Sauce evaluates the Fourier/Laplace phases at the actual complex
frequency using compact ``TimeQuadrature`` encoding. Input storage is proportional
to path samples, not frequency count times samples. Revisited positions combine
only when their orientation also matches. Sauce maps the catalog during each
frequency task's setup, then performs one solve, not one solve per path point.
Separate frequency processes do not share those maps. Static jobs retain their
existing path. This representation requires an updated Sauce backend.

Cartesian acoustic jobs support ``pressure_monopole``/``scalar``, ``dipole``,
``force``, ``volume_injection`` and ``isotropic_moment``/``monopole``. Elastic
jobs support ``force``, ``scalar``/``isotropic_moment``, ``monopole``, ``tensor``
and ``gradient``. Poroelastic jobs support solid-frame ``force``,
``scalar``/``isotropic_moment``, ``monopole`` and ``tensor`` sources. Native named
force and moment mechanisms are preserved. One source with point or explicit
volume Gaussian support is supported, without existing encoding, signatures,
boundary loads or surveys. Coupled, axisymmetric and 2.5D motion, new fluid-injection
mechanisms, and frequency-derivative/Hermite jobs are outside this interface.

For 2D dipoles, forces or tensors, add unwrapped active ``rotation_angles``
(bare numbers are degrees), one per trajectory knot. Positive rotation turns the first coordinate
axis towards the second::

    motion = fs.SourceMotion(
        [0, 0.6, 1.2], [[500, 750], [860, 750], [1220, 750]],
        rotation_angles=[0, 180, 360], quadrature_dt=0.002,
    )

For 3D, use ``rotations=[[w,x,y,z], ...]`` unit quaternions. Their magnitudes are
normalized and interpolation takes the shortest arc; insert intermediate knots
for larger turns. A tensor transforms as ``R @ M @ R.T``, preserving eigenvalues
and physical strength. These rotations also work in ``TransientJob``. Choose
one of ``directions``, ``rotation_angles`` or ``rotations``. Directions remain
absolute force/dipole directions; rotations act on the authored mechanism.

Acoustic volume injection and isotropic moments retain their native frequency
factors. Their moving transient counterparts still require transport terms and
are not enabled by the frequency compiler. Match material models, meshes,
absorbing boundaries and explicit Gaussian widths when comparing domains.
Poroelastic frequency jobs use DPG, while transient jobs use Galerkin; assess
their spatial convergence separately when comparing wavefields.

Emission is zero outside the motion's time interval. For direct reconstruction
on ``f_k = k*df + i*laplace`` with ``k = 0..N``, use

.. math::

   u(t) \approx df\,e^{-2\pi\,\mathrm{laplace}\,t}
   \operatorname{Re}\left[U_0 + 2\sum_{k=1}^{N}U_k e^{2\pi i k\,df\,t}\right].

With damping (``laplace < 0``), ``f_0 = i*laplace`` is a regular solve and
``U_0`` is the mean of the damped trace, which is not zero even for a
zero-mean wavelet; include it, as ``TimeDomainJob`` does for damped sweeps.
Without damping, 0 Hz is rejected: start the grid at ``k = 1`` and take
``U_0`` as zero, which is exact for a zero-mean wavelet.

Do not apply another source wavelet. Choose ``1/df`` longer than the record plus
a guard interval. Check source quadrature, bandwidth, frequency spacing and
transient timestep convergence, including Doppler shifts and mesh-crossing
content. ``SourceMotion.frequency_acquisition`` remains available for explicit
compilation; supplying ``frequencies`` to that helper retains the older dense
frequency-table representation.

Moving receivers in frequency synthesis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A moving receiver requires evaluation at its position at each recording time:

.. math::

   d(t_n) = \operatorname{Re}\int U(X_r(t_n),f)\,e^{2\pi i f t_n}\,df.

Supply ``receiver_times`` on ``FrequencyDomainJob`` and read the group with
``result.traces().time_domain(group, component, 1)`` or
``job.moving_receiver_trace(group, component, source=1)`` after solving. The return
value is an xarray array with ``time`` and physical ``receiver`` axes, plus
``x``, ``z`` (and 3D ``y``) coordinates indexed by time and receiver in metres.
Native transient trace reads expose the same moving coordinates. All path
points and component directions are compiled before solving, and each frequency
solve samples them using the ordinary receiver machinery. Reconstruction streams
one frequency slice at a time into the trace; it does not form a path-by-time
IFFT array. The underlying frequency trace files retain the full time-major path
catalog for reuse. Their row count is recording times times physical receivers.

Default synthesis uses a uniform frequency grid of spacing ``df`` with
constant nonpositive Laplace offset, starting at zero or at ``df``. Positive
frequencies have weight ``2*df`` and the zero-frequency sample, when present,
weight ``df``. Preflight validation accepts a zero real frequency only with
damping (``f = -i*sigma``), so start an undamped grid at ``df``; its
zero-frequency term is then zero, which is exact for a zero-mean wavelet. A
damped grid that starts at ``df`` shifts each trace by minus the mean of the
damped trace, so include ``-i*sigma``. The upper bin is treated as an
ordinary positive frequency, not a special Nyquist bin; choose a sufficiently
high cutoff. Supply
explicit real ``weights=`` in the order of the job's ``f_list`` for another
integration rule. Include every requested
frequency and resolve both the source-motion and receiver-motion bandwidths.
The sampling interval ``receiver_times`` is independent of source quadrature.
Stored spectra already contain the source waveforms: do not apply them again.
An FFT of the reconstructed trace is needed only to obtain its observed spectrum.

Prescribed fluid properties
---------------------------

Resolved acoustic subdomains accept xarray material properties and auxiliary
expression inputs with a named ``time`` axis. For example::

    import xarray as xr
    from frequensolve.model.model import ModelSubdomain

    speed = xr.DataArray(
        [1500.0, 1510.0], dims=["time"],
        coords={"time": ("time", [0.0, 0.01], {"units": "s"})},
        attrs={"units": "m/s"},
    )
    fluid = ModelSubdomain(mesh_block_id=1, physics="acoustic",
                           properties={"vp": speed, "rho": {"value": 1000, "units": "kg/m^3"}})

Spatial axes may accompany ``time``. Export always keeps these arrays inline,
including HDF5 projects; it preserves coordinate units and first-dimension-fastest
data order. Times must increase strictly. The solver interpolates linearly in time
and holds the endpoint values outside the sampled interval. Singleton time axes
retain their temporal declaration.
Each inline field supports up to 1,000,000 samples across all spatial and time
axes. Reduce the spatial grid or select fewer time frames before exporting a
larger field.

Use fixed-step Newmark, Galerkin, attenuation ``none``, resolved fluid volumes,
and the monolithic iterative solver. Density, sound speed, slowness, bulk modulus
or compressibility can vary within their existing parameter spaces; ordinary
expressions use the current auxiliary fields. The PML exterior must remain static.
Time-dependent attenuation histories, blend endpoints, parameterized references,
reduced fluids, and file-backed temporal arrays are not supported. Frequency-domain
runs require selecting and exporting a static snapshot first.

These are prescribed coefficient updates for slow medium evolution. They do not
add mean-flow advection, a fluid conservation-law solve, or acoustic feedback to CFD.
Choose the mesh for the shortest wavelength across the supplied frames and resolve
the acoustic period and material changes with the timestep.

Moving wavefield adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``WavefieldAdaptivity(extra={...})`` to pass additional solver adaptivity
options through the SDK. For example, ``extra={"adjust_time_step": True}``
lets a centered run select a new macro step when the mesh changes.

For explicit elastic and acoustic–elastic runs, set ``elastic_modes`` to
control the P and S markers separately:

.. code-block:: python

    adapt = fs.WavefieldAdaptivity(
        interval=10,
        relative_threshold=0.01,
        elastic_modes={
            "p": dict(relative_threshold=0.01, strain_floor=1e-5, elems_per_wave=1.0),
            "s": dict(relative_threshold=0.02, strain_floor=2e-5, elems_per_wave=0.75),
        },
        extra={"adjust_time_step": True},
    )
    time = fs.TimeIntegration.explicit(0, 2, dt=0.005, adapt=adapt)

P uses the peak displacement divergence and S uses the peak curl on the
latest accepted mesh. A cell must exceed both the relative cutoff for its
mode and the absolute dimensionless strain floor. Each EPW value is an
absolute target for the corresponding elastic wavelength. Where buffered
requests overlap, the finest request in each direction applies. Omitted
settings inherit the shared ``relative_threshold``, the shared
``elastic_strain_floor`` (zero by default), or the mesh EPW. The acoustic
marker and acoustic sizing continue to use the shared settings.

For implicit runs, ``WavefieldAdaptivity`` calibrates its reference from the source envelope and
source-excluded field peaks during startup. At the wavelet's peak,
``reference="auto"`` switches to the maximum of the latest accepted field,
measured before remeshing. A fixed floor of ``relative_threshold`` times the
startup reference prevents normalization against vanishing signals; with bands,
the lowest band threshold sets this floor. Historical peaks stop updating.
Missing startup references initialize once from the first nonzero field.
Pressure and displacement normalize independently; ``indicator="rate"`` uses
their time derivatives. The source region stays protected during forcing.
``reference="instantaneous"`` skips startup calibration and uses the current
field peak from the start without the calibrated floor.

Inactive-region projection filtering is enabled by default. Primary, rate, and
integral history loads are zeroed outside buffered wave support and the protected
source region; the full mass matrix is retained. Continuity can retain nonzero
state near the support boundary. Set ``zero_inactive=False`` for unfiltered
projection. This state filter is independent of the activity indicator and order
grading, and is not an exact transfer.
