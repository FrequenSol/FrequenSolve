Imaging and Inversion
=====================

``frequensolve.imaging`` declares an inverse problem once and then works with
short scalar calls and SciPy-style linear operators. One
:class:`~frequensolve.imaging.ImagingProblem` binds a simulation, a control
space, observed data, a misfit, the frequencies and a site; gradients,
Jacobians, normal operators, the :term:`FWI`, :term:`LSRTM` and :term:`RTM`
workflows and the coherent focusing objectives all derive from it.

Target-focused pressure RTM
---------------------------

A reciprocal probe fires pressure shots at the targets in the migration
model and records the pressure at the production aperture. The probe for a
source array samples the production source locations. The probe for a receiver
array samples the production receiver locations. When these locations coincide
in the same order, both sides can use the same probe.

For a Newmark run, use the same clock and base signature for the production
shots and their observed data. Keep every simulation step in the probe.
Choose a common time window that covers the arrivals you want to focus. Each
trace is reversed about the last sample in that window and used as a causal
finite impulse response (FIR) filter. Allow time for the focused wave to
scatter back to the receivers and for the receiver FIR delays before the
record ends. For a shared source and receiver array, the matched return from
the target is approximately twice the reversal time when the clock starts
at zero::

   probe = fs.focus_probe(
       "target_probe", model, targets, aperture, time=clock, source=pulse
   )
   site.run(probe, check=True)
   array = fs.FocusedArray(
       probe.traces.open().read("focus_aperture"), window=(0.28, 0.65)
   )
   job = fs.focused_rtm_job(
       "focused_time", model, image_grid, point_shot_data,
       observed_path="focused_time.h5", source_array=array, receiver_array=array,
       time=clock, source=pulse,
   )
   site.run(job, check=True)

Pass either array on its own to focus only that side. FrequenSolve filters and
sums the physical shot records into the same source fields used by Sauce.
Sauce applies the receiver array and its transpose to the physical residual.
The reversed receiver forcing then focuses at the target. This requires one
fixed pressure group and single-rank acoustic propagation when a receiver FIR
is used. Source filters support full storage and labeled boundary
reconstruction when their support lies outside the reconstructed region.

For harmonic RTM, pass ``frequencies=frequencies`` instead of ``time`` and
``source``, and read the probe with
``probe.traces.open().open_frequency_domain("focus_aperture")``. The array uses
the conjugated pressure response at each frequency. Use the same frequency
coordinates for the probe, the observed physical records, and the imaging job.
A harmonic receiver group carries one beam. Use ``receiver_target`` to select
it when the probe has multiple targets. The source array can retain a field per
target.

FWI in one persistent allocation
--------------------------------

On Stampede3 or another SLURM site, use an inversion-owned execution policy to
avoid a new batch submission for every objective, gradient and normal action::

   from frequensolve.orchestrator.sites import (
       AdaptiveWorkers,
       PersistentAllocation,
   )

   result = fwi.run(
       execution=PersistentAllocation(
           nodes=1,
           ranks_per_node=8,
           duration="02:00:00",
           workers=AdaptiveWorkers(max_ranks_per_task=2),
       )
   )

``fwi`` is an existing ``FWI`` object whose problem uses a SLURM site. These
resource values are examples; choose a walltime and worker limit appropriate
for the problem. ``FWI.run`` owns the allocation through preparation, all
stages, backtracking, normal actions, smoothing, curvature and final output
writing. It releases the allocation on completion, error or interruption.
The caller's site and problem views return to their original executor when the
run exits.

Before releasing an owned allocation, ``FWI.run`` saves the final result
(``FWIResult.save``) under ``<workdir>/fwi_results/session_<session_id>``,
even without a ``checkpoint``; ``fwi.result_path`` names the directory and
``FWIResult.load(fwi.result_path, problem)`` reads it back. If releasing the
allocation fails after a successful inversion, the result is still returned
and a ``RuntimeWarning`` names the session and Slurm allocation. A drain that
outlasts ``cleanup_timeout`` or loses the controller heartbeat also warns and
leaves the allocation to its lease and walltime instead of cancelling work
mid-write. ``PersistentAllocation(heartbeat_timeout=..., cleanup_timeout=...)``
tunes both, and ``session_command_timeout`` bounds each session filesystem
command on the login node; see :ref:`site-configuration`.

To reuse a session across workflows, enter ``problem.site.session(...)`` and
pass that open session as ``fwi.run(execution=session)``. FWI borrows it and
leaves teardown to the outer context. Alternatively, construct an
``ImagingProblem(..., site=session)`` inside the context and use its operators
and workflows normally. See :ref:`site-configuration` for cancellation,
reconnection, leases and finite-walltime behavior.

Mesh-gradient field outputs
---------------------------

For mesh controls, gradients returned by ``problem.linearize()`` keep raw
coefficient derivatives for optimizer algebra, but their ``to_grid``,
``to_mesh`` and ``to_property`` methods use Sauce's physical constrained lumped
mass before interpolation. The original vector is unchanged::

   lin = problem.linearize()
   display_grid = fs.CartesianGrid(x=x * u.km, z=z * u.km)
   image = lin.gradient.to_grid(display_grid, "vp")
   property_image = lin.gradient.to_property(display_grid, "vp")

For a migration image, plot the negative gradient on the same axes.
The percentile sets symmetric colour limits and leaves the samples unchanged::

   image = -im.rtm(problem)
   image.plot("vp", grid=display_grid, cmap="gray", clip_percentile=99, title="RTM image")

Use ``ax=`` to draw into a Matplotlib panel, or ``to_grid`` to get an xarray
array for further analysis. The mesh gradient represents a density.
To sample an independently loaded covector, use
``lin.field(g, input_role="dual")``. To sample a model or an already-preconditioned
update without another mass division, use
``lin.field(update, input_role="primal").to_grid(display_grid, "vp")``.
Copies, negation and scalar scaling retain the gradient field interpretation;
array-valued algebra returns ordinary vectors and should use an explicit field
role when exporting. Frozen property artifacts store one constrained mass vector
in km**D; mesh rendering and mass division are local array operations. Older
artifacts without this vector must be regenerated explicitly.

Grid conversion builds an exact curved-geometry sampling map with a direct local
Sauce invocation, never an HPC submission. It reuses the disk-backed map across
fields and linearizations with the same frozen basis and grid, applying it in
bounded packets. No wave solves are performed. For an HPC-backed problem, make
the simulation geometry and property artifacts available locally and set
``FS_LOCAL_SOLVER`` or use ``lin.field(local_solver="/path/to/fs3d_s")``.
``to_property`` returns a gridded ``Property`` suitable for attaching as a
diagnostic model field. Optimizer state updates continue to use raw coefficient
algebra; a gradient density is not automatically a model increment.

Basic authoring
---------------

.. code-block:: python

   import frequensolve as fs
   from frequensolve import imaging as im

   u = fs.ureg

The same names are also available at the package root (``fs.ImagingProblem``,
``fs.DepthProfile``, ``fs.Misfit`` ...); the examples below use the ``im``
alias so that imaging objects stand out. The tutorial notebooks in ``tutorials/09_imaging``, starting with
:download:`01_objectives_and_gradients.ipynb <../../../tutorials/09_imaging/01_objectives_and_gradients.ipynb>`,
run the complete workflow on small models.

Overview
--------

The layers, lowest first:

- **Control spaces** (:class:`~frequensolve.imaging.ControlSpace`) turn material
  profiles, property meshes, interfaces, source parameters and reflectivity fields
  into one real vector with transforms, bounds, coordinates and a support
  mask.
- **Data** (:class:`~frequensolve.imaging.ObservedData`,
  :class:`~frequensolve.imaging.DataVector`) and the **misfit**
  (:class:`~frequensolve.imaging.Misfit`) define the objective Sauce evaluates.
- The **problem** (:class:`~frequensolve.imaging.ImagingProblem`) and its
  **linearizations** expose ``value``, ``gradient``, ``jacobian`` and
  ``normal`` at any point.
- **Regularization, preconditioners and smoothing** are configured in FrequenSolve
  (:class:`~frequensolve.imaging.Tikhonov`, :class:`~frequensolve.imaging.TV`,
  :class:`~frequensolve.imaging.Diagonal`, :class:`~frequensolve.imaging.Smoothing`).
- **Workflows** (:class:`~frequensolve.imaging.FWI`, :class:`~frequensolve.imaging.LSRTM`,
  :func:`~frequensolve.imaging.rtm`, :func:`~frequensolve.imaging.sensitivity_kernel`)
  run the outer loops.
- **Low-level jobs** (:class:`~frequensolve.imaging.FWIOperatorJob`,
  :class:`~frequensolve.imaging.ControlGradientJob`,
  :class:`~frequensolve.imaging.ImageKernelJob`,
  :class:`~frequensolve.imaging.SmoothJob`) are what the layers above submit.

Sauce owns the physics, native regularization energies and proximal solves;
FrequenSolve assembles the objective and owns bounds, stages, continuation,
optimizers, checkpoints and history. The
generic optimizer toolkit (:mod:`frequensolve.inversion`: L-BFGS, Newton-CG,
continuation schedules, history, derivative checks) is reused underneath and
remains available on its own.

In the frequency domain, full-domain acoustic FWI with mesh controls uses
the boundary velocity of the accepted stage-entry model for the generated
PML on compatible Sauce builds. The exterior stays fixed during that stage and its snapshot is carried
in the restart checkpoint. Explicit exterior material remaps continue to apply.
Use ``ImagingProblem.freeze_pml()`` to pin the same exterior for individual
frequency-domain operator jobs. Transient FWI uses the time integrator's
PML directly and needs no frequency snapshot.

Root patch FWI
--------------

``ImagingProblem(patches=...)`` evaluates assigned physical shots and per-shot
receiver apertures through a composite linearization:

.. code-block:: python

   patches = fs.PatchSet.around_sources(
       shots_per_patch=4, max_offset=4 * u.km, padding=2 * u.km,
   )
   problem = im.ImagingProblem(
       sim, controls=controls, observed=observed,
       frequencies=[3, 7.5], patches=patches, site=site,
   )
   prepared = problem.prepare_patches(edge_samples=True)
   prepared.plot()
   lin = problem.linearize()
   children = lin.jobs
   result = im.FWI(problem, [im.Stage([3, 7.5], 10)], optimizer=im.LBFGS()).run()

Preparation inspects geometry and acquisition without wave solves. Named meshed
material artifacts must already exist when explicitly preparing; ordinary
linearization first discovers the full-parent registry and material basis.
``prepared.storage_estimates`` reports available geometry input and preview
payload sizes; the preview size is ``None`` unless ``edge_samples=True`` was
requested. Wavefield and solver workspace estimates are unavailable before
frequency meshes are realized; those fields are ``None``.
The first stage evaluation also resolves objective scales and reduction mass
on the full parent. Children inherit those values. Original observation keys
determine canonical data rows, and shared coefficients receive contributions
from every applicable patch. Global regularization is evaluated once.

Each stage pins its complete baseline materials for PML and captures a separate
realized wave mesh for every patch/frequency pair. Candidates retain those
meshes and PML values; a stage transition refreshes them. ``Stage(patches=...)``
overrides a problem policy. ``problem.restrict(patches=None)`` selects full-domain
execution. ``lin.jobs`` exposes every child; ``lin.job`` requires a single child.

To optimize only each patch's requested material core, pass:

.. code-block:: python

   updates = im.PatchUpdates(mode="local_serial", local_steps=1, check_every=1)
   result = im.FWI(problem, stages, optimizer=im.LBFGS(), patch_updates=updates).run()

Serial mode visits patches in prepared order and publishes accepted core changes
before the next patch. ``mode="local_parallel"`` starts all proposals from one
sweep baseline and averages overlap increments in native control coordinates,
including log controls. Coefficients outside participating cores stay fixed;
restricted regularization retains their connections to core coefficients.
Bounds and step limits also apply to the combined parallel result.

One local stage iteration is one sweep. Combined objective checks run after each
sweep by default; increases are recorded and updates retained. ``check_every=None``
disables periodic checks while retaining endpoint evaluations. History labels
local patch iterations separately from combined objective evaluations.

Stage metrics report elapsed wall time including preparation, evaluations,
reductions and checkpoint writes. ``summed_worker_seconds`` sums site-reported
native initialization, frequency tasks and postprocessing, including rejected
trials and combined checks. Sites without complete timing records report
``None`` and an ``unmeasured_native_runs`` count. Local modes also report
``summed_local_visit_seconds`` for proposal preparation and optimization;
that narrower measurement excludes combined checks.

Candidate caching retains a bounded number of points. An evicted point's owned
files remain available while callers hold its linearization or child operators,
then are released. Immutable stage inputs and failed-run diagnostics persist.

Patch checkpoints preserve immutable stages, frequency meshes, model epochs,
global L-BFGS history and partial local visits/proposals. Resume verifies those
artifacts and reopens the interrupted stage. Preserve the checkpoint's referenced
state files and the stage bundle when moving or archiving a run.

The current path accepts global Cartesian physical point shots, dense parent
point-receiver groups and independent waveform terms. Geometry/source-position
controls, globally encoded sources, preprocessing, receiver transforms and
receiver-diagonal probes are rejected. Local updates require material controls
and L-BFGS. PML certification and automatic construction retries remain deferred.

Control spaces
--------------

Blocks
~~~~~~

A :term:`control block` names one Sauce control registry block (or one family
of blocks). It is defined by where it lives (a subdomain or surface), its
basis (exactly one of ``spacing``, ``count``, ``nodes``) and, optionally, how
its values are constrained (``transform`` and ``limits``). Extent is never
authored; it is the subdomain's span measured from the profile's datum. Lengths accept
plain numbers in the model's units or Pint quantities.

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - Block
     - Sauce block(s)
     - Notes
   * - :class:`~frequensolve.imaging.DepthProfile` ``(prop, subdomain, datum="top", spacing | count | nodes, transform, limits, extrapolate)``
       and ``DepthProfile.bspline(..., degree=3)``
     - ``model.<id>`` (hat or B-spline map)
     - Vertical 1-D profile; ``datum`` says where depth is measured from
       (below). Hat nodes end at the subdomain boundaries, B-spline knots
       are open-uniform over the same span. Outside explicit ``nodes`` the
       update is zero unless ``extrapolate="hold"`` continues the end values.
   * - :class:`~frequensolve.imaging.GridParameters` ``(props, subdomain=None, spacing | shape | grid | nodes, degree=1, coordinate_system, pin_zero, transform, limits, extrapolate)``
     - one ``model.<id>`` per property (tensor-hat lattice or tensor B-spline)
     - For inspecting tensor layouts only. Active inversion and extensions
       require a supported basis such as a property mesh. The lattice covers
       the subdomain's bounding box or the whole model. Nodes
       without support are frozen (see below). An explicit ``grid`` over part
       of the subdomain updates only its span unless ``extrapolate="hold"``
       continues the boundary rows and columns to the domain edges. A
       ``degree`` above one, or explicit per-axis ``nodes`` in a named
       coordinate system, gives a tensor B-spline; ``pin_zero`` fixes rows or
       columns at zero (see :ref:`imaging-tensor-grids`).
   * - :class:`~frequensolve.imaging.MeshParameters` ``(prop, subdomain, frequency, epw)``
     - ``model.<id>`` (mesh-native nodal controls)
     - Sauce sizes and prunes the property space; the coefficient count is
       known after the first linearization.
   * - :class:`~frequensolve.imaging.InterfaceParameters` ``(surface, maximum_displacement, feasibility_band)``
     - ``model.<id>`` (implicit-surface control)
     - Coefficients of a radial-basis surface; Sauce defaults the limiter and
       band to 0.25 and 1.0 times the support radius.
   * - :class:`~frequensolve.imaging.SourceParameters` ``(sources="all", position, mechanism, signature, signature_df)``
     - ``source.<i>.{position, mechanism, signature, signature_df}``
     - One block per source and quantity; complex blocks are packed
       real-interleaved.
   * - :class:`~frequensolve.imaging.ReflectivityParameters` ``(parameterization, fields=[ReflectivityField(...)])``
     - ``reflectivity.<name>``
     - Joint reflectivity fields (see :ref:`imaging-extension`); no transform
       or limits.

.. code-block:: python

   space = im.ControlSpace(
       vp=im.DepthProfile("vp", "sediment", spacing=25 * u.m, transform="log", limits=(1450, 3500)),
       rho=im.DepthProfile.bspline("rho", "sediment", count=20, transform="log"),
       salt=im.InterfaceParameters("salt_top", maximum_displacement=150 * u.m),
       src=im.SourceParameters(position=True, signature=True),
   )
   salt_model = im.ControlSpace(
       vp=im.MeshParameters("vp", "salt_body", frequency=8 * u.Hz, epw=2.0),
       rho=im.MeshParameters("rho", "salt_body", frequency=8 * u.Hz, epw=2.0),
   )

A single block can be passed directly as ``controls=``. ``limits=(lo, hi)``
are value limits in physical units that the optimizer enforces as bound
constraints; they are optional and independent of extent.
``extrapolate="hold"`` needs a solver whose ``--capabilities-json`` catalog
lists ``physics.control_map.extrapolate_hold``: older builds ignore the key, so
local and SLURM sites refuse such a job with
``frequensolve.solver.SolverFeatureError`` unless the solver policy is ``off``.

Blocks and coefficients
~~~~~~~~~~~~~~~~~~~~~~~

The space fixes the vector: blocks are contiguous in the order they were
declared, coefficients keep their native order inside each block, and this
ordering is what Sauce receives as ``controls.active``. It does not depend on
material allocation, MPI rank count or thread count.

.. code-block:: python

   space.keys                   # ('vp', 'rho', 'salt', 'src')
   space = problem.space        # the same space, resolved against the simulation
   space.blocks                 # ('model.vp', 'model.rho', 'model.salt_top', 'source.1.position', ...)
   space.size, space.sizes      # optimizer vector length and per-block sizes
   space.restrict(["vp", "src.signature"])      # ordered subspace by key or address
   space.zeros(), space.random(seed=1)
   blocks = space.unpack(space.zeros())        # {'model.vp': array, 'model.rho': array, ...}
   space.pack(blocks)                          # back to one ControlVector
   space.bounds                 # optimizer-coordinate bounds derived from limits

For a labelled material block, ``space.pack({"vp": profile})`` converts
declared units and aligns the named axes to the block's coordinates.
Transposing the array or reversing a labelled depth axis preserves the
physical values. Plain arrays keep the flat Sauce ordering used by
``vector.blocks()``. Grid coefficients vary fastest along the first axis.
A gradient array reports the control unit in ``coefficient_units``. For
dimensionless losses such as focusing, ``units`` is its reciprocal. When the
objective unit is unknown, the gradient leaves ``units`` unset.

Everything that depends on the layout (``blocks``, ``size``, ``slices``,
``zeros`` ...) needs the blocks resolved against a simulation: the number of
profile nodes follows from the subdomain's span, and source blocks expand to
one block per source. ``controls.bind(simulation)`` does that on its own
(and exposes the ``controls`` payload Sauce receives); the problem does it
when it is declared, so ``problem.space`` is the resolved space.

Control coefficients are real. For ordered coefficients :math:`\theta_i` and
basis functions :math:`B_i(x)` the control field is
:math:`s(x) = \sum_i B_i(x)\,\theta_i`. The ``identity`` transform adds this
field to the reference property; the ``log`` transform multiplies the
reference by :math:`\exp(s)` and is the natural choice for positive
properties such as velocity, slowness, density and moduli. Zero coefficients
reproduce the reference model exactly. Identity coefficients use the
property's units; log coefficients are dimensionless.

A :class:`~frequensolve.imaging.DepthProfile` without ``degree`` is a hat
profile: coefficient ``i`` sits at node :math:`x_i` and neighbouring values
are joined by piecewise-linear hat functions, so at most two coefficients
contribute at any point and evaluation, :term:`JVP` and :term:`VJP` scatter
cost constant work per quadrature point. ``DepthProfile.bspline`` uses a
B-spline basis (cubic by default) when higher-order continuity is wanted.

A depth profile is always vertical. Its ``datum`` says where depth is
measured from; ``spacing``, ``count``, ``nodes`` and ``limits`` are measured
in that frame:

.. code-block:: python

   im.DepthProfile("vp", "sediment", count=40)                       # datum="top": depth below the layer's upper surface
   im.DepthProfile("vp", "sediment", datum="global", count=40)       # the model's global vertical coordinate z
   im.DepthProfile("vp", "sediment", datum="below_seabed", count=40) # a coordinate system registered on the simulation
   im.DepthProfile("vp", "sediment", datum="bottom", count=40)       # depth below a named model surface

- ``"top"`` (default) follows the subdomain's upper surface, which is the
  natural choice for a 1-D column beneath bathymetry; the surface-relative
  system Sauce evaluates it in is created internally.
- ``"global"`` uses global ``z``; the extent is the subdomain's
  ``[min(upper surface), max(lower surface)]``.
- A coordinate-system name uses that system's single vertical axis
  (direction ``z``), oriented by the axis' ``positive``; a user-authored
  seabed-relative system is the typical case.
- A model-surface name measures depth below that surface; the extent is the
  subdomain's span measured from it and need not start at zero.

The keywords win over names; a name that is both a coordinate system and a
surface is rejected as ambiguous. Rendered profiles use the ``depth``
dimension (``z`` for ``"global"``) and plot vertically, depth increasing
downwards.

.. _imaging-tensor-grids:

Tensor grids
~~~~~~~~~~~~

.. important::

   Sauce disables active tensor hats and tensor B-splines for inversion
   and extended imaging. The example below inspects an existing layout.
   For derivatives use ``im.MeshParameters``. For regular Cartesian RTM
   images use ``ImageKernelJob``. A display grid can still sample a
   meshed gradient with ``linearization.gradient.to_grid(grid, "vp")``.

A :class:`~frequensolve.imaging.GridParameters` block is the tensor product
of one 1-D basis per axis, independent of the mesh, with the coefficients
stored first axis fastest. With ``spacing``, ``shape`` or ``grid`` and the
default ``degree=1`` it is the compact ``tensor_hat`` lattice. ``degree`` (one
integer, or a mapping of axis name to degree with missing axes 1) turns an
axis into a B-spline of that degree on the same nodes, and explicit per-axis
``nodes`` (increasing breakpoints, possibly nonuniform) in a
``coordinate_system`` always give a ``tensor_bspline`` map with open knots:
degree ``p`` on ``m`` breakpoints has ``m + p - 1`` coefficients, and degree
one is the hat basis on the breakpoints.

The node of a coefficient is its hat node or, along a B-spline axis, its
Greville abscissa; with open knots the first and last abscissae are the end
breakpoints. Limits against a varying reference are evaluated at these nodes,
also in surface-relative systems (each axis must follow one physical
direction), so for degree above one they bound the coefficients rather than
the field between nodes. ``pin_zero`` fixes the coefficients whose node
matches a listed coordinate at zero (lower = upper = 0); an unknown
coordinate raises and lists the available ones. ``extrapolate="hold"`` clamps
every axis into its span, so a pinned edge column makes the update taper to
zero at it and stay zero beyond it.

A smooth land depth profile blended laterally between a few anchors is cubic
in depth below the sediment surface and linear in ``x``, held on the land
side and tapering to zero at a pinned offshore anchor:

.. code-block:: python

   simulation.add_surface_coordinate_system("seabed_depth", "seabed", normal="down")
   land = im.GridParameters(
       "vs", "sediment",
       coordinate_system="seabed_depth",      # x, and z = depth below the seabed (km)
       nodes={"x": [0.45, 0.90, 1.27, 1.60], "z": np.linspace(0.0, 0.15, 6)},
       degree={"z": 3},                       # x stays linear (degree 1)
       transform="log", extrapolate="hold",
       pin_zero={"x": [1.60], "z": [0.15]},   # offshore anchor and bottom row stay at the reference
   )
   space = im.ControlSpace(vs=land).bind(simulation)
   space.block("vs").control.shape            # (4, 8): 4 anchors x (6 + 3 - 1) depth coefficients
   space.block("vs").coords["z"]              # Greville depths 0, 0.01, 0.03, ..., 0.14, 0.15

Every ``x`` anchor carries its own depth profile; equal coefficients on the
0.45, 0.90 and 1.27 km columns give one land profile. West of 0.45 km the
0.45 km column holds, between 1.27 and 1.60 km the update fades linearly to
zero, and offshore of 1.60 km and below 150 m the property stays at the
reference.

.. _imaging-support:

Support masks and conditioning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A coefficient whose basis support does not intersect its subdomain has zero
sensitivity; one with a sliver of support has nearly zero. With level-set
surfaces, background nodes inside the body and interface nodes far from the
zero level set are in the same situation. Left in the optimizer vector, such
coefficients wreck the conditioning.

Sauce measures the support of every coefficient as its derivative measure at
the baseline, :math:`s_i = \sum_q w_q\,|\partial m/\partial c_i(x_q)|` over the
quadrature samples visited during material interpolation, applies the
relative threshold ``min_support`` (default :math:`10^{-2}` times the block's
median nonzero :math:`s_i`) and writes one packed bitmask per block into the
control state. The rule covers hat, B-spline and tensor-hat nodes outside a
subdomain, background blocks masked by a level-set blend, interface nodes
whose basis never meets the feasibility band, and reflectivity fields; mesh
controls are pruned natively and report full support.

FrequenSolve applies the mask: frozen coefficients are excluded from the
optimizer vector, written as zeros in Sauce vectors and states, and dropped
from read-back gradients.

Every frequency task of a multi-frequency linearize measures support on its
own mesh, but the optimizer vector is shared by all tasks, so a coefficient is
supported only if every task supports it (logical AND of the per-task masks).
A coefficient that one task cannot resolve would otherwise be moved by the
other tasks' gradients alone, and the frozen set would depend on which
frequency happens to be task 1.

.. code-block:: python

   problem.space.support["vp"]          # boolean mask, False = frozen
   problem.space.frozen_indices
   v.to_xarray("vp", frozen=float("nan"))   # render frozen nodes as gaps
   v.plot("vp")                          # frozen nodes appear as gaps

Because level-set support depends on the state, the mask is taken from the
first linearization of each stage and held fixed for that stage (the vector
dimension cannot change inside a stage solve), then refreshed at the stage
transition; nodes that become supported as an interface moves are picked up
by the next stage. ``ImagingProblem(min_support=...)`` and
``Stage(min_support=...)`` change the threshold. Before the first
linearization FrequenSolve uses a geometric fallback for layered models
(exact for 1-D profiles in any datum, the bounding box in the control's
frame for tensor grids), and
``space.with_support({...})`` installs an explicit mask.

State versus vector
~~~~~~~~~~~~~~~~~~~

Sauce distinguishes the complete baseline (every block) from directions and
covectors (active blocks only). Two vector types mirror that:

- :class:`~frequensolve.imaging.ControlState` is the complete baseline over
  every block. ``problem.state`` is the current one;
  ``state.with_update(vector)`` returns a new state, ``state["vp"]``,
  ``state.to_xarray()``, ``state.plot()`` and ``state.save``/``load`` are
  available.
- :class:`~frequensolve.imaging.ControlVector` lives on an active subspace
  (``space.restrict(...)``): gradients, directions and updates. It supports
  ndarray arithmetic, ``v["vp"]``, ``v.to_xarray()``, ``v.to_mesh()``,
  ``v.per_source()`` for source blocks, ``v.plot()``, ``v.norm()``,
  ``v.dot(w)``, ``v.clip()`` to the bounds, and ``save``/``load``.

In a combined control Dataset, compatible blocks share coordinates. If two
profiles use different depth nodes, later blocks have a qualified axis name
such as ``rho__depth``. The coordinate stores its original name in
``control_axis`` so ``space.pack`` can reconstruct both profiles.
A single-block export keeps the usual axis names.

Plain ndarrays are accepted everywhere a typed vector is.

Material and interface blocks start at the coefficients FrequenSolve authors
into the simulation. Every other block (source positions, mechanisms and
signatures, reflectivity fields, mesh blocks) starts at a baseline only Sauce
knows, exported by ``controls.state_output`` together with the mechanism
``/scaling/<block>`` and ``/scaling_units/<block>``. The first linearize at the
authored point requests that export (registry discovery) and adopts it:
``problem.state`` then carries Sauce's baseline for those blocks and
FrequenSolve's values for material and interface blocks. On a space with such
blocks, asking for ``problem.state``, ``problem.vector()`` or
``problem.state_from(...)`` before any linearize runs that value-only
discovery linearize first, so an optimizer never starts (or steps) from a
placeholder mechanism. Material/interface-only spaces are known locally and
submit nothing; ``problem.dry_run()`` never submits.

.. _imaging-source-coordinates:

Source control coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~

``source.<i>.position`` is in metres, as Sauce exports it, whatever units the
simulation authors its source points in: FrequenSolve converts to and from
the points' coordinate units (a point's own units, else the simulation's
default length: ``m`` unless ``Project(units=...)`` or ``units.defaults``
say otherwise) when it builds placeholder
baselines and when :meth:`~frequensolve.imaging.ImagingProblem.simulation_at`
moves a source. Signatures are dimensionless multipliers.

``source.<i>.mechanism`` needs more care. Sauce stores mechanisms in the
nondimensional units of the task that writes them, and with robust runtime
scaling those units depend on the task frequency: one physical source has
different coordinates in the 5 Hz and 6 Hz tasks of one job. State exports
record ``/scaling/<block>``, the physical strength of one stored coordinate
(:math:`s_t` in task :math:`t`), but direction and covector vectors stay in
the executing task's coordinates. FrequenSolve therefore fixes one reference
scale :math:`s_\mathrm{ref}` per mechanism block and uses
:math:`y = \text{physical} / s_\mathrm{ref}` as the optimizer coordinate:

- :math:`s_\mathrm{ref}` is task 1's ``/scaling`` of the first discovered
  registry baseline (``problem.mechanism_scaling``). It is fixed for the
  problem's lifetime: :meth:`~frequensolve.imaging.ImagingProblem.restrict`
  views and stages with other frequencies,
  :meth:`~frequensolve.imaging.ImagingProblem.with_controls` and checkpoint
  resume keep it (checkpoints record it, and a resume under another reference
  is rejected).
- Every linearize of a space with active mechanism blocks requests each
  task's ``state_output`` and reads :math:`s_t` from it.
- A direction enters task :math:`t` as :math:`y\,s_\mathrm{ref}/s_t`; task
  covectors are converted back and summed,
  :math:`g = \sum_t g_t\,s_\mathrm{ref}/s_t`, for the gradient, ``J.H`` and
  the Gauss-Newton normal
  :math:`\sum_t (s_\mathrm{ref}/s_t)^2 J_t^{\mathsf T} W J_t`.
- States carry ``/scaling`` = :math:`s_\mathrm{ref}`, so Sauce rescales staged
  ``controls.state`` values into each task's units. A state written with
  another ``/scaling`` is converted on assignment; a mechanism block without
  one is taken as reference coordinates.
- ``simulation_at`` installs the physical source :math:`y\,s_\mathrm{ref}`.

Without the conversion the per-task pieces stay mutually adjoint (dot tests
pass) while the gradient of a multi-frequency objective is wrong by the
factors :math:`s_\mathrm{ref}/s_t`; ``problem.check()`` includes a Taylor test
that detects it.

External input hashing
----------------------

FrequenSolve uses the following settings by default. To change them, set the
policy before creating jobs or inversion problems. The setting applies across
the Python process and to child processes started afterwards.

.. code-block:: python

   fs.configure_input_hashing("auto", max_bytes=256 * 1024**2)

* ``auto`` (default) hashes content up to and including ``max_bytes`` (256 MiB)
  and uses the same metadata as ``light`` for larger files.
* ``full`` hashes file content regardless of size.
* ``light`` uses file names, sizes and modification times for all external
  data files. This can miss edits that preserve those values.
* ``off`` avoids external data reads for hashing and forces job execution.
  The SDK still checks job descriptions, solver contracts and checkpoint
  integrity. Existing optimizer evaluations in memory have their own cache.

Both ``auto`` and ``full`` reuse cached digests across jobs and FWI evaluations.
The bounded in-memory cache checks the device, inode, size and nanosecond
modification and change times before reusing a digest.

Use ``fs.configure_input_hashing()`` to restore the defaults. The same
settings are available through ``FS_INPUT_HASHING`` and
``FS_INPUT_HASH_MAX_BYTES``. Use full mode when you need content verification.
Changing policy may invalidate saved results.

Observed data and misfit
------------------------

Observed data comes from a finished forward job, a trace store, a
:class:`~frequensolve.seismic.traces.TraceDataset`, or a mapping of receiver
groups to files; frequencies are inferred when the source declares them.
Receiver-group names must match the simulation's acquisition, because the
misfit pairs observed and simulated groups by name.

An imaging problem uses the point loads of the forward job that produced its
observations, including automatic Gaussian widths. Other observed data use
the forward default. Pass ``point_source="dirac"`` to ``ImagingProblem`` for
singular loads. A Gaussian width follows the reference model at the source, so
model updates do not change it. Source position, mechanism and strength
derivatives treat a Gaussian source as a point at its center.

.. code-block:: python

   observed = im.ObservedData(observed_job)                       # frequencies from the job
   observed = im.ObservedData({"seabed": "obs.h5", "das": "das.h5"}, frequencies=[3.0, 5.0])
   observed = im.ObservedData(observed_job, derivatives={"df": observed_df_job},
                              source_basis="source_geometry", missing="zero")

The misfit maps one to one onto Sauce's objective terms: a loss (``l2``,
``huber``, ``student_t``), a comparison (``waveform``, ``phase_derivative``,
``spectral_derivative``),
a normalization (``explicit`` with scale ``1.0`` by default, ``observed_rms``, or
``Normalization.balance_artifact(file)`` written by a ``calibrate`` job),
per-group weights, preprocessing hooks and a receiver projection.

The default reduction is ``sum``: ``Misfit.l2()`` uses half the summed squared
residual after weighting and preprocessing, with no automatic amplitude
normalization. Explicit RMS scaling and weighted-mean reduction remain available.
To reproduce the previous defaults, use
``normalization=im.Normalization.observed_rms(reduction="weighted_mean")``.
Changing these settings affects objective and gradient magnitudes and the
relative strength of regularization and other objective terms.

.. code-block:: python

   misfit = im.Misfit.huber(
       delta=1.345,
       preprocess=[im.Preprocess.offset_taper(d0=100 * u.m, d1=250 * u.m)],
   )
   misfit = im.Misfit(loss="l2", comparison="phase_derivative", normalization="observed_rms")
   misfit = im.Misfit.terms(
       im.ObjectiveTerm("hydrophone", loss="huber", weight=1.0),
       im.ObjectiveTerm("das", loss="l2", comparison="phase_derivative", weight=0.3),
   )
   misfit = im.Misfit.l2(projection=im.ReceiverProjection.up_down(impedance=1.5e6))

For joint waveform and full-complex frequency-derivative FWI, use independent
terms. Each term defaults to unit scale and sum reduction; choose explicit scales
or observed-RMS normalization to balance terms with different units. The
derivative is with respect to Hz at fixed Laplace damping, not a phase quotient.
Supply matching ``df`` observations and the same source-derivative policy.

.. code-block:: python

   misfit = im.Misfit.terms(
       im.ObjectiveTerm("seabed", id="u", weight=0.5),
       im.ObjectiveTerm("seabed", id="uf", weight=0.5,
                        comparison=im.Comparison.spectral_derivative()),
   )

The material ``linearize`` receiver-probe diagonal supports both terms under
the same DPG/frozen-Gram, shared dense receiver, no-preprocessing restrictions.
It includes the derivative term's triangular adjoint and mixed material/frequency
contribution; it is not the waveform-only diagonal.

Higher-order derivatives and smooth time windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For orders up to four, select the existing spectral-data workflow on the
problem. It applies the same derivative or polynomial window to every waveform
term and carries that selection through ``linearize``, ``J``, ``J.H`` and
``normal``. This is a derivative-data objective, not a derivative of an ordinary
FWI gradient.

.. code-block:: python

   problem = im.ImagingProblem(
       simulation, controls=controls, observed=im.ObservedData(observed_job),
       frequencies=[1.0-0.2j, 2.0-0.2j, 3.0-0.2j],
       misfit=im.Misfit.l2(), site=site,
       kernel_derivative={"axis": "fourier", "residual": "derivative", "order": 4},
   )
   linearization = problem.linearize(gradient=True)

   # Polynomial coefficients in physical seconds: p(t) = (t / 3 s)^4.
   windowed = problem.restrict(kernel_derivative={
       "axis": "fourier", "residual": "window",
       "window": [0, 0, 0, 0, 1 / 3**4],
   })

To export separate control gradients for orders 0–4 in one job, use a
``ControlGradientJob`` on a simulation with bound controls:

.. code-block:: python

   job = im.ControlGradientJob(
       "spectral_orders", simulation, frequencies, kind="rtm",
       observed={"seabed": observed_path}, gradient="gradient.h5",
       objective_file="objective.h5",
       kernel_derivative={"axis": "fourier", "residual": "derivative",
                          "order": 4, "source_derivative": "total",
                          "export_lower_orders": True},
   )
   site.run(job, check=True)
   gradients = [job.gradient_file(derivative_order=k) for k in range(5)]

Each order has its own objective and gradient, aggregated across frequency tasks.
The forward hierarchy and factorization are shared; independent adjoints still
require 15 solves, for 20 total instead of 30 across separate jobs. This export
counts solves per frequency and RHS batch; it does not create multiple saved
linearizations or matching Hessian diagonals.

Material-control Born traces and LSRTM gradients use the same selection with a
``derivative`` or ``window`` residual:

.. code-block:: python

   window = {"axis": "fourier", "residual": "window", "window": [1.0, 0.0, 20.0]}
   born = im.ControlGradientJob(
       "born_window", simulation, frequencies, kind="born",
       direction="direction.h5", kernel_derivative=window,
   )
   lsrtm = im.ControlGradientJob(
       "lsrtm_window", simulation, frequencies, kind="lsrtm_gradient",
       direction="direction.h5", observed={"seabed": observed_path},
       gradient="lsrtm_gradient.h5", objective_file="lsrtm_objective.h5",
       kernel_derivative=window,
   )

``born`` writes one Born trace group per order with a nonzero series weight,
for example ``seabed_inc`` and ``seabed_inc_d2f``. These are the planes an
``fwi_operator`` JVP writes. Combine them with ``a_k/(-2*pi*i)**k`` (Fourier) or
``a_k/(2*pi)**k`` (Laplace) to form the window trace. ``lsrtm_gradient`` returns
the exact control gradient of half the squared linearized series residual, and
that objective. They equal the ``linearize`` gradient plus ``normal(direction)``
of the same misfit, at ``3*(order+1)`` solves per batch. A ``jet`` is rejected as
for ``FWIOperatorJob``: one Born trace set cannot represent separate per-order
objectives. ``ImageKernelJob`` keeps ``kernel_derivative`` for ``rtm`` only.
Cartesian image directions build their Born load on the image grid and have no
spectral Born jet.

Observations must contain the matching orders at the same complex frequencies
and source-derivative policy. Generate them with a ``forward_df`` job and
``derivative_order=4``; use its complete trace store as ``observed``. The groups
are named ``<group>_df``, ``<group>_d2f``, through ``<group>_d4f``. This route
does not use the first-order ``ObservedData(derivatives={"df": ...})`` binding.
Canonical time-domain trace stores may instead supply traces from which the
reader computes the corresponding damped time moments. Physical-shot field
data need not be pre-encoded:

.. code-block:: python

   observed = im.ObservedData(
       im.TraceStoreRef("field_traces.h5"), source_basis="source_geometry",
   )
   problem = im.ImagingProblem(
       simulation, controls=controls, observed=observed,
       frequencies=[1.0-0.2j, 2.0-0.2j, 3.0-0.2j],
       kernel_derivative={"axis": "fourier", "residual": "derivative", "order": 4},
   )

The reader applies the simulation's source encoding to each observed order
using physical source IDs, for both dense and sparse receivers. Encoding
weights are held fixed during this combination; derivatives of frequency-varying
encoding weights are not added. Trace geometry, components, units and frequency
conventions must still match the simulation.

At ``f - i*sigma``, the effective amplitude window is
``p(t) exp(-2*pi*sigma*t)``. For ``p(t)=t**n``, its peak is at
``n/(2*pi*sigma)`` seconds. Least squares squares this amplitude weighting;
a finite sampled frequency band is not an exact full-band time-domain norm.
Window coefficients are converted to complex Fourier-derivative weights
automatically. ``axis="laplace"`` instead differentiates the imaginary
frequency coordinate; it does not enable damping by itself.

For a different polynomial on each receiver/source-field pair, supply an
explicit degree and HDF5 coefficient tables instead of a common list::

   kernel_derivative={
       "axis": "fourier", "residual": "window", "order": 4,
       "window": {"seabed": "windows.h5:/coefficients"},
   }

Each real table has shape ``(order+1, global_receiver, source_field)`` in
Python/HDF5 ordering, with ascending powers of seconds and shared coefficients
across components. Paths resolve from the project. Every objective receiver group
requires a table. Use unencoded shots for physical offset-dependent windows;
an encoded shot has no single physical source offset. The solver caches only
the active source batch and local receivers, and uses the same coefficients
for observations, predictions and adjoints without extra propagation stages.
This option requires dense point receivers without averaging, global trace
preprocessing or frequency/material dependence. It does not support WRI or
probe diagonals. Keep coefficient files fixed with the saved objective state.
A shifted polynomial has an earlier lobe: a direct-arrival zero is not a causal
mute and does not necessarily suppress earlier refracted arrivals.

To specify explicit receiver/shot delays in seconds, prepare the frozen table
with the SDK helper. Delays can be picked first arrivals, geometric direct
arrivals, or eikonal receiver times (transpose the source-major eikonal array)::

   table = im.write_receiver_window("windows.h5", delay_seconds)
   kernel_derivative = {
       "axis": "fourier", "residual": "window", "order": 4,
       "window": {"seabed": table},
   }

``delay_seconds`` has shape ``(global_receiver, source_field)``. An HDF5 dataset
can be passed directly. Preparation streams bounded receiver/source blocks.
Bare picks are seconds. Pint quantities and picks with xarray or HDF5 ``units``
attributes are converted to seconds before expanding the polynomial.
The default polynomial is ``(t-delay)**4``; ``coefficients=[...]`` shifts any
common polynomial of degree at most four. The helper creates a new file and
never overwrites existing objective data. This adds no propagation stages.

Instantaneous traveltime inferred from ``u_f/u`` is not automatically a first
arrival: interfering events and weak amplitudes can make it unreliable. If it
is used to estimate delays, screen the estimates first and freeze them before
linearization. The solver does not differentiate receiver-window delays, and
no automatic instantaneous-traveltime picking is performed by this helper.

This path supports native material controls in acoustic, elastic and coupled
DPG with frozen Gram derivatives. Sources are fixed; projection, FWIME,
Galerkin and the shared receiver-probe diagonal are not supported here.
Separate independently weighted order terms still use separate problem views;
the existing joint ``u``/``u_f`` comparison remains available as above.

A ``phase_derivative`` comparison combined with a Fourier ``window`` (or
``derivative``) selection is the windowed instantaneous traveltime: Sauce
compares the traveltime of the windowed trace ``p(t) x(t)`` (times the Laplace
damping) instead of ``x(t)``, in one hierarchy one order above the window
degree (at most three)::

   signature = fs.SourceSignature(wavelet, frequencies=f, laplace=[-0.05],
                                  derivative_order=2)
   problem = im.ImagingProblem(
       simulation, controls=space, observed=observed,
       misfit=im.Misfit(comparison=im.Comparison.phase_derivative(
           source_derivative="total", array=im.SyntheticArray.gaussian(sigma=fs.Q_(20, "m")))),
       kernel_derivative={"residual": "window", "window": [0.0, 1.0],
                          "source_derivative": "total"},
   )

``window=[0, 1]`` weights by ``t exp(-2*pi*sigma*t)``, which peaks at
``1/(2*pi*sigma)`` seconds, so later arrivals dominate the attribute. Every
objective term must be a phase or wavenumber comparison with the same source policy; floors,
synthetic arrays and robust losses act on the windowed pair. A total source
above first order needs point-force sources and a signature exported with
``derivative_order`` at least the window degree plus one; Sauce then mixes the
total-source planes exactly from frozen ones. Receivers must be frequency
and material independent (a DAS gauge built from constant-weight velocity
differences, i.e. strain rate). One gradient costs ``2*(degree+2)`` solves.
Exact higher derivatives come from ``TransferFunction.frequency_jet``, which
``SampledWavelet``, ``GainDelay`` and products implement through any order.

The traveltime constrains timing along the source path but is nearly blind to
moveout across the cable. ``Comparison.wavenumber`` compares the instantaneous
wavenumber of the same series along the receiver line, i.e. the local phase
velocity ``omega/|k|``. Combine both in one windowed misfit::

   array = im.SyntheticArray.gaussian(sigma=fs.Q_(10, "m"))
   misfit = im.Misfit.terms(
       im.ObjectiveTerm("das", id="traveltime", loss=im.Loss.student_t(c2=0.09),
                        comparison=im.Comparison.phase_derivative(
                            source_derivative="total", array=array)),
       im.ObjectiveTerm("das", id="moveout", loss=im.Loss.student_t(c2=1e-4),
                        comparison=im.Comparison.wavenumber(
                            source_derivative="total", array=array)),
   )

Consecutive channels form pairs; each channel pools their cross-products
``conj(S_a) S_b`` and midpoint energies (adjacent pairs only, or by an array's
distance to the pair midpoints) and compares ``k = (2/H) atan(N/(2D))``. That is
``Im(conj(S) dS/ds)/|S|^2`` in the continuum and exact for a plane wave up to
spatial Nyquist: with 10 m channels a 400 m/s wave at 15 Hz has ``k h = 2.4``,
where a smoothed derivative stencil would alias and reverse the measured
moveout. A wave travelling towards increasing channel index gives
``-omega/c``. ``measure="slowness"`` compares ``k/(2*pi*f)`` in s/m. Pairs farther
apart than ``max_spacing`` (default 2.5 times the median spacing) are not
formed. The comparison needs dense output-channel rows, i.e. ``fwi_operator``
actions (``linearize``, ``vjp``, ``jvp``, ``normal``), and costs no solves beyond
the traveltime's hierarchy.

Nonlinear spectral attributes can compose those saved derivative-data
states through ``SpectralJetLinearization``::

   # One frequency or a band; observations include orders zero through three.
   jets = im.SpectralJetLinearization.from_problem(problem, order=3)
   curvature = jets.attribute(im.SpectralAttribute(
       "log_curvature", time_scale=4.0, relative_floor=0.05,
   ))
   value, gradient = curvature.value, curvature.gradient()
   tangent = curvature.jvp(direction)
   normal_direction = curvature.normal(direction)

The moments are ``M[k] = U_f^(k) / (-2*pi*i)**k``, in powers of seconds;
they are raw derivatives, not factorial-scaled Taylor coefficients. Available
attributes are ``phase_slope`` (real normalized first moment),
``amplitude_slope`` (imaginary normalized first moment), ``log_curvature``
(complex ``M2/M0 - (M1/M0)**2``), ``normalized_jet`` (the complex moment vector
divided by its regularized norm), and ``relative_time`` (the difference of
two complex polynomial-windowed first moments). ``waveform`` and
``windowed_waveform`` provide reference objectives. The phase-slope attribute
has the travel-time sign under Sauce's Fourier convention.

To compare progressively later arrivals, apply a fixed polynomial before
forming traveltime. A degree-k window requires moments through k+1::

   jets = im.SpectralJetLinearization.from_problem(problem, order=4)
   later = jets.attribute(im.SpectralAttribute(
       "phase_slope", window=[0, 0, 0, 1], time_scale=4,
       relative_floor=0.005, confidence_floor=0.05,
       loss="student_t", loss_scale=0.03,
   ), pool=receiver_pool)
   gradient = later.gradient()
   frequency_parts = later.gradient_tasks()  # sum equals gradient
   order_two = jets.through_order(2).attribute(
       im.SpectralAttribute("normalized_jet", time_scale=4))

``window`` coefficients multiply ascending powers of time in seconds. For
``[0, 0, 0, 1]``, traveltime compares the stabilized first moment of ``t**3*u``;
with damping alpha, the effective window is ``t**3*exp(-alpha*t)``. Gaussian
receiver pooling acts on the windowed signal's energy and cross-products.
Floors and observed confidence are recomputed from the windowed observations;
the exact derivative includes both windowed numerator and denominator.
``through_order(0)`` makes normalized jets a stabilized complex-phase objective.
Saved planes are reused across objectives. Each derivative order uses one
standard job over the whole band; distinct orders and objective VJPs currently
remain separate jobs, without shared PDE factorization between them. Frequency
rows are kept separate in receiver pooling and RMS floors. The attribute loss
averages over all rows; equal receiver counts give an equal-frequency average.

All ratios use ``conj(M0)/(abs(M0)**2 + epsilon**2)`` with fixed observed-group
RMS floors; confidence weights are also fixed from observations. Each group is
one frequency, term, shot and component. ``time_scale`` nondimensionalizes moments;
``early_window`` and ``late_window`` are ascending polynomial coefficients in
seconds, shared or shaped ``(receiver rows, coefficients)``. Relative timing
needs one derivative beyond the higher window degree. The default early window
is unity and the late window is quadratic, both multiplied by the complex
frequency's damping. These are broad windows, not isolated event picks.

Losses average squared attribute residuals over rows and feature components.
Use ``row_weights=`` to multiply each row's squared attribute residual by a
fixed, nonnegative objective weight. The residual and its Jacobian receive
the square root of that weight; observed confidence multiplies it. Floors,
attribute values, and the full-row-count reduction remain unchanged. This
avoids a trace-amplitude taper being cancelled by a normalized attribute.

For example, with individual physical shots and horizontal coordinates in
kilometres, taper long offsets with ``1 / (1 + sqrt(d / 1 km))``::

   offset_km = abs(source_x_km[:, None] - receiver_x_km[None, :])
   trace_weights = (1 / (1 + np.sqrt(offset_km)))[:, None, :]
   weights = jets.weights_from_traces(trace_weights)
   curvature = jets.attribute(
       im.SpectralAttribute("log_curvature", time_scale=4.0),
       row_weights=weights,
   )

``weights_from_traces`` aligns a dense ``(source RHS, component, receiver)``
table with canonical saved row keys, including reordered or sparse selections.
The example has one pressure component. With multiple objective terms, pass
a dictionary of tables keyed by term ID. Encoded shots generally have no
single physical offset; construct physical offset weights with unencoded
shots. Weights stay fixed in all derivative and Gauss--Newton actions; no
derivatives of weights derived from the current model are taken. The standalone
``SpectralAttribute.linearize`` method accepts the same ``row_weights=`` keyword.
Standard serialized misfits already support ``Preprocess.trace_weight``,
``Preprocess.offset_taper`` and ``Preprocess.offset_power``. These native hooks
are separate from weighting a composed nonlinear spectral attribute.

The exact real-linear chain rule includes the regularized denominator. Finite
floors only approximately preserve gain/shift invariances. For signed or
complex seismic data, log curvature is a generalized attribute, not a positive
arrival variance. A normalized jet retains common phase and should not be
confused with a phase-invariant objective.

In particular, the ratio floor can introduce curvature even for one arrival.
Write ``r = abs(M0)**2 / (abs(M0)**2 + epsilon**2)``, ``mu = M1/M0`` and
``kappa = M2/M0 - mu**2``. Before time-scale normalization, the implemented
regularized curvature is ``r*kappa + r*(1-r)*mu**2``. For a single impulse at
time ``T``, the exact curvature vanishes but this expression becomes
``r*(1-r)*T**2``. Near the floor it therefore responds to amplitude changes,
even without any change in arrival spacing. Inspect floor activity and
residuals by offset before interpreting curvature gradients as spacing
sensitivity, especially with damped data and a group-wide amplitude floor.

An opt-in alternative, ``curvature_regularization="joint"``, computes
``(M0*M2-M1**2)*conj(M0)**2/(abs(M0)**2+epsilon**2)**2`` (before dividing
by ``time_scale**2``). This equals ``r**2*kappa``: it suppresses poorly
conditioned curvature instead of adding the single-arrival term. Its exact
real JVP/VJP differentiates both the complete numerator and denominator.
It still attenuates curvature near the floor and is not an unbiased estimator
of complex cumulants there. The default ``"separate"`` preserves earlier
results; select the joint form explicitly when comparing policies.

Set ``confidence_floor=0.05`` independently of, for example,
``relative_floor=0.005`` to lower the numerical ratio/jet floor without
simultaneously increasing weak-data confidence. With ``confidence_floor=None``
(the default), confidence uses ``relative_floor`` as before. A reliability
mask passed through ``row_weights`` remains frozen for the bound objective;
if it was selected using a reference model, keep it fixed during line search
and derivative checks. Updating such a mask changes the objective and is not
part of the returned model derivative.

Use ``loss="pseudo_huber"`` or ``loss="student_t"`` to reduce the influence
of large attribute residuals. ``loss_scale`` is a positive, fixed scale in
the attribute's units after ``time_scale`` normalization and before confidence
or objective weights. For an error magnitude ``a`` and scale ``delta``, these
losses are ``delta**2*(sqrt(1+(a/delta)**2)-1)`` and
``delta**2/2*log(1+(a/delta)**2)`` respectively. The latter is a radial
Student-t-style (Cauchy) penalty with unit quadratic curvature at zero.
Complex features use their magnitude; feature components are penalized
separately. Confidence and receiver weights multiply the resulting loss.
The API represents each robust loss as an exact transformed least-squares
residual, differentiates that transformation, and retains exact real JVP/VJP
actions. Its ``normal`` action is the positive semidefinite Gauss--Newton
matrix for this residual representation, not the full robust-loss Hessian.
If selecting a scale from starting residuals, hold it fixed throughout a line
search and derivative checks. Robust residual influence alone does not bound
the attribute Jacobian near a spectral null.

Synthetic arrays for instantaneous traveltime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``im.SyntheticArray`` on a phase-derivative comparison to combine nearby
receiver channels when estimating instantaneous traveltime::

   comparison = im.Comparison.phase_derivative(
       array=im.SyntheticArray.gaussian(sigma=fs.Q_(250, "m")),
       reliability="predicted",
   )
   view = problem.with_misfit(im.Misfit.student_t(comparison=comparison))
   reference = view.linearize()  # value and raw material gradient
   gradient = reference.gradient

   # Candidate values and gradients use the SAME reliability snapshot:
   trial = reference.trial(candidate, gradient=False)
   # After accepting a model, start a new reference with view.linearize(accepted).

The window constructors are ``gaussian(sigma=...)``, ``hann(radius=...)`` and
``uniform(radius=...)``. Length quantities are required. Gaussian weights are
``exp(-distance**2 / (2*sigma**2))``, truncated at three standard deviations
by default; ``truncate=...`` changes that cutoff. Hann weights are
``(1 + cos(pi*distance/radius))/2`` within the radius. Uniform weights are one
within the radius. All maps normalize weights at each center, including edges.
Omit ``array`` for individual traces or ``reliability`` to disable predicted
reliability. Both are opt-in. ``fs.ReceiverArray`` remains the acquisition's
physical receiver device; synthetic arrays combine existing output channels.

Arrays without predicted reliability run in the native multi-frequency workflow,
including gradient and optional receiver-diagonal probes in the same job. They
support dense point receivers and pool energy and cross-products before division.
The array map is prepared once; overlapping arrays reuse receiver samples.
Residual trace weights, including offset tapers, are supported. Optional
``confidence_floor=0.05`` adds fixed observed-power confidence using observed
group RMS; zero disables this extra confidence weighting. Predicted reliability
is a separate option and is not enabled by this setting.

With ``receiver_diagonal`` or ``receiver_blocks``, predicted reliability runs
in the native multi-frequency gradient job and supports residual trace weights.
The weight is predicted power divided by predicted power plus the squared
observed-RMS stabilization floor (pooled power when an array is selected).
It multiplies the loss outside Student-t and is frozen in the saved
linearization, including its probes and normal actions. ``confidence_floor``
also works on individual point traces. Without a probe request, the existing
Python composition retains explicit reliability snapshots across trial models;
that path requires frozen sources, L2/Student-t loss, scalar explicit
normalization and unprocessed point receivers. Frequencies, terms, shots and
components remain separate. The Student-t ``nu`` and ``c2`` retain their usual ``Loss`` meaning.
Generate synthetic observations with ``FrequencyDomainJob(...,
phase_derivatives=1, source_derivative="frozen")`` when the comparison freezes
the source. Forward jobs default to total source derivatives; observed and
predicted derivative policies must match.

For custom devices, cable arc length, expanded channel geometry, offset weights
or multiple comparisons sharing the same forward jets, bind explicitly::

   objective = comparison.bind(
       jets, coordinates=fs.Q_(receiver_xyz, "km"),
       definition=definition, row_weights=offset_weights,
   )
   gradient = objective.gradient()
   trial = objective.trial(trial_jets)

Here ``definition`` is an optional ``SpectralAttribute("phase_slope", ...)``
with the same ``relative_floor`` as the comparison; it supplies advanced
confidence, time scaling and robust-loss settings. Coordinates can also be
mapped by term ID. To manage the sparse map directly, use
``pool = jets.synthetic_array(array, coordinates)`` or
``array.bind(coordinates, groups=...)``. Separate acquisition lines that must
not mix should be authored as separate receiver groups; custom partitions can
be passed through the lower-level map API.

Use ``reference.trial`` (or ``view.linearize(candidate, reference=reference)``)
throughout each line search. An independent ``view.linearize(candidate)``
prepares fresh weights and therefore a new local objective. Automatic refresh
inside the generic ``FWI`` optimizer is not implemented; that driver rejects
predicted reliability rather than silently changing weights between trials.
For point receivers, ``frozen = view.freeze_reliability(model)`` prepares a
native multifrequency confidence snapshot. Pass ``frozen`` to ``FWI`` to keep
weights fixed throughout a stage, including line-search trials and restarts.
This path supports native Huber/Student-t, normal actions and regularization.
Call ``view.freeze_reliability(accepted_model)`` on the original view for a
new stage with refreshed weights. Start a new optimizer history when refreshing;
objectives from different snapshots are not directly comparable. Native snapshots
currently exclude receiver arrays, patches and kernel windows.
For strongly damped data, keep the attribute's numerical floor small and configure
confidence separately::

   frozen = view.freeze_reliability(
       model, relative_floor=0.1,
       window=im.SyntheticArray.gaussian(sigma=fs.Q_(75, "m")),
   )

Here the window estimates local predicted power for confidence only; it does not
average waveforms or traveltimes. A shot-wide amplitude reference can otherwise
suppress far offsets solely because of Laplace decay. Receiver groups partition
independent lines. An additional observed ``confidence_floor`` is optional and
should not be enabled merely to stabilize the point attribute.
Direct native probe linearizations with ``reliability="predicted"`` do not pin
weights across independent jobs. Prepare a frozen view first when those jobs
must share an objective.

Predicted-signal reliability and receiver arrays are opt-in. Prepare reliability
once at the reference model and pass the same frozen array to every trial model
in that optimization step::

   definition = im.SpectralAttribute(
       "phase_slope", time_scale=4.0, relative_floor=0.005,
       confidence_floor=0.05, loss="student_t", loss_scale=0.1,
   )
   reliability = jets.reliability_weights(definition)
   objective = jets.attribute(definition, reliability=reliability)
   # After creating trial_jets at a trial model, retain the original weights:
   trial = trial_jets.attribute(definition, reliability=reliability)

The weight is ``(E / (E + (floor_multiplier*epsilon)**2))**power``, with
predicted base-signal power ``E`` and the existing observed-derived ratio floor
``epsilon``. Both controls default to one. It multiplies the loss outside the
Student-t/Huber argument, alongside observed confidence and ``row_weights``.
The residual and its Jacobian receive its square root. Reliability does not
change the attribute or robust residual scale and is never differentiated or
automatically refreshed. Refreshing weights defines a new local objective;
objective values across refreshes are not directly comparable. Retain an
ungated waveform or normalized-jet term if poorly predicted traces need to
recover. Reliability is available for phase/amplitude slope, log curvature and
relative time; the latter multiplies reliability from both window denominators.
The standalone equivalent is ``definition.reliability_weights(u, d, groups=...)``.

For instantaneous traveltime only, share existing receiver samples between
physical-radius windows::

   # Actual sampled channel coordinates, indexed by canonical receiver ID.
   pool = jets.receiver_pool(
       fs.Q_(receiver_xyz, "km"), radius=fs.Q_(250, "m"),
   )
   reliability = jets.reliability_weights(definition, pool=pool)
   objective = jets.attribute(
       definition, pool=pool, reliability=reliability,
       row_weights=offset_weights,
   )
   trial = trial_jets.attribute(
       definition, pool=pool, reliability=reliability,
       row_weights=offset_weights,
   )

The pooled attribute is
``Re(P @ (conj(M0)*M1)) / (P @ abs(M0)**2 + P @ epsilon**2) / time_scale``.
It accumulates power and cross-products before division, not waveforms or
already-divided attributes. Opposite waveform phases therefore do not cancel
the array denominator. Observed confidence and optional predicted reliability
use pooled power too. One output is centered on each input receiver; terms,
shots and components remain separate. Multiple terms require coordinate tables
keyed by term ID. Use actual output-channel coordinates for DAS and reduced
physical arrays, not their unexpanded device anchors. Pooling does not alter
an existing device's sampling, gauge response or reduction.

Windows use Euclidean distance in the supplied coordinates. One-dimensional
arc length supports curved cables without linking spatially adjacent distant
cable segments. Numeric coordinates/radii share units; alternatively supply
both as length quantities. The default uniform window is normalized at edges;
``taper="hann"`` and nonnegative per-sample quadrature ``sample_weights`` are
optional. Reuse the pool across models/frequencies with identical receiver
keys. Do not build neighborhoods again inside each objective evaluation.

``im.ReceiverPool.from_coordinates(..., groups=...)`` also builds standalone
maps. ``im.ReceiverPool(csr_weights, centers=...)`` accepts explicit sparse
memberships, including fewer output arrays than input samples; ``centers``
contains zero-based input sample indices. Such maps must respect the supplied
groups. For rectangular maps, objective weights/reliability index outputs and
the objective averages over output count. ``pool.centers`` maps output centers
back to input rows. Pass these maps to ``definition.linearize(..., pool=pool)``.

Each sample product is evaluated once, accumulated through a cached sparse
map, and distributed backward through its transpose. Overlapping windows sum
their loads before the existing native jet adjoints. Both numerator and
denominator are differentiated; no dense receiver-by-receiver Jacobian or
additional PDE solves are introduced. Ordinary native receiver evaluation is
unchanged. Pooled curvature and other pooled attributes are rejected: they
would require separate definitions accounting for inter-receiver moveout.

This SDK composition requires one unit-weight frequency, fixed sources,
untransformed waveform L2 inputs and matching model, control basis and receiver
rows. The factory replaces L2 scales, term weights and reduction with unit raw
states. Use unencoded shots for physical arrival attributes and observations
with a matching frozen-source derivative convention. It saves one native
linearization per order and sums native model adjoints; propagation across
orders/objectives is not yet fused. The result exposes value, gradient, JVP,
VJP and Gauss--Newton actions, rather than a serialized ``Misfit`` kind or a
drop-in workflow problem.

The default source policy is ``frozen``; supported total source spectra can be
included for gradients, but Born/GN actions currently require frozen sources.
The time-window interpretation applies to the complete signal only when the
source spectrum is constant or its derivatives are included; frozen-source
derivatives otherwise window the medium response at fixed source amplitude.
One factorization is reused: an order-``n`` objective/gradient or JVP/VJP takes
``2*(n+1)`` solves per RHS batch; a GN action takes ``3*(n+1)``.

:class:`~frequensolve.imaging.Preprocess` has one constructor per Sauce hook
kind. Objective weights (``offset_power``, ``offset_taper``,
``component_scale``, ``frequency_weight``, ``trace_mask``, ``trace_weight``)
act on the residual; data transforms (``trace_normalize``,
``amplitude_clip``) act on the observed data; ``source_scalar_fit`` and
``source_spectrum_correction`` calibrate the source; ``receiver_ar1_whiten``,
``scholte_notch``, ``slow_velocity_mute`` and ``slow_velocity_pass`` are fixed
linear receiver operators applied to observed, simulated and Born traces alike,
with their exact conjugate transpose used by the VJP.

.. code-block:: python

   das_hooks = [
       im.Preprocess.scholte_notch(850 * u.m / u.s, relative_half_width=0.03, relative_taper_width=0.02),
       im.Preprocess.slow_velocity_mute(1200 * u.m / u.s, 1800 * u.m / u.s, mode="reject_slow"),
   ]
   misfit = im.Misfit.l2(group_preprocess={"das": das_hooks})

``scholte_notch`` smoothly rejects both signed wavenumber branches around
:math:`|k| = 2\pi f / v` (a measured angular ``wavenumber`` may replace the
phase velocity); ``slow_velocity_mute`` rejects apparent velocities below its
stop/pass transition, and ``mode="keep_slow"`` applies the complementary fan.
``slow_velocity_pass`` is that complement as its own hook: with one stop/pass
band a mute and a pass sum to the identity, so
``im.Preprocess.slow_velocity_pass(900 * u.m / u.s, 1300 * u.m / u.s)`` keeps a
slow Scholte train and removes the faster P arrivals from observed and
simulated traces alike. The filters need a complete, regularly sampled dense
cable (point receivers, node-averaged channels or DAS gauge channels, located
at their gauge centers) and use the authored receiver order as the along-cable
FFT axis.

A :class:`~frequensolve.imaging.DataVector` is a complex vector over the
:class:`~frequensolve.imaging.DataSpace` of the acquisition, ordered by
receiver group and then ``(frequency, source, component, receiver)`` with the
receiver varying fastest. ``problem.forward(v)``, ``problem.residual(v)``,
and ``problem.observed_vector()`` return one;
``vector.to_dataset()`` renders it as an xarray dataset by receiver group.
Operator vectors (``J @ dv`` and VJP inputs) instead use ``lin.data_space``,
whose segments are objective term IDs and whose coordinates come from the
saved state. Dense terms preserve source/component/receiver axes; sparse or
projected terms expose an objective-row axis. Multiple terms can share one
receiver group. ``lin.objective_residual()`` returns the frozen residual in
these same weighted comparison coordinates: Sauce's observed-minus-simulated
comparison error, of which ``lin.jacobian`` is the derivative.
``lin.simulated()`` and ``lin.observed()`` return the modeled and observed
values of the same rows (exact for unit-weight waveform terms), and
``lin.modeled_vjp(g)`` pulls a dual ``g`` on the modeled data back to the
controls (``per_task=True`` keeps the frequency tasks apart), which is how
objectives composed in Python, such as :ref:`imaging-focusing`, differentiate.

The problem, linearizations and operators
-----------------------------------------

.. code-block:: python

   problem = im.ImagingProblem(
       simulation,
       controls=space,
       observed=observed,
       misfit=misfit,
       frequencies=[2.0, 3.0, 5.0, 8.0],
       site=site,
       smoothing=None,
       workdir="fwi",
       name="fwi",
   )
   problem.space, problem.data_space, problem.state, problem.observed_data
   problem.capabilities()        # static validation of blocks, misfit and physics
   problem.dry_run()             # the linearize payload without submitting it

   v = problem.vector()          # active slice of the current state
   problem.value(v)              # scalar misfit at v (a ControlVector or array)
   problem.gradient(v)           # ControlVector
   lin = problem.linearize(v)    # one saved Sauce state per frequency
   lin.value, lin.report, lin.gradient
   J = lin.jacobian              # J @ dv -> DataVector, J.H @ r -> ControlVector
   H = lin.normal                # frozen Gauss-Newton Re(J^H W J), self-adjoint

The simulation is deep-copied when the problem is declared; the caller's
object is never mutated. Every linearization maps to one saved Sauce
``fwi_operator`` state and is cached by a fingerprint of the problem and the
full control state, so ``value``, ``gradient``, ``jacobian`` and ``normal``
at the same point cost one job. Each action is one job carrying every
frequency of the view (one Sauce task per frequency, distributed by the site
like any multi-frequency job). Derivative actions (``jvp``, ``vjp``,
``normal``) reuse the saved state and are memoized per input vector; their
per-task inputs are written as ``<stem>_<task><ext>`` beside the stem the job
names, which Sauce resolves in each task. Several normal products share one
job: ``H @ V`` for a ``(n, k)`` array, or ``lin.apply_normal_batch(directions)``,
solves (or restores) each source batch's background and factors the operator
once for all ``k`` material directions. ``regularization=`` adds a bound native
Tikhonov Hessian, applied by the same job when that is exact. A
``kernel_derivative`` view shares one job only when the site's solver lists
``imaging.normal.kernel_derivative_directions`` in its ``--capabilities-json``
catalog; otherwise each direction runs its own job.

Operators are :class:`scipy.sparse.linalg.LinearOperator` subclasses that
know their control and data spaces, accept typed vectors or plain arrays, and
compose with ``@``, ``+`` and scalars, so ``H + alpha * R.T @ R`` drops into
:func:`scipy.sparse.linalg.cg` or, with the ``inversion`` extra, into PyLops
through ``operator.to_pylops()``.

.. code-block:: python

   import numpy as np
   from scipy.sparse.linalg import cg

   # An explicit custom quadratic on optimizer coordinates.
   R = im.Quadratic(np.eye(lin.space.size), weight=1e-2).bind(lin.space).operator()
   step, info = cg(H + R.T @ R, -lin.gradient, maxiter=20)   # one Gauss-Newton step

``problem.restrict(frequencies=..., active=...)`` returns a stage view that
shares the state, cache and site; a view may also override the misfit (or
just its ``loss``), the ``smoothing``, the support threshold and per-frequency
``weights``.

Sign and adjoint conventions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Material controls are real while frequency-domain data are complex. The
covector convention is the real part of the Hermitian pairing,

.. math::

   \operatorname{Re}\langle J\,\delta\theta, y\rangle
   = \delta\theta^\mathsf{T}\,\bigl(J^{\mathsf H} y\bigr)_{\mathrm{Re}},

with no factor of two: ``J.H @ r`` returns exactly that real covector.
Sauce's covector is the gradient of the misfit, that is the adjoint applied
to ``simulated - observed``; the classic RTM image in the
``observed - simulated`` convention is its negative. Frequency weights scale
the objective side (value, gradient, normal operator) while ``J`` stays
unweighted. Smoothing, when attached to the problem, is applied to
``lin.gradient`` only; ``J`` and ``H`` stay exact so that adjoint identities
hold.

Derivative validation
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   report = problem.check(v, steps=(0.1, 0.03, 0.01, 0.003))
   report["adjoint"], report["normal"], report["taylor"], report["passed"]
   lin.jacobian.dot_test(seed=0)

``check`` runs the adjoint test :math:`\operatorname{Re}\langle J\,dv, r\rangle
= \langle dv, J^{\mathsf H} r\rangle` on random vectors, the normal consistency
test :math:`H\,dv = J^{\mathsf H} W J\,dv`, and a Taylor test of
``value``/``gradient`` (:func:`~frequensolve.inversion.validation.gradient_taylor_test`)
that reports the first- and second-order remainders. The adjoint and normal
tests pass at a relative ``tolerance`` that defaults to
:func:`~frequensolve.imaging.operators.adjoint_test_tolerance`: ``1e-2`` for
the default single-precision solver (FP32 solves to ``1e-4`` agree to a few
``1e-4``; a wrong transpose misses by order one), ``max(1e-8, 10 tol)`` in
double precision. Pass ``tolerance=`` to tighten it. A fully reassembled
Taylor curve reaches a quadratic regime before flattening at the frozen
test-map discretization error; refining the mesh lowers that floor. For
finite-difference checks keep the mesh, element orders and quadrature fixed,
use a tight solver tolerance and the raw ``gradient``. Configured smoothing
and optimizer preconditioning do not alter this derivative. PML elements are excluded from sensitivities; the PML
uses the outward extension of the boundary model, which is held fixed.

A single wave element can span several material cells. For frequency-domain
inversion with meshed controls, the solver splits volume integrals along
those boundaries by default. A fine control can then contribute even when
none of the original wavefield quadrature points lie inside its support.
See `Material-aware volume assembly`_ for the supported configurations.

Keep the default ``sensitivity_quadrature="wavefield"`` on
``FWIOperatorJob``. It follows the **actual assembly rule**, including any
material intersections. The JVP and VJP then use the same integration
points. The same holds for ``"auto"`` on FWI operators.
``ControlGradientJob`` uses ``"auto"`` and can also sample RTM tensor
images at their nodes.

If you explicitly choose wavefield-only assembly, setting
``sensitivity_quadrature="material_intersections"`` changes only the
volume pullback. It can then disagree with the discrete objective's
finite differences. Receiver-probe diagonals computed this way are
approximate preconditioners. Born, normal and WRI curvature jobs
use the assembly rule. They reject a separate request to refine the
pullback alone.

Transient FWI
-------------

Time-domain FWI uses the same objects as frequency-domain FWI. When the
observed data are time traces, :class:`~frequensolve.imaging.ImagingProblem`
builds a time-domain problem
(:class:`~frequensolve.imaging.TransientImagingProblem`); each objective
evaluation is one :class:`~frequensolve.TransientJob` that steps the wave
equation, compares the traces and replays the adjoint from checkpoints.
Stages select a trace passband with ``band=`` instead of frequencies:

.. code-block:: python

   observed_job = fs.TransientJob(
       "observed", true_sim, time=time, source=wavelet, point_source="dirac"
   )
   site.submit(observed_job).wait()

   problem = im.ImagingProblem(
       start_sim,
       controls=im.DepthProfile("vp", "sediment", count=8),
       observed=im.ObservedData(observed_job),
       misfit=im.Misfit.wasserstein(
           windows=[im.TimeWindow(0.2 * u.s, 1.8 * u.s, taper=50 * u.ms)]
       ),
       site=site,
       name="tfwi",
   )
   gradient = problem.restrict(band=(2, 8) * u.Hz).gradient()

   stages = im.Stage.passbands([(2, 5), (2, 8)] * u.Hz, iterations=8) + [
       im.Stage(band=(2, 12) * u.Hz, iterations=6, misfit=im.Misfit.l2())
   ]
   result = im.FWI(problem, stages, optimizer=im.LBFGS(memory=5)).run()

The observed job supplies the clock, the wavelet and the point-source
treatment, and its traces are written once to a trace store in the problem's
work directory. Every evaluation keeps that clock. With an explicit scheme
(``fs.TimeIntegration.explicit(start, end, cfl=...)``) the solver picks the
step from the true model; evaluations check the recorded step against the
stability bound at the solver's default CFL number 0.9, so recording with a
smaller ``cfl`` (e.g. 0.6) leaves room for faster trial models. Keep the
controls' ``limits`` inside that room: a trial model beyond it fails with
"exceeds the explicit CFL cap". Recorded data instead come from a store written by
:func:`~frequensolve.convert_traces` on the simulation clock; pass the clock
and wavelet yourself:

.. code-block:: python

   fs.convert_traces(traces, "observed.h5", dt=0.002, t0=0.0, component="p")
   problem = im.ImagingProblem(
       start_sim, controls=controls, observed="observed.h5",
       time=time, source=wavelet,
   )

:meth:`ImagingProblem.from_forward(job, controls=..., observed=...)
<frequensolve.imaging.ImagingProblem.from_forward>` is the explicit form: it
takes the clock, wavelet and job settings from a ``TransientJob`` template
(and frequencies from a ``FrequencyDomainJob``).

Misfits are the usual :class:`~frequensolve.imaging.Misfit` objects:
``im.Misfit.l2()`` (the default), robust losses such as
``im.Misfit.huber(delta=...)``, or ``im.Misfit.wasserstein()``, a 1D
optimal-transport distance between each predicted trace and its observed
trace (see :class:`~frequensolve.imaging.TraceWasserstein` for a NumPy
reference). All of them take ``windows=`` with
:class:`~frequensolve.imaging.TimeWindow` intervals. Stages may switch the
misfit, and ``problem.restrict(band=..., misfit=...)`` gives the same views
outside ``FWI``. Checkpoints record each stage's band; resuming with a
different band raises.

Transient FWI computes objective values and gradients only, so it runs with
:class:`~frequensolve.imaging.LBFGS`. ``problem.capabilities()`` and
``problem.dry_run()`` report every unsupported setting before any job runs,
naming the object and the fix. The current scope is:

- Lossless Cartesian acoustic, elastic or coupled acoustic–elastic media
  (``attenuation_model="gsls"`` is rejected), fixed mesh and fixed ``dt``,
  stationary unfiltered receivers, Dirac point sources.
- Newmark, implicit generalized-alpha, Gauss, Radau, centered differences of
  orders two and four, RK4 and IMEX4.
- Boundaries: ``"fixed"`` and ``"free"`` everywhere, one condition per
  boundary entry, and PML layers with a fixed outer termination,
  ``fs.BoundaryCondition(boundaries=[...], conditions=["pml:fixed"])``
  (``fs.PML`` terminates with an impedance condition; sponges are rejected).
  The material controls do not act in the PML.
- Material controls include ``DepthProfile`` and ``MeshParameters``. The latter
  needs a solver that advertises ``imaging.transient.waveform``.
- Tikhonov model regularization (``regularization=im.Tikhonov(...)`` on
  ``FWI`` or ``Stage``, or ``smoothing=`` of kind ``"tikhonov"`` on the
  problem or a stage) needs a solver that advertises
  ``imaging.transient.regularization``. TV and TGV (``im.TV``, ``im.TGV`` or
  ``smoothing=`` of kind ``"tv"``/``"tgv"``) need a solver that advertises
  ``imaging.transient.proximal_regularization``. One native term per stage;
  sums and scaled terms are not supported.
- Acoustic and elastic FWI use the site's MPI rank policy. Coupled
  acoustic–elastic FWI requires one rank. As in frequency-domain FWI,
  ``ImagingProblem`` forwards optional ``submit_options`` to each
  ``site.submit`` call. Omit them to inherit the site settings. A single
  transient SLURM batch task uses all available ranks up to the job and
  worker limits. Local runs and persistent sessions support an explicit
  ``ranks_per_task`` override.
- To use a GPU, set ``simulation.solver.execution = "gpu"`` before creating
  the problem and select a single-precision GPU solver on the site. This
  also works with MPI on supported backends. Reserve GPUs through the site.
  Automatic placement keeps FWI on CPU.
- Implicit GPU FWI uses a resident iterative solver for forward, replay and
  adjoint stages. Gauss and Radau need complex stage support (Metal).
  Explicit GPU FWI accelerates the centered second- and fourth-order wave
  operators. Wave states, checkpoints, receiver objectives and material
  gradient accumulation remain on the host. A forced GPU request fails if
  the selected backend lacks the requested operation.
- Every receiver group uses the same misfit, without weights, normalization,
  projection or preprocessing hooks. A single shared misfit covers all groups.
  Explicit terms must include each group exactly once. The upper edge of
  ``band=`` must stay below the Nyquist frequency of the clock.
- For an observed ``TransientJob``, group names must be unique and match the
  inversion acquisition. The SDK matches groups by name, checks coordinates
  and components, and numbers receivers in the inversion's group order.
  Transient FWI and extended RTM remap unique station positions within a
  group. Keep coincident stations in their original order.
- A time store defaults to encoded source order. With the paired solver,
  pass ``im.TraceStoreRef(path, source_basis="source_geometry")`` to apply
  the acquisition's static source weights to physical shots in FWI or
  extended RTM. Pre-encode observations for source convolution filters.
  A completed job with matching source encoding already supplies encoded traces.
  RTM uses unique matching component names when the converter numbers
  channels in a different order from the receiver device. It warns on conflicts.
  For absent traces, ``missing="error"`` is the default. ``missing="zero"``
  substitutes zeros before encoding and ``missing="warn"`` also warns.
  These traces still contribute to the objective.
- When using a recorded job, transient FWI and extended RTM compare physical
  shot order, IDs, geometry and encoding weights, including source filters.
  A severe ``fs.SolverWarning`` allows execution to continue. The solver
  still pairs traces by index. Reorder the data or restore the original
  weights if those indices no longer refer to the same sources.
  The observation job records compact digests in its Python run state.
  Earlier recordings may lack enough information to verify external weights.
  Changing only encoded field labels or moving identical weights to another
  file leaves the operator unchanged.
- Observations must have the simulation's sample count. The interval can
  differ by up to one part per million if the first and last sample times
  each agree within one hundredth of a sample. This permits ordinary float32
  rounding without resampling.

Physics and PML support follow the solver catalog entries
``imaging.transient.fwi.<route>.<physics>`` (fixed and free boundaries) and
``imaging.transient.fwi.<route>.<physics>.pml``, with route ``implicit`` or
``explicit`` and physics ``acoustic``, ``elastic`` or ``coupled``. Solvers that
list them take a PML on these clocks:

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Route
     - Acoustic
     - Elastic
     - Coupled
   * - Explicit
     - ``central_difference``, ``rk4``
     - ``central_difference``, ``rk4``
     - ``central_difference``
   * - Implicit
     - ``newmark``, ``gauss``, ``radau``
     - ``newmark``
     - ``newmark``

Implicit ``generalized_alpha`` takes a PML with ``rho_infinity=1``;
``central_difference4`` and ``imex4`` take none. Solvers without these entries take acoustic or elastic media and a
PML only on implicit acoustic Newmark, Gauss or Radau clocks; elsewhere use
fixed walls far enough away that their reflections arrive after the record.
A missing entry raises before any job runs and names what works instead;
an unknown catalog adds a warning to ``capabilities()``.

The problem queries the solver catalog. Solvers that list
``imaging.transient.waveform`` evaluate line-search trials without the
adjoint sweep (``value_only``). Older solvers compute the gradient on every
evaluation, and the optimizer reuses a trial's gradient when it accepts the
step. ``capabilities()["route"]`` reports ``"native"`` or ``"full"``.

Model regularization is evaluated by Sauce inside every transient job, with
the material callback and the stage context of the frequency route's
regularization jobs: the objective becomes misfit plus regularization
(line-search trials included) and the gradient includes the Tikhonov term.
Each stage's first job prepares the weights and amplitude scales at the
stage's first model; the later jobs of the stage reuse them, and
wavelength-relative weights use that model's sizing wavespeed and the top of
the stage passband (the mesh adaptation frequency without ``band=``). The
history records the data and regularization terms separately.
``problem.regularized(im.Tikhonov(...))`` returns the regularized view for
gradient checks or custom loops:

.. code-block:: python

   stages = [
       im.Stage(band=(2, 5) * u.Hz, iterations=8, regularization=im.Tikhonov(1e-2)),
       im.Stage(band=(2, 8) * u.Hz, iterations=8, regularization=im.Tikhonov(1e-3)),
   ]
   result = im.FWI(problem, stages, optimizer=im.LBFGS(memory=5)).run()
   problem.restrict(band=(2, 5) * u.Hz).regularized(im.Tikhonov(1e-2)).check()

TV and TGV are not differentiable, so transient jobs evaluate the data misfit
only and FWI takes proximal gradient steps, as in the frequency domain: Sauce
evaluates the energy and solves each constrained proximal step in
``--smooth`` regularization jobs on the stage's transient job, with one
stage context prepared at the stage's first model. Their wavelength-relative
weights use the top of the stage passband, else the simulation's fixed
``Mesh/adapt/f_adapt``; without either, use explicit weights (``alpha``).
``problem.regularized(im.TV(...)).proximal_regularization`` returns the term.

The adjoint sweep reads the forward states back from a checkpoint history.
By default the problem keeps every state in memory when the history fits in
``replay_memory`` (25 % of the site's memory, or 2 GiB when the site does not
report it), so no forward step is recomputed; larger histories keep as many
states as fit and recompute the rest. The planner uses the degrees of
freedom reported by the observed job or the previous evaluation, and
counts the fields propagated after source encoding. When either count is
unknown it leaves the initial plan to Sauce. ``slots=`` and ``ram_slots=``
set the budget explicitly.

Before reusing evaluations or optimizer checkpoints, the problem refreshes
observation and external source identities under the configured input
hashing policy. Unchanged files reuse their cached digests. After changing
the source operator, use ``run(resume="model")`` to start fresh stages
from compatible controls. A severe warning indicates a potential mismatch
with the recorded shots. ``problem.clear_cache()`` drops the in-memory
evaluations shared by the problem's views.

.. note::

   The low-level form is a single job with ``control_sensitivities``. It
   returns the scalar objective and a covector in the control coordinates:

   .. code-block:: python

      job = fs.TransientJob(
          "transient_gradient", simulation, time=time, source=source,
          point_source="dirac",
          control_sensitivities={
              "observed": "pressure.h5", "active": ["vp", "rho"],
              "misfit": {"comparison": "waveform", "band_hz": [2.0, 8.0]},
          },
      )
      site.run(job, check=True)
      objective = job.control_objective_value
      gradient_file = job.control_gradient_file

   ``slots`` and ``ram_slots`` set the checkpoint budget of the replay, and
   ``current`` loads a coefficient vector on the same control layout. On
   solvers that advertise ``imaging.transient.regularization`` a native
   ``Regularization`` mapping adds the model regularization to the objective
   (``job.control_objective_terms`` returns the misfit and regularization
   parts) and ``Smoothing`` maps the written covector, keeping the unsmoothed
   one. A site with a known solver catalog checks the physics and PML of the
   job against the ``imaging.transient.fwi`` entries above before the run.

Regularization, smoothing and preconditioning
---------------------------------------------

FrequenSolve minimizes the data objective plus the model regularization value.
Sauce owns the native control discretization, including meshed controls and B-spline
profiles. Use ``regularization=`` on ``FWI``, ``Stage`` or
``LSRTM``:

.. code-block:: python

   regularization = im.NativeRegularization(
       im.Smoothing(kind="tv", wavelength_fraction=0.05),
       iterations=1000,
   )
   result = im.FWI(problem, stages, regularization=regularization).run()

To regularize fractional material changes, supply a fixed reference scale for
each controlled property. Bare scales are read in the property's default units
(SI unless ``Project(units=...)`` says otherwise; the reciprocal for
``inverse`` blocks) and Pint quantities keep their own units. FrequenSolve
converts each scale to the units Sauce keeps that control vector in (a
property authored with units keeps them; a bare controlled property is held
in the solver's registered ``km/s``, ``s/km``, ``g/cm**3``, ``GPa``), so the
same scales work however the model was written:

.. code-block:: python

   regularization = im.NativeRegularization(
       im.Smoothing(kind="tikhonov", alpha=alpha),
       fractional_scales={"ss": 0.8 * u.s / u.km, "sp": 0.4 * u.s / u.km, "rho": 2000.0},
   )

Here the bare density scale is 2000 kg/m³.

Sauce evaluates each named block's energy on ``u / scale`` and freezes the
scales in the prepared stage context. Tikhonov, TV and TGV all support this
option; values, derivatives and proximal solves use the same scaled energy.
Fidelity metrics, coefficient bounds and mass operations keep their physical
units. Named blocks bypass amplitude normalization; omitted blocks retain
the existing behavior. These are explicit positive block constants, not local
model values. Log-control increments already represent relative changes and
normally need no extra scaling. Use ``reference=`` to regularize differences
from a chosen complete control state.

``im.Tikhonov(alpha=...)``, ``im.TV(alpha=...)`` and ``im.TGV(alpha1=..., alpha2=...)``
are also dispatched to Sauce by these workflows. A problem's ``smoothing=``
configuration supplies the native regularizer when no explicit workflow or stage
regularization is given. An explicit regularization overrides that inherited
configuration, avoiding duplicate terms.

Without explicit weights, ``wavelength_fraction`` (Sauce ``lambda``) counts
local wavelengths. Sauce uses one smoothing-length convention for control
smoothing, native regularization, Cartesian image smoothing and mesh-adaptation
smoothing:

.. math::

   L(x) = \lambda\,\frac{v(x)}{f},

where :math:`v(x)` is the local sizing wavespeed (P in acoustic, S in elastic
layers) at each quadrature point of the stage's material model and :math:`f`
is the job's largest frequency; there is no :math:`2\pi`. Tikhonov and TV use
:math:`\alpha(x) = L(x)^{2p}` for derivative order :math:`p`, and TGV uses
:math:`\alpha_1(x) = L(x)` and :math:`\alpha_2(x) = \mathrm{tgv\_ratio}\,L(x)^2`,
so smoothing is stronger in fast regions and weaker in slow ones. Sauce
evaluates these weights itself; FrequenSolve passes ``lambda`` through. A
``reference_wavelength`` instead gives the uniform length
:math:`L = \lambda\,\mathrm{reference\_wavelength}`; a bare
``reference_wavelength`` is a length in the simulation's default length (m
unless ``Project(units=...)`` says otherwise), and a Pint quantity keeps its
units. Explicit ``alpha`` (or ``alpha1``/``alpha2``) override the wavelength
weights and are passed to Sauce unchanged.

.. note::

   Earlier versions used the uniform length :math:`\lambda\,v_{\min}/(2\pi f)`
   from each layer's minimum wavespeed. To keep roughly the same smoothing in the
   slowest regions, divide previously tuned ``wavelength_fraction`` values by
   :math:`2\pi` (for example 0.3 becomes about 0.05). Faster regions are now
   smoothed more strongly than before because the length follows :math:`v(x)`.

TV and TGV use split-Bregman shrinkage. ``epsilon`` controls the splitting
parameter; it does not round off the absolute-value norm. The native energies are

.. math::

   R_{\mathrm{Tik}}(m) = \tfrac12\alpha\int |D^p m|^2\,dx,\qquad
   R_{\mathrm{TV}}(m) = \sqrt{\alpha}\int |D^p m|\,dx,

   R_{\mathrm{TGV}}(m) = \min_w\int\alpha_1|\nabla m-w|
       +\alpha_2|\operatorname{sym}\nabla w|\,dx.

Spatial axes use km (angular axes use radians). First derivatives are supported
by all native bases; second derivatives require a B-spline basis of degree at
least two. TGV uses first derivatives. Each included material block contributes
its native integral. Non-material controls can receive separate custom terms,
such as ``Quadratic``.

Sauce evaluates the energy at every line-search trial and solves the constrained
proximal update in the optimizer's metric. In FWI, Tikhonov uses native exact
coefficient gradient and Hessian callbacks and preserves the requested L-BFGS
or Newton-CG optimizer. This requires a solver supporting the native
``gradient`` regularization operation. TV/TGV select
proximal-gradient backtracking; history
records the effective optimizer. Newton/L-BFGS preconditioners do not apply to
this path; use coordinate ``scaling`` to set its diagonal metric. Bounds and
frozen coefficients enter the
proximal problem itself. Regularization uses the full model, including fixed
values; an optional ``NativeRegularization(reference=full_state)`` regularizes
the difference from a complete reference state. Native nonconvergence fails the
callback rather than reporting a valid value or accepting an unfinished update.

Wavelength-derived weights and amplitude scales are frozen at the beginning of
each stage and saved in checkpoints. With amplitude normalization scale ``a``,
the energy is ``a**2 * R((m-reference)/a)``. Coordinate scaling uses the matching
proximal metric. Native weights differ from the former Python unit-domain
coefficient regularizers; their ``alpha`` values are not interchangeable.
``Tikhonov``, ``TV`` and ``TGV`` are configuration objects for Sauce; they have
no Python value, gradient, Hessian or finite-difference implementation.
Pass them to FWI/LSRTM. Their former ``length`` and per-block ``weights`` options
are removed. Use ``NativeRegularization`` for wavelength-based configuration,
reference states and callback tolerances, and ``Quadratic`` for an explicit
custom matrix on optimizer coordinates.

``Quadratic`` and custom smooth regularizers retain the value, gradient and
``hessian_operator`` protocol. Smooth terms can be added to one native model
regularizer. The underlying ``ImagingProblem.value``, ``gradient`` and ``normal``
remain data-objective operations. ``gradient`` is its actual derivative; there
is no separate ``smoothed_gradient`` API. The explicit ``im.smooth(vector,
configuration, problem)`` operation remains available for vector processing.

LSRTM regularizes the image (update), with zero fixed image coefficients and a
frozen data Jacobian. Native Tikhonov supplies its quadratic Hessian to CG and
its diagonal to the preconditioner. TV/TGV use the composite proximal solver;
they are not approximated by a Hessian frozen at zero.

Extension solves already include their auxiliary tap regularization in the
reduced objective and Schur normal. Outer model regularization is added once;
``loss.data`` contains the reduced objective including the inner term, and
``loss.regularization`` records the background model term.

Preconditioners
~~~~~~~~~~~~~~~

``im.Misfit.tukey(delta=...)`` (or ``im.Loss.tukey(delta=...)`` for a term)
provides a redescending bisquare loss in native objectives. ``delta`` is the
cutoff in normalized data-metric coordinates. Below it the IRLS multiplier is
``(1 - (r/delta)**2)**2``; at or above it both gradient influence and IRLS
curvature weight are zero. Choose the cutoff from the residual scale, accounting
for explicit normalization. Compared with Student-t, this can discard very bad
traces completely, but also discards useful arrivals if the cutoff is too small.
Receiver-diagonal and block probes retain these same weights. Their positive
IRLS normal is not the full nonconvex Hessian. The Python shared-jet attribute
composition does not yet support Tukey; prediction reliability with Tukey uses
the native probe linearization path.

.. code-block:: python

   preconditioner = im.Diagonal(probe_count=4, relative_damping=1e-2, maximum_inverse_ratio=1e3)
   preconditioner = im.FromOperator(my_inverse_curvature_action)

For shared dense waveform receivers, request a receiver-encoded diagonal during
the gradient run (requires the matching updated Sauce backend)::

   lin = problem.linearize(receiver_diagonal={})
   diagonal = lin.receiver_diagonal
   damping = 0.01 * diagonal.values.max()
   update = -lin.gradient / (diagonal + damping)

The empty mapping uses ``min(16, encoded source RHS count)`` probes; pass
``{"probes": 32, "seed": 7}`` to override. Source batching is unchanged.
The backend contracts complex sensitivities into the actual material basis and
MPI-reduces before squaring. This initial path requires frozen-Gram DPG,
quadratic waveform loss, source-independent weights, material-independent
receiver channels, and no preprocessing. The accessor sums frequency-weighted
diagonals. Damping above is an explicit example, not an amplitude calibration.
For additive Vp controls in km/s, the update is in km/s; the gradient is not.

Instantaneous traveltime with Student-t loss uses source-dependent probes,
batched into the same native gradient job::

   lin = problem.linearize(receiver_diagonal={
       "source_samples": 16, "probes": 4, "seed": 7,
   })

The gradient includes every shot. The diagonal selects one random shot from
each contiguous source stratum and weights its contribution by the stratum's
size. With 64 shots and 16 strata, each sampled contribution has weight four.
Omit ``source_samples`` to include every shot. This estimates the positive
frozen IRLS Gauss–Newton diagonal, not the exact Student-t Hessian. Each shot's
attribute Jacobian and robust weights are retained; probes are packed across
sampled shots, with two spectral-adjoint solves per packed batch. Four probes
and 16 shots fit in one 64-column batch. A source batch must be at least as
wide as the probe count. Dense material-independent receivers, frozen Gram,
residual preprocessing and native synthetic arrays are supported.

To retain local cross-parameter coupling from the same receiver probes::

   lin = problem.linearize(receiver_blocks={
       "controls": ["ss", "sp", "rho"],
       "source_samples": 16, "probes": 4, "seed": 7,
   })
   blocks = lin.receiver_blocks
   correlations = blocks.correlations
   update = -blocks.solve(lin.gradient,
                          scales={"ss": 0.006, "sp": 0.003, "rho": 0.016},
                          damping=0.01)

``receiver_blocks`` includes the diagonal; supply only one probe request.
``blocks.matrices[node, row, column]`` uses the order in ``blocks.controls`` and
already includes the frequency weights. Selected controls must share a frozen
meshed material basis and transform. Each matrix is a sum of receiver-probe
outer products, so it is positive semidefinite even with few probes. It omits
coupling between different material coefficients. Retaining these products
adds small contractions and storage, but no PDE solves.

The example scales specify physical perturbations in the native control units;
choose them for your parameterization. ``solve`` forms ``S H S``, adds a ridge
equal to ``damping`` times its largest diagonal over the model, and returns an
increment in native units. This requires matching active support for all
selected controls, covering the active space. It is a preconditioner, not a
calibrated step length. Blocks currently support waveform and instantaneous
traveltime linearizations, including Student-t and synthetic arrays; separate
spectral-kernel and patch linearizations do not yet support blocks.

For separate spectral-derivative gradients, request matching diagonals in the
same job::

   job = im.ControlGradientJob(
       "orders", simulation, frequencies, kind="rtm", observed=observed,
       gradient="gradient.h5",
       kernel_derivative={"axis": "fourier", "residual": "derivative",
                          "order": 4, "export_lower_orders": True},
       receiver_diagonal={"probes": 16, "seed": 7},
   )
   fourth_order_diagonal = job.diagonal_file(derivative_order=4)

One shared receiver-adjoint hierarchy supplies all five diagonals, including
each order's observed-data normalization. Mixed spectral/material terms are
summed in constrained controls and MPI-reduced before squaring each source's
response separately. Five stages of 16 probe RHS are reused across all source
batches; contractions and retained test fields add cost and memory. This requires
common receiver weights up to an order scalar and frequency/material-independent
channels. Spectral windows are not supported by this shared-diagonal path.
Postprocessing aggregates each diagonal with the gradient's frequency weights,
without applying gradient smoothing or an amplitude calibration.

:class:`~frequensolve.imaging.Diagonal` estimates
:math:`\operatorname{diag}(\operatorname{Re} J^{\mathsf H} W J + R^{\mathsf T} R)`
with a few Rademacher probes of the normal operator (one normal action per
probe, no Jacobian is formed), adds the regularization curvature diagonal,
and applies block-wise relative damping and dynamic-range clipping before
exposing the inverse action. For L-BFGS this supplies only the initial
inverse-Hessian action of the two-loop recursion; gradients and secant pairs
remain the exact, unnormalized covectors, and the line search uses their true
directional derivative. This differs from nonlinear RTM image normalization,
which must never replace a control gradient or a linear adjoint. Bound
preconditioners are refreshed at every stage start and every
``preconditioner_refresh`` accepted iterations.

For a supplied forward-energy density, :class:`~frequensolve.imaging.SourceEnergy`
integrates the control basis against the energy and squared material-transform derivative:

.. code-block:: python

   metric = im.SourceEnergy(
       energy={"vp": forward_energy},
       grid=image_grid,
       relative_damping=1e-2,
   ).bind(linearization.space)
   direction = -metric.apply(linearization.gradient)

This supports material hat/B-spline profiles and tensor-hat grids, with the
bound model's coordinate and subdomain maps. It assembles the lumped diagonal
``B.T @ (quadrature * energy * transform_derivative**2)`` without dense
matrices or extra wave solves; for partition-of-unity bases this is the row sum
of ``B.T @ diag(...) @ B``, so smooth kernels map to physical-unit updates. Non-identity controls require the
physical ``transform_derivative`` samples (for log controls, the current
physical property). Unilluminated coefficients receive zero updates; inspect
``metric.raw_diagonal`` for coverage. Energy is fixed at the supplied baseline;
rebuild the metric when that baseline changes.

Sum energy over frequencies/RHS with weights matching the covector before
binding. Default quadrature uses the image grid's numeric length units;
``quadrature_weights`` can supply a different measure. This is a source-energy
pseudo-Hessian, not an automatically calibrated objective Hessian: bare
pressure-squared does not establish velocity-update units, and differently
normalized objectives need their corresponding metric scaling. Do not
normalize the energy by its RMS when physical scaling matters.

Spatial control smoothing is separate and does not automatically apply this
metric. Passing an illumination mode to control smoothing is rejected rather
than silently ignored. Cartesian image smoothing retains its explicit
``illumination_normalization="source"`` option.
If smoothing the resulting coefficient direction, use ``input_role="primal"``;
the default dual-input Riesz map would apply an additional mass inverse.

FWI: stages, continuation and checkpoints
-----------------------------------------

A :class:`~frequensolve.imaging.Stage` names the frequencies, iteration
budget and active blocks of one continuation stage, with optional loss,
misfit, regularization, smoothing, optimizer and frequency-weight overrides.

.. code-block:: python

   stages = [
       im.Stage([2, 3], iterations=8, active=["src.signature"]),      # source calibration first
       im.Stage([2, 3], iterations=10, active=["salt"]),              # interface only
       im.Stage([3, 5], iterations=15, active=["vp", "salt"]),        # joint
       im.Stage([5, 8], iterations=15, active=["vp", "rho"], loss="l2"),
   ]
   stages = im.Stage.bands([[3], [3, 5], [5, 8]], iterations=[10, 10, 15], active=["vp"])
   stages = im.Stage.alternate([source_stage, model_stage], rounds=3)   # variable projection

Frequency and Laplace continuation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A typical schedule starts with few real frequencies and strong Laplace
damping, then adds frequencies while reducing the imaginary shift.
``Stage.frequency_laplace_bands`` wraps the generic
:class:`~frequensolve.inversion.continuation.ContinuationSchedule`: each
named band lists its frequencies and a nonincreasing sequence of damping
values ending at zero, and one stage is emitted per damping value (an
optional ``frequency_counts`` sequence selects growing frequency prefixes
instead of the full band). With Sauce's transform convention the damping
enters as a negative imaginary part.

.. code-block:: python

   stages = im.Stage.frequency_laplace_bands(
       [
           {"name": "low", "frequencies_hz": [4.0, 6.0], "laplace_damping_hz": [1.5, 0.5, 0.0]},
           {"name": "mid", "frequencies_hz": [4.0, 6.0, 8.0, 10.0], "laplace_damping_hz": [0.5, 0.0]},
       ],
       iterations=[3, 3, 4, 4, 5],
       active=["vp"],
   )
   [stage.frequencies for stage in stages]     # ((4-1.5j, 6-1.5j), (4-0.5j, 6-0.5j), (4, 6), ...)

The problem must be declared with every complex frequency the stages use.

Spectral selection per stage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Stage(kernel_derivative=...)`` selects derivative-only data or a polynomial
window for that stage. The selection contributes to the linearization identity
and does not modify the parent problem or neighboring stages. For a waveform
problem, this schedule returns to ordinary data after a derivative stage:

.. code-block:: python

   stages = [
       im.Stage([2, 3], iterations=8),
       im.Stage([2, 3], iterations=8, kernel_derivative={
           "axis": "fourier", "residual": "derivative", "order": 1,
           "source_derivative": "total",
       }),
       im.Stage([2, 3], iterations=8),
   ]

An omitted stage selection inherits the problem's selection. If the parent is
already spectral, first use ``problem.restrict(kernel_derivative=None)`` to
obtain a waveform parent; ``Stage(kernel_derivative=None)`` means inherit.
Observations must contain the matching derivative orders. First-order total-source
spectral Born and normal actions require the supported fixed-source acoustic DPG
configuration and frozen Gram derivatives; higher-order waveform-series Born
actions require ``source_derivative="frozen"``. A windowed instantaneous
traveltime mixes a total source exactly at any order, so its JVP and normal
(the Gauss-Newton preconditioner) accept it. Changing this selection changes the objective,
so each stage starts fresh optimizer history.

Optimizer stopping tolerances
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``LBFGS``, ``NewtonCG`` and ``GaussNewton`` accept separate absolute and
relative tolerances for the projected gradient norm and objective decrease:

.. code-block:: python

   optimizer = im.LBFGS(
       grad_abs_tol=0.0,
       grad_rel_tole=1e-6,
       obj_abs_tol=0.0,
       obj_rel_tol=1e-9,
   )

Each threshold is ``absolute + relative * abs(F_initial)``. ``F_initial``
is the total initial objective (including regularization) for that stage,
not the previous iteration's objective. It is retained in checkpoints on
restart. The example shows the defaults. A zero initial objective contributes
zero to the relative term; use an absolute tolerance if needed in that case.
There is no unit-dependent floor of one. Standalone minimizers accept
``initial_objective`` in their options to retain the reference across restarts.

The objective test detects small decreases, not a small objective value;
``objective_target`` remains the separate absolute target-value test.
``objective_tolerance_momentum`` optionally averages decreases, and
``objective_minimum_iterations`` delays that stopping test. Zero objective
tolerances still detect an exactly zero decrease. Gradient tests use optimizer
coordinates (the proximal-gradient mapping when using a nonsmooth regularizer).
``step_tolerance`` remains a model-space step test, not an objective-relative
test. These settings do not rescale the objective or search directions.

Existing explicit ``gradient_tolerance`` means an absolute gradient tolerance
and suppresses the default relative gradient term. Existing
``objective_tolerance`` now means decrease relative to the fixed initial
objective. Prefer the four explicit names above.

Gauss-Newton with a trust region
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~frequensolve.imaging.GaussNewton` is the Levenberg-Marquardt method in
its trust-region form (More 1978; MINPACK ``lmder``; Nocedal & Wright,
*Numerical Optimization*, ch. 4 and sec. 10.3) for small control spaces, such
as depth profiles and coarse property meshes with up to a few hundred free
coefficients. Use it when the Gauss-Newton matrix is badly conditioned, i.e.
when some coefficients are sensed much more weakly than others. A damped
Gauss-Newton preconditioner for ``NewtonCG`` changes only how CG converges,
not where: CG still approaches the undamped step ``H^-1 g``, which moves
weakly sensed coefficients far. ``GaussNewton`` instead puts the damping into
the step itself and adapts it at every iteration:

.. code-block:: python

   optimizer = im.GaussNewton(
       scaling="marquardt",           # D = max(D_prev, sqrt(diag H)); "identity" for log controls
       initial_radius=None,           # min(||D p_GN||, 1)
       max_trust_region_trials=10,
   )
   result = im.FWI(problem, stages, optimizer=optimizer,
                   regularization=im.Tikhonov(alpha=1e-2)).run()

Every accepted iterate forms the matrix ``H = sym(Re J^H W J)[F, F]`` on the
free coordinates ``F`` from one batched ``normal`` job over their unit
directions. Coordinates with equal lower and upper bounds are not in ``F``.
The Hessian of each smooth regularization term (``Tikhonov``, ``Quadratic``,
``GaussianPrior`` or a custom smooth term) is added to ``H``. Quadratic terms
are computed once per stage; native ``Tikhonov`` then runs one regularization
job per free coordinate.

The step solves ``min g^T p + 1/2 p^T H p`` subject to ``||D p|| <= Delta``
exactly, through the eigendecomposition of ``D^-1 H D^-1`` and the secular
equation for the multiplier ``lambda``. This also covers small negative
eigenvalues and the hard case. ``lambda`` is the Levenberg-Marquardt parameter
of the step ``p = -(H + lambda D^T D)^-1 g``.

A trial costs one objective value. The gain ratio ``rho`` (actual over
predicted reduction) accepts the trial when ``rho > eta`` and updates the
radius: ``rho < 1/4`` shrinks it to ``||D p|| / 4``, and ``rho > 3/4`` with a
step on the boundary doubles it, up to ``max_radius``. A rejected trial is
solved again with the same matrix, without a new ``normal`` job.

Box bounds use an active-set projection. A coordinate at a bound whose step
would leave the box is frozen for that subproblem, the subproblem is solved
again, and the step is then clipped to the box. The gain ratio uses the
clipped step.

The options are:

``initial_radius``
   First radius in the scaled norm of optimizer coordinates; ``None`` uses
   ``min(||D p_GN||, 1)``.
``max_radius``
   Largest radius; ``None`` (default) leaves it unbounded.
``eta``
   Acceptance threshold on the gain ratio (``1e-4``; must be below ``1/4``).
``scaling``
   ``"identity"`` (Levenberg, the default, for dimensionless or logarithmic
   controls) or ``"marquardt"`` (MINPACK, invariant to the units of each
   coefficient).
``max_trust_region_trials``
   Subproblems tried in one iteration before the stage stops (``10``).
``max_explicit``
   Largest number of free coordinates (``256``). A larger space raises an
   error that points to matrix-free Newton-CG (``NewtonCG``).
``refresh``
   Rebuild the matrix every that many accepted iterations (``1``).

Stopping tolerances are those of ``LBFGS`` and ``NewtonCG``. In addition, a
rejected trial that shrinks the radius below
``step_tolerance * max(1, ||D x||)`` ends the stage as converged.

The trust region replaces the line search, the RMS step cap and the
preconditioner, so ``FWI(step_limit=...)`` and ``FWI(preconditioner=...)`` do
not apply to ``GaussNewton`` stages, and a warning says so. Native TV and TGV
regularization need the proximal method of ``LBFGS`` or ``NewtonCG``.

History records and ``FWIIteration.diagnostics`` (a
:class:`~frequensolve.inversion.GaussNewtonIteration`) report, for every
iteration:

- the radius and the multiplier ``lambda``;
- the gain ratio and the predicted and actual reductions;
- the number of trials;
- the step norm of each control block (``block_step_norms``);
- the eigenvalue range of ``H`` and the time spent building it.

Checkpoints keep the radius and the Marquardt diagonal ``D``, so a resumed
stage continues with the same radius. The resumed stage rebuilds ``H`` at
the checkpointed iterate. The numerical core is
:func:`frequensolve.inversion.minimize_gauss_newton_trust_region`; it takes
plain callables for the value, the gradient and the matrix.

References: J. J. More, "The Levenberg-Marquardt algorithm: implementation and
theory", *Numerical Analysis*, Lecture Notes in Mathematics 630 (1978); J. J.
More and D. C. Sorensen, "Computing a trust region step", *SIAM J. Sci. Stat.
Comput.* 4 (1983); J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd
ed., Springer (2006), Algorithms 4.1 and 4.3 and sec. 10.3; K. Madsen, H. B.
Nielsen and O. Tingleff, *Methods for Non-Linear Least Squares Problems*, DTU
(2004).

Running and resuming
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   fwi = im.FWI(
       problem,
       stages=stages,
       optimizer=im.LBFGS(memory=10, step_limit=0.015),     # or im.NewtonCG(max_cg_iterations=20)
       regularization=im.Tikhonov(alpha=1e-2),
       preconditioner=im.Diagonal(probe_count=4),
       checkpoint="checkpoint.h5",
       history="history.json",
   )
   result = fwi.run(resume=True)
   result.state                 # complete ControlState
   result.history               # every evaluation and iteration
   print(result.summary())
   result.plot_history()
   result.stages                # one StageResult per stage
   result.simulation            # the simulation at the recovered state
   result.vector().to_xarray("vp").plot()
   result.save("fwi_result")    # state.h5, history.json, result.json
   result = im.FWIResult.load("fwi_result", problem)

The history plot shows accepted steps relative to the start of each stage.
Pass ``relative=False`` to plot absolute values. The method returns a
Matplotlib axis. For a custom analysis, ``result.history.losses()`` returns
the objective values and ``result.history.iterations`` includes step details.

The summary shows the relative objective change, accepted steps, evaluation
counts and stop reason for each stage. An iteration limit means the stage
used its step budget. Only a convergence stop indicates that the optimizer
met its convergence criterion. Compare changes within a stage, since the
frequency band and objective can change between stages.

``step_limit`` caps the RMS update of every block per iteration in optimizer
coordinates; ``scaling="curvature"`` applies a per-block diagonal change of
variables estimated with one JVP per block at every stage start. A checkpoint
(``fs-optimization-checkpoint-1`` plus a versioned control state) is
written after every accepted iteration. The new state is published before
the checkpoint switches to it. Both restart modes verify its digest.
Use ``workflow.state_path`` to locate the current state.
``run(resume=True)`` skips completed
stages and continues an interrupted one with its remaining budget, and
rejects a checkpoint of a different problem, block layout, stage active set or
frequencies. When deliberately changing the survey or propagation mesh,
use ``run(resume="model")`` to load just the accepted model into compatible
controls. A digest for each checkpoint block checks its physical property,
transform, units and basis locations. Choose the original controls or transfer
the model explicitly when coefficient meanings change. For older checkpoints
without digests, start with the original problem. All stages run again with
fresh optimizer history and the next
accepted iterate updates the configured checkpoint. Use ``run(resume=False)``
to start from the current problem state without reading the checkpoint.

Optimizer restart arrays (L-BFGS secant pairs, a scaled iterate,
coordinate scaling and curvature seeds) are float64 HDF5 files in the sibling
``<checkpoint filename>.restart`` directory. Each pair is written once when
accepted. After publishing a checkpoint, the optimizer deletes only its
own superseded files. It keeps the current optimizer memory (the whole stage
history with ``BFGSUncertainty``) until the stage completes. Unrelated files
and unreferenced files left by crashes may remain. A resumed stage
continues with bitwise-identical L-BFGS iterates. A stage interrupted while
computing its end-of-stage curvature or uncertainty factors resumes by
computing only those factors, without optimizing again. Checkpoints written
by earlier versions (``fs-imaging-fwi-checkpoint-1``) cannot be resumed; rerun
with ``resume=False``. The history distinguishes objective evaluations from
optimizer iterations and atomically replaces its JSON file after every record.
``fwi.solve_stage(stage, state)`` runs one stage for custom loops, and
``callback`` receives an :class:`~frequensolve.imaging.FWIIteration` after
every accepted iteration.

Activating blocks by hand
~~~~~~~~~~~~~~~~~~~~~~~~~

A stage is a restricted problem whose vectors live in the restricted space
while the state stays whole and is threaded through:

.. code-block:: python

   stage = problem.restrict(frequencies=[2, 3], active=["src.signature"])
   v0 = stage.vector(problem.state)                 # active slice of the state
   g = stage.gradient(v0)                           # ControlVector on the restricted space
   problem.state = problem.state.with_update(stage.space, v0 - 0.1 * g)

Every linearization sends ``controls.active = stage.space.blocks`` and the
complete ``controls.state``, so any stage may activate any subset.

Changing resolution between stages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A stage may change the control layout for itself and every later stage with
``Stage(controls=...)``: a complete :class:`~frequensolve.imaging.ControlSpace`
or a mapping ``{block key: new block spec}`` replacing those blocks.

.. code-block:: python

   stages = [
       im.Stage([3, 5], iterations=15, active=["vp"]),                  # coarse profile
       im.Stage([5, 8], iterations=15, active=["vp"],
                controls={"vp": im.DepthProfile("vp", "sediment", spacing=25 * u.m)}),
   ]
   result = im.FWI(problem, stages=stages, checkpoint="fwi.h5").run()
   result.problem               # the problem of the last stage (fine layout)
   result.state                 # complete state on that layout

At the transition :class:`~frequensolve.imaging.FWI` builds the new problem
with :meth:`ImagingProblem.with_controls <frequensolve.imaging.ImagingProblem.with_controls>`,
which shares the simulation, site, backend, observed data, misfit,
frequencies, workdir and linearization cache (keyed by the new layout) and
transfers the accepted state block by block: unchanged blocks are copied,
profile and lattice blocks are evaluated on their basis and least-squares
projected into the new basis (exact when the new basis represents the old
field, e.g. a hat profile refined by bisection), and interface, source and
reflectivity blocks must keep their layout. The next stage starts with fresh
optimizer state. Checkpoints record each stage's control layout, so
``run(resume=True)`` rebuilds the right space and rejects a mismatched
refinement. The same transfer is available by hand:

.. code-block:: python

   fine_problem = problem.with_controls({"vp": im.DepthProfile("vp", "sediment", count=81)})
   v_fine = problem.space.transfer_to(fine_problem.space, v_coarse)   # vectors only

The transfer is a least-squares projection with an LSQR tolerance, not a
physical error bound: evaluate the transferred field and reject unacceptable
projection or clipping error before relying on it. With different references
or transforms, fit the physical material in the destination parameterization
instead of interpolating raw coefficients.

Equal coefficient counts do not imply equal bases: changing hats to B-splines
still projects the state. Vector arithmetic and state updates require matching
bases, coordinates and transforms. ``transfer_to`` transfers coefficient
fields; it is not a conversion of raw gradient covectors. If a field transfer
is ``c_new = T @ c_old``, derivatives pull back with ``T.T``.

For meshed controls, explicitly list the mesh blocks to adapt at a stage boundary:

.. code-block:: python

   im.Stage([5, 8], iterations=15,
            controls={"vp": im.MeshParameters("vp", "sediment", frequency=8,
                                              epw=1, transform="log")},
            mesh_averaging_wavelengths=0.5)

Sauce sizes those blocks from the latest accepted physical material, averaging
**slowness** within each material. The window half-width is the requested fraction
of that material's volume-weighted harmonic-mean wavelength, estimated on the old
basis, at the largest requested control sizing frequency. A positive five-point
Gauss rule per axis samples a truncated Gaussian window. The window does not
shrink with candidate cells. EPW applies to this sizing field; it is a resolution
heuristic, not a forward-solver accuracy guarantee. Averaging suppresses sharp
local refinement but can spread moderate refinement into neighboring regions; it
does not guarantee fewer total controls. The forward reference and
regularization prior are unchanged.

The new immutable artifacts and coefficients are frozen throughout the stage,
including line searches. FrequenSolve places stage artifacts under the problem's
work directory using a hash of the accepted state and sizing policy. Naming a mesh
block again explicitly requests adaptation
even if its frequency and EPW are unchanged. Omitted blocks retain their bases.
Checkpoints retain each stage's accepted entry state to reconstruct the same
sizing input on restart; retain those accompanying ``*.stage_*.h5`` files and the
property artifacts.

To refine the material controls along with a frequency schedule, set the sizing
frequency for each band. Each completed stage keeps its own sampling geometry
in memory, so comparing updates does not require additional forward solves::

   bands = [[3, 4], [4, 5, 6], [5, 6, 7]]
   stages = [
       im.Stage(
           band, iterations=5,
           controls={"vp": im.MeshParameters(
               "vp", "sediment", frequency=max(band) * u.Hz, epw=3, transform="log"
           )},
       )
       for band in bands
   ]
   result = im.FWI(problem, stages=stages).run()
   result.plot_history()
   updates = [stage.vector.to_grid(display_grid, "vp") for stage in result.stages]

These are log-velocity updates. For a localized perturbation, use
``stage.space.mesh_nodes("vp", units="km")`` to obtain the active node
coordinates in vector order. Transient FWI holds the control layout fixed
while changing the trace passband.

Mesh transfer defaults to nodal interpolation, available explicitly as
``transfer=im.Transfer.nodal()``. To project onto **either a finer or a coarser
mesh**, use ``transfer=im.Transfer.l2()``. Add ``smooth`` to smooth the transferred
field, with a length quantity or a bare number in meters:

.. code-block:: python

   from frequensolve.units import ureg as u

   projected = problem.with_controls(
       {"vp": im.MeshParameters("vp", "sediment", frequency=3,
                                epw=2, transform="log")},
       transfer=im.Transfer.l2(smooth=100 * u.m),
   )

The same policy works in continuation stages:

.. code-block:: python

   stage = im.Stage(
       [3, 4], iterations=15, controls={"vp": target_mesh},
       transfer=im.Transfer.l2(smooth=100 * u.m),
   )

``im.Transfer.l2()`` omits smoothing; ``im.Transfer.nodal()`` selects
interpolation. The legacy ``mesh_transfer`` and ``mesh_smoothing_length``
keywords remain supported, but cannot be combined with ``transfer``.

For wavespeed-dependent smoothing, use a fraction of the **local accepted
wavelength** instead of a fixed length:

.. code-block:: python

   transfer = im.Transfer.l2(smooth_wavelengths=0.1, frequency=3 * u.Hz)

The physical smoothing length is ``0.1 * v(x) / f``: higher-velocity regions
receive more smoothing, lower-velocity regions less. ``v(x)`` is sampled from
the accepted source model and frozen for the entire transfer, before any
coarsening. For acoustics this is Vp; elastic models use the native minimum
propagating wavespeed. Omit ``frequency`` to use the largest target material-mesh
sizing frequency. ``smooth`` and ``smooth_wavelengths`` are mutually exclusive.
The variable coefficient stays inside the stiffness integral, preserving symmetry
and positive definiteness; this is not pointwise rescaling after smoothing.

Projection solves
``(M_target + length**2 K_target) c_target = B_target,source c_source``;
zero length gives ordinary L2 projection. Native quadrature integrates both
constrained bases on source/target cell intersections using the physical geometry.
The matrix-free conjugate-gradient solve checks its true residual. Affine-cell
polynomial integrands are integrated to quadrature accuracy; curved geometry
retains numerical quadrature error. There is no global dense mass matrix.
Smoothing and projection occur only when the layout is explicitly replaced.

This transfers model coefficients, **not gradient covectors**. For log controls
it smooths the log update while retaining the original reference model. Constants
are preserved; unsmoothed projection also preserves any field representable in
both spaces. General coarsening loses unresolved detail, and smoothing deliberately
changes nonconstant fields. Neither operation enforces pointwise bounds; physical
limits are applied afterward and may change conservation. The property, material,
transform and block identity must remain unchanged. Setup runs on one MPI rank;
subsequent stage solves may use MPI. New basis identities invalidate cached
operators, and each optimization stage starts with fresh optimizer state.
The initial problem's authored mesh declaration keeps its existing sizing
behavior; use ``Stage(controls=...)`` at stage zero to request averaged sizing there.

Plotting mixed parameterizations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A property can blend two providers across a controlled surface, for example a
salt-host velocity ``BlendProperty(surface, width=..., inside=..., outside=...)``
over an RBF salt boundary; negative level-set values select the inside
provider. A numeric width is in model length units; a Pint length carries
explicit units. Branch properties must use the same value units.

Physical material plots and coefficient plots have different meanings:
B-spline coefficients are not point samples, and material transforms and
references are applied only in the physical model. For blended material,
use solver property output; Python ``sample_uniform`` does not evaluate the
implicit geometry.

To view a depth profile or tensor-hat lattice as an evaluated 2D field, supply
a Cartesian display grid. This evaluates the actual basis, resolves depth
relative to layer surfaces, and masks other subdomains:

.. code-block:: python

   import numpy as np

   u = fs.ureg
   grid = fs.CartesianGrid(
       x=np.linspace(0, 1.2, 181) * u.km,
       z=np.linspace(0, 0.85, 129) * u.km,
   )
   sampled = problem.state.to_grid(grid, "shallow_vp")  # xarray.DataArray
   problem.state.plot("shallow_vp", grid=grid)
   gradient.plot("shallow_vp", grid=grid)

These fields precede the material reference and transform. Expanding a raw
gradient covector in the control basis is a visualization only, not a
physical gradient density or a gradient transfer to grid parameters. The
example labels that distinction and includes a single tensor-hat basis image.

Packed property artifact contract
---------------------------------

``fs-property-space-3`` separates initial root metadata, solver records and
optional visualization. A sorted ``root_directory`` maps root IDs to physical
cells, material groups and kinds. ``root_geometry`` stores exact float64 physical
corners in native units, and ``root_linear_geometry`` stores initial geometry
flags. Geometry and initial identities are independent of refinement and basis
identities. Python dataset axes reverse the Fortran order.

``payload`` is one fixed, contiguous, uncompressed little-endian int64 dataset.
``payload_offsets`` holds zero-based int64 word offsets in root-directory order,
including an end sentinel equal to the payload extent. The codec header is
``[1179865682, 1, int32_count, int64_count, float64_count]``. Int32 values occupy
low then high halves of each word; an odd section has a zero high padding half.
Int64 IDs occupy whole signed words. Float64 values retain their IEEE bit
patterns. Section lengths must consume the record exactly.

The int32 root section starts with 15 fields: material, GMP kind/id, cell kind,
linear flag, refinement bit count (low/high halves), then lengths of tree words,
dyadic vertex words, raw reference coordinates, constraint CSR offsets,
constraint entries, controls, support offsets and support roots. Tree words,
dyadic words, constraint offsets/indices, canonical owners, support offsets
and support roots follow in that order. The int64 section contains ascending
control IDs. The float64 section contains raw reference coordinates followed
by constrained weights. Constraint offsets/indices are one-based. Support
offsets are zero-based with a sentinel; inverse incidence is stored only at a
control's canonical root. Reference coordinates keep ``2**D`` corner slots;
physical geometry is never quantized or repeated in refined records.

``visualization_points_m`` and ``visualization_kind`` are leaf arrays indexed
by ``visualization_offsets``. Solver reads and reference/transfer reads do not
require them. Plotting reports their absence explicitly. ``lumped_mass`` retains
exact constrained support in ``km**D`` for output normalization. Legacy
``fs-property-space-1`` artifacts remain readable offline, but solver jobs stage
only packed artifacts. Job validation therefore rejects, before submission, an
existing artifact that Sauce would reuse (the declared path, or its mesh-keyed
``<stem>.<key>.h5`` sibling) unless it is ``fs-property-space-3``. Move it aside
to regenerate the space; the regenerated basis has a new identity. The
unpublished intermediate ``fs-property-space-2`` codec is rejected.

The internal ``PackedPropertyReader`` serves visualization, statistical metadata,
and reference/transfer consumers. Selected roots are read in contiguous bounded
batches; typed sections use NumPy views. ``tests/fixtures/property-record-v1.json``
is the SDK lossless interoperability fixture, including integer extremes,
64-bit IDs, odd sections and floating-point bit patterns. Each repository keeps its own
implementation, contract and fixture; there is no private solver dependency.

Adapted property meshes
~~~~~~~~~~~~~~~~~~~~~~~

``PropertyMesh`` reads the actual leaf topology and hanging-node constraint
matrix from a Sauce property-space artifact. It evaluates display vertices
as ``geometry.basis @ coefficients``; the number of vertices need not equal
the number of independent controls. It never infers connectivity from point
locations or overlays control-node markers.

.. code-block:: python

   geometry = im.PropertyMesh.read("velocity.h5", material=1)
   controls = problem.state.to_mesh(geometry, "vp", units="km")
   controls.save("controls.vtu")
   problem.state.plot("vp", mesh=geometry, units="km")
   problem.gradient().plot("vp", mesh=geometry, units="km")

``material`` is the one-based material group in the artifact. Registered
basis identities are checked to reject a different mesh with the same
coefficient count. As above, plotting a covector in the primal basis is a
coefficient display, not an L2 gradient density.

Axis-aligned 2D mesh plots sample the original cell shape functions at pixel
centres before applying the colormap. This preserves bilinear quad fields
across adapted cells, avoiding the diagonal artifacts caused by rendering
two linear triangles per quad. ``resolution=600`` controls the number of
pixels along the longer axis; it does not alter the control mesh. Signed
fields use a symmetric default color range so zero is the neutral color.

To export physical properties on their own mesh, add this request to the
job's outputs (``"vp"`` identifies the named property space):

.. code-block:: python

   output = fs.VtkOutput.property_mesh(
       "vp", subdomain="rock", properties=["vp", "rho"]
   )
   state_file = problem.save_state("current-state.h5")

The complete state file includes inactive source baselines and mesh basis
identities needed by a standalone job's ``control_state``. The native VTU
writer evaluates the current physical material, including its reference,
transform and blends. ``VtkOutput.grid`` can instead sample physical
properties on a Cartesian grid with current Sauce builds.

Solution-mesh requests (``VtkOutput.domain``, ``surface`` and ``grid``) are
written after every solve of an imaging job, so one request can produce
several numbered files. A gradient ``linearize`` writes ``<name>_00000.vtu``
after the forward solve and ``<name>_00001.vtu`` after the adjoint solve: the
first holds the forward wavefield, the second the adjoint one, on the same
mesh. Property arrays such as ``vp`` are the same in both; take the first file
for the forward state. Property-mesh requests are exported with the
gradient instead, not after each solve.

Property-mesh plotting requires a Sauce build with property-mesh output and optional
``visualization_kind``/``visualization_points_m`` artifact datasets. Older
artifacts must be regenerated for Python geometry reading. The artifact
contains geometry frozen at creation; native VTU uses the live geometry.
Both display linear cells through leaf vertices, so curved geometry and
nonlinear interior property variation are approximated between vertices.
Use solver grid sampling when physical interior values are required.

Coarse correction for full-space GN solves
------------------------------------------

``CoarseCorrection`` combines an existing local inverse with a balanced coarse
correction. Every fine material coefficient remains an unknown. Supply a
resolved native coarse space; construct it using the normal mesh adaptation API::

   coarse_problem = problem.with_controls({
       key: im.MeshParameters(prop, "solid", frequency=4, epw=0.5)
       for key, prop in {"ss": "Ss", "sp": "Sp", "rho": "Rho"}.items()
   })
   # Bare scales are in the default units (SI); quantities keep theirs.
   scales = {"ss": 0.8 * u.s / u.km, "sp": 0.4 * u.s / u.km, "rho": 2000.0}
   local = im.ReceiverBlockDiagonal(
       controls=("ss", "sp", "rho"), probe_count=16, scales=scales,
   )
   coarse = im.CoarseCorrection(coarse_problem.space, local=local)
   solve = im.LSRTM(
       problem, method="cg", iterations=100,
       regularization=im.NativeRegularization(
           im.Smoothing(kind="tikhonov", alpha=0.02),
           fractional_scales=scales,
       ),
       preconditioner=coarse,
   )
   update = solve.run()
   print(solve.info["relative_residual_history"])
   print(solve.info["preconditioner"])

The local receiver blocks are requested alongside the linearization. Their
positive damped inverse is factored once per refresh, including the regularizer's
curvature diagonal. ``scales`` sets physical coordinates for damping; it does
not change the objective or update units. Selected controls must cover the
active space with a shared material basis and matching support masks.

Sauce transfers the coarse cardinal functions using its constrained mesh basis,
removes unsupported/dependent directions, evaluates their coupled coarse
curvature, and energy-normalizes the basis and images. Fine-to-coarse residuals
use the transpose of those same lifted functions, not a reverse model
interpolation. With columns Q, cached images C=AQ and QᵀAQ=I, application is
``Q Q.T + (I-Q C.T) B (I-C Q.T)``. All numerical factors are frozen during CG.
Refresh after changing the model, frequencies, objective weights or regularizer.

Setup costs one normal action per retained direction, dispatched through
``Linearization.apply_normal_batch``. Native Tikhonov is fused into those jobs
when supported. Application performs only local inverse operations and cached
matrix-vector products; no backend invocation or wave solve occurs. Setup uses
``cache=False`` to avoid retaining a second copy of its one-use normal columns
on the linearization. The default limits are 256 input directions and a 512 MiB
estimated setup-array budget (including the full-block transfer before support
restriction); exceeding them raises before setup rather than
silently dropping modes. Two controls-by-rank factors remain resident. Backend
wavefield/factorization memory is additional to this budget.

The first implementation supports real identity-transform mesh controls, with
the same named physical parameters on both meshes. All active parameters are
coupled in the coarse solve. Nonpositive or numerically unresolved coarse
curvature raises an error; choose a better-conditioned space or regularize the
system. This is a two-level preconditioner, not a multilevel Hessian solver.
``solve.info["preconditioner"]`` reports retained rank, setup time, normal-action
time, factor bytes, reduced condition and measured asymmetry. CG residual history
is the recurrence residual; an independent final normal action can verify it
when assessing an inexact wave solve.

LSRTM, RTM and kernels
----------------------

.. code-block:: python

   image = im.rtm(problem)                                      # gradient at the current state
   dm = im.LSRTM(problem, iterations=15, regularization=None).run()   # LSQR on lin.jacobian
   dm = im.LSRTM(problem, iterations=15, method="cg", damping=1e-3).run()
   dm = im.LSRTM(
       problem, method="cg", iterations=15,
       preconditioner=im.Diagonal(probes="receiver", probe_count=16),
       regularization=im.Tikhonov(alpha=0.01, order=1),
   ).run()
   kernels = im.sensitivity_kernel(problem, grid, properties=["vp"], condition="fwi")
   kernels.raw["vp"].plot.imshow(x="x", y="z", yincrease=False)

:func:`~frequensolve.imaging.rtm` returns Sauce's covector, the gradient of the
misfit with respect to the active blocks (negate it for the classic
``observed - simulated`` image). :class:`~frequensolve.imaging.LSRTM` linearizes
once and solves :math:`\min_{dm}\ \tfrac12\lVert J\,dm + r\rVert_W^2 +
\tfrac12\,\mathrm{damping}\,\lVert dm\rVert^2 + P(dm)` with everything frozen
at the linearization point, either by LSQR on the real-stacked Jacobian
(``method="lsqr"``, uses ``lin.objective_residual()`` from the saved Sauce
state) or by conjugate gradients on the Gauss-Newton normal equations
(``method="cg"``, uses ``lin.normal`` and ``lin.gradient`` only). It is
typically run over :class:`~frequensolve.imaging.MeshParameters` or
reflectivity blocks. Older saved states without an objective residual must
be regenerated before LSQR; CG can still use them. Quadratic regularization terms keep
their reference model in both solvers. Both solvers call ``callback`` with the
image after every iteration and record ``info["relative_residual_history"]``,
the normal-equation residual relative to its right-hand side; LSQR also records
``info["relative_misfit_history"]``, the damped data residual relative to its
initial value, which decreases monotonically.

Kernel and RTM images come back with coordinates in the units of the requested
grid (the model length units for a unitless grid), as
:meth:`~frequensolve.imaging.ControlVector.to_grid` renders controls, so the two
overlay directly. Image values keep the units Sauce writes
(``attrs["units"]``).

Every solver iteration costs one Sauce ``normal`` job (or a JVP/VJP pair for
LSQR), so LSRTM avoids products that do not advance the solve:

- Native ``Tikhonov`` always runs CG, whatever ``method`` says, because LSQR
  needs explicit regularization rows. Each Hessian product costs one native
  regularization job unless the normal job applies it
  (``info["fused_regularization"]``). Without a ``reference`` its gradient at
  the zero image vanishes and costs no job.
- Nonsmooth ``TV``/``TGV`` use proximal-gradient iterations. Two power
  iterations (two normal jobs) estimate the largest curvature for the first
  step, each trial costs one normal and one proximal job, and stopping is
  relative to the initial proximal-gradient mapping, so rescaling the data or
  image units leaves the iterations unchanged.
- ``tolerance`` (default ``1e-4``) is relative for every method. CG reports its
  recurrence residual instead of spending a normal job on the final residual,
  counts a solve that converges on its last allowed iteration as converged,
  raises when the preconditioner is not SPD and stops with
  ``info["status"] == -1`` on nonpositive curvature ``p^T A p``: FP32 normals at
  the default solver tolerance are only approximately symmetric.

``info["jobs"]`` counts the jobs a run submitted by action (native callbacks as
``regularization_<operation>``) and ``info["background"]`` reports checkpoint
reuse.

``reuse_background=True`` (default) checkpoints each forward source batch for
ordinary material actions, including encoded shots. JVP/VJP need one propagation
stage each; a normal action needs two. Eligible frozen-Gram acoustic/elastic DPG
actions store only native L2 fields; trace-dependent boundaries, receiver terms,
or field outputs retain full checkpoints. Checkpoints stay on disk, not all
source fields in RAM, as one HDF5 file per MPI rank or, with the site's
``background_layout = "shared"``, one file per task (see
:doc:`site_configuration`). They require the same solver build, MPI rank count
and source batching. Matrix assembly/factors are still rebuilt by each
action job. ``reuse_background=False`` replays the background solve. LSRTM
automatically falls back to uncached actions for unsupported controls, spectral
objectives or sites without ``supports_background_reuse`` (``LocalSite`` and
SLURM sites support it, AWS does not); explicit checkpoint requests remain
validated. Extension actions cannot use this cache. Remote checkpoints remain
on the execution site by default; relocating them requires explicit checkpoint
transfer as well as the manifests.

Full checkpoints hold ``n_dof * n_src`` complex values per frequency, often
terabytes in production, so LSRTM deletes the checkpoint it created when it
finishes, with the directories this empties, on this machine and in the
site's result directory (``site.remove_result_files``). ``keep_background=True``
keeps it for later actions on the same linearization. Kept checkpoints are
deleted when their linearization leaves ``problem.cache`` (eviction or
``problem.cache.clear()``) or, least recently used first, once
``problem.cache.background_budget`` (bytes) is exceeded;
``problem.backend.release_background(lin.job)`` deletes one immediately. Later
actions on a released linearization run uncached. When Sauce cannot use a
checkpoint for environmental reasons (rank count, batching, an earlier
checkpoint version, missing or corrupt files), it recomputes those forward
fields and counts them in ``background_reuse_misses``; LSRTM reports the total
as ``info["background"]["misses"]`` and issues a :class:`RuntimeWarning`.

Receiver-probe preconditioning requests the diagonal with the initial gradient,
adds the regularization/damping diagonal, and freezes the resulting positive
inverse metric for CG. FWI requests the probes with each stage's first
linearization and at every ``preconditioner_refresh`` point (one extra
linearize there); patch FWI rejects ``probes="receiver"``. Block-wise floors affect only the metric, not the objective
or converged solution. Regularization changes the objective; choose its weight
for the problem's units and desired spatial penalty. Neither preconditioning nor
regularization fixes an inaccurate background model.

:func:`~frequensolve.imaging.sensitivity_kernel` images on a Cartesian grid
(``Imaging.grid``) and returns an :class:`~frequensolve.imaging.ImageSet` with
xarray ``raw``, ``smoothed`` and ``incremental`` datasets on ``(z, x)``. With
``observed=None`` (the default) Sauce uses zero data and the images are the
pure model sensitivity kernels. Observed-RMS normalization uses an explicit
unit scale for these kernels and retains the configured reduction; explicit and
balance-artifact scales are preserved. ``observed=True`` images the misfit residual
with the problem's original normalization. ``condition="fwi"`` resolves to the property-gradient condition of
the physics; other condition names are passed verbatim. Kernels run on a
simulation copy with the current state installed
(``problem.simulation_at(v)``, also :attr:`FWIResult.simulation
<frequensolve.imaging.FWIResult.simulation>`). It installs material and
interface coefficients and every changed source block it can represent:

- ``source.<i>.position`` (metres) moves the inline source point, converted to
  the point's authored coordinate units;
- ``source.<i>.signature`` :math:`q` multiplies source :math:`i`'s column of
  the source encoding (:math:`C = E\,\operatorname{diag}(q)`; an identity
  encoding is written out explicitly). :math:`q` is frequency independent, so
  a complex :math:`q` applies a frequency-independent gain :math:`|q|` and
  phase :math:`\arg q`;
- ``source.<i>.mechanism`` needs a coordinate scale (the state's
  ``/scaling/<block>``, normally the reference :math:`s_\mathrm{ref}` of
  :ref:`imaging-source-coordinates`, in ``/scaling_units/<block>``), which a
  state export from a current Sauce records; the physical components become
  the inline source's ``amplitude`` (scalar kinds), unit ``direction`` and
  ``amplitude`` (``force`` and ``dipole`` kinds) or a ``moment_tensor`` mechanism
  (``xx, zz, xz`` in 2D, ``xx, yy, zz, yz, xz, xy`` in 3D). Complex
  components must share one phase, which is applied like a signature.

A mechanism without scaling, ``signature_df`` (an additive per-Hz term),
reflectivity and mesh blocks raise :class:`NotImplementedError`.

.. _imaging-focusing:

Coherent focusing
-----------------

Time-reversal focusing measures how well the back-propagated observed data
refocus at each source. By reciprocity the back-propagated field sampled at
source :math:`s` is :math:`C_{f,s} = \sum_r \overline{d_{f,s}(r)}\,o_{f,s}(r)`;
summing frequencies coherently in a Gaussian lag window of width
:math:`\sigma` gives the energy
:math:`E_s = \operatorname{Re}(C_s^{\mathsf H} K C_s)` with
:math:`K_{ff'} = e^{-2\pi^2\sigma^2 (f-f')^2}`. The focusing ratio
:math:`\rho_s = E_s / (\lVert d_s\rVert^2 \lVert o_s\rVert^2)` lies in
:math:`[0, 1]` and the objective is the mean defocus :math:`J = 1 - \bar\rho`:

.. code-block:: python

   focus = problem.focus(im.Focusing(window=0.1 * u.s))
   focus.value(), focus.gradient()            # all active controls
   im.FWI(focus, stages, optimizer=im.LBFGS()).run()

``focus`` is a problem view (``restrict``, ``linearize``, ``value``,
``gradient``, ``state``, ``space``) whose misfit is a unit-weight waveform L2,
so Sauce's saved rows are the raw data; inherited ``kernel_derivative``
selections are cleared. It has no normal operator. Its result cache follows
the underlying problem's ``cache_capacity``. Point focusing reuses an
equivalent cached raw-pressure L2 linearization and then requests one ``vjp``.
Without a matching cache entry it first requests a value-only ``linearize``;
the baseline L2 gradient is not needed. Receiver-state caching is separate
from PDE field retention: the native VJP may replay the forward solve.
The focus is invariant to a common complex amplitude factor per source;
relative receiver amplitudes and phases still affect it.

Use ``focus.restrict(weights=...)`` to apply a frequency taper. Each
coefficient multiplies the corresponding cross spectrum and the matching
contributions to both squared norms. The gradient uses the same measure.
This applies to point focus and both aperture strategies. Uniformly scaling
all weights leaves the ratio unchanged. At a zero lag window the coherent
sum needs only one reduction across frequencies.

The lag window accepts bare seconds or a scalar with time units. Aperture
lengths and bounds accept Pint quantities and labelled xarray scalars.
Aperture node counts round to the nearest integer number of steps per
half-width. A half-step tie rounds to the even integer across length units.

:class:`~frequensolve.imaging.SourceAperture` softens the focus spatially with
a cosine-tapered node grid around every source (one physical source per
right-hand side with a real encoding weight):

.. code-block:: python

   aperture = im.SourceAperture(0.3 * u.km, 0.05 * u.km,
                                bounds=[(None, None), (0.001, None)])  # below z = 0
   linear = problem.focus(im.Focusing(0.1, aperture=aperture, strategy="linear"))
   weft = problem.focus(im.Focusing(0.1, aperture=aperture, strategy="pointwise"))

``strategy="linear"`` averages, then squares: every source becomes one
extended source :math:`D_s = \sum_k w_k d_{s,k}` in one encoded right-hand
side and the ratio above is evaluated on :math:`D` (the cost of the point
focus). ``strategy="pointwise"`` squares, then integrates, as in WEFT:
:math:`J = 1 - \operatorname{mean}_s \sum_k \bar w_k E_{s,k} /
(\lVert d_{s,k}\rVert^2 \lVert o_s\rVert^2)`. Correlations and energies
are evaluated together on ``coarse`` nodes per axis. Their normalized ratios
are interpolated to the tapered aperture grid, and the gradient applies the
transpose of that interpolation. Increasing ``coarse`` converges to the full
pointwise quadrature without mixing exact correlations with approximate norms.
Auxiliary sources use sparse named encodings and zero observed data; observations
are mapped from the original acquisition's encoded rows, including when the
input observations use the physical-shot basis.
Source coordinates retain their units and coordinate system. Spatial focusing
supports explicit ``pressure_monopole`` sources as well as ``scalar`` and
``monopole`` point sources. Aperture nodes inherit each physical source's
amplitude and signature. Bounds include nodes on the boundary within coordinate
roundoff, capped at 0.5% of the node spacing.
Pointwise aperture focusing currently requires dense receiver sampling; sparse
surveys are rejected before submission. Linear aperture focusing retains the
original sparse receiver layout.

Aperture views require an active material-only space (use
``problem.restrict(active=["vp", "rho"])`` as appropriate). Inactive source
and other non-material controls must retain their authored values; changing
them requires a new simulation. Point focus differentiates every active control.

Both softenings bias the kinematics: an off-center node source is rewarded
for mimicking the real source, so the point focus is the unbiased objective
and the aperture is best kept small compared with the wavelength.

Per-image gathers on a Cartesian grid
-------------------------------------

For a frequency-domain ``ImageKernelJob``, request a separate tap table
for each pointwise image. For example, this mapping selects half-lags in
milliseconds and horizontal half-offsets in grid samples.

.. code-block:: python

   images = {
       "pressure_lags": {
           "IC": "pressure",
           "extension": {"kind": "half_lag", "units": "ms", "half_lags": [-10, 0, 10]},
       },
       "velocity_offsets": {
           "IC": "velocity",
           "extension": {"kind": "half_offset", "range": {"x": [-2, 2]}},
       },
   }

Pass ``images=images`` to ``ImageKernelJob``. You can also pass the same
``extension`` mapping to ``ImageSpec``. Keep per-image extensions separate
from the shared shift table of ``ExtendedImageJob``.

After the job completes, read one channel or all the gathers.

.. code-block:: python

   products = job.load_images()
   pressure = products.gather("pressure_lags")
   lags_seconds = pressure.offset_time
   illumination = products.gather("velocity_offsets", component="forward_illumination")
   first_part = products.gather("pressure_lags", part=1)
   all_gathers = products.extended

A single gather ends in a ``tap`` dimension with ``offset_time`` in
seconds or ``offset_x``, ``offset_z`` and any other spatial offsets
in the corresponding grid units. ``tap_weight`` gives the applied tap
coefficients. The default channel is ``numerator``. You can also select
``forward_illumination`` or ``adjoint_illumination``. Each gather in
a multi-product Dataset has its own prefixed tap axis and coordinates.

``products.raw`` and ``products.read_images("raw", part=1)`` return
ordinary scalar products for mixed jobs. For jobs containing only gathers
they return the gathers. The reader converts solver-stored channels into
the output frame, including the squared scale for illumination.

Extended migration from a forward template
-------------------------------------------

The :download:`Cartesian extended images notebook
<../../../tutorials/09_imaging/07_cartesian_extended_images.ipynb>`
runs a coupled experiment with three shots and seabed receivers. It shows
how to plot depth against signed half-offset, apply an offset taper and
read separate Vp and Vs images. One migration produces all three gathers
without defining inversion controls.

Create the sampling grid once. Named coordinate vectors determine the grid
shape and spacing. The same grid works with multiple jobs. Axes must be
uniform and increasing. Give each axis a Pint length unit. The grid converts
compatible axes to a common unit and exposes them through ``grid.coords``.

.. code-block:: python

   import numpy as np
   import frequensolve as fs
   from frequensolve import imaging as im

   u = fs.ureg
   grid = fs.CartesianGrid(
       x=np.arange(0, 7001, 25) * u.m,
       z=np.arange(0, 1501, 25) * u.m,
   )
   shifts = im.HalfShifts.cuts(
       x=np.arange(-500, 501, 25) * u.m,
       z=np.arange(-500, 501, 25) * u.m,
       time=np.arange(-60, 61) * 4 * u.ms,
   )

For an existing xarray model use ``fs.CartesianGrid(coords=model.vp.coords)``
with one coordinate vector per spatial axis. The original
``CartesianGrid(n=..., x0=..., x1=...)`` form is also supported.

Use the modeling job as a template. It need not have run. The migration
runs both propagations with the template's effective simulation, or with
an explicit replacement ``simulation=``. No material controls are needed.

.. code-block:: python

   forward = fs.FrequencyDomainJob("forward", simulation, frequencies)
   migration = im.ExtendedImageJob.from_forward(
       forward,
       name="energy",
       grid=grid,
       shifts=shifts,
       images={"acoustic": "energy:acoustic", "elastic": "energy:elastic"},
       observed=recorded,
       backpropagate="data",
       midpoints={"x": [2500, 3500, 4500] * u.m},
   )
   site.run(migration, check=True)
   image = migration.images.open().elastic.sel(x=3500)
   horizontal = image.isel(
       offset=(image.offset_z == 0) & (image.offset_time == 0)
   ).swap_dims({"offset": "offset_x"})
   horizontal.plot(x="offset_x", y="z", yincrease=False)

Omit ``observed`` to backpropagate the migration model's synthetic data.
Passing observations defaults to the modeled-minus-observed residual.
Use ``backpropagate="data"`` for the observations themselves. Explicit
``"residual"`` requires observations. Supply compatible recorded traces
or a completed modeling job for the observations.

For a horizontal gather of the residual, request a single shift axis in
metres. Omitting ``midpoints`` retains the whole image grid.

.. code-block:: python

   hx = np.arange(-500, 501, 25) * u.m
   horizontal_job = im.ExtendedImageJob.from_forward(
       forward, name="horizontal", grid=grid, shifts=im.HalfShifts(x=hx),
       images={
           "elastic": "energy:elastic",
           "vp": ("fwi:coupled", "vp"),
           "vs": ("fwi:coupled", "vs"),
       },
       weights=np.full(len(forward.f_list), 1.0 / len(forward.f_list)),
       observed=recorded, backpropagate="residual",
   )
   site.run(horizontal_job, procs_per_job=1, check=True)
   images = horizontal_job.images.open()
   gather = images.vs.rename(offset_x="hx").transpose("x", "z", "hx")
   gather.sel(x=3500).plot(x="hx", y="z", yincrease=False)

Frequency jobs accept the same ``(condition, property)`` pairs as
``ImageKernelJob``. Use ``("fwi:acoustic", "vp")`` for acoustic Vp and
``("fwi:elastic", "vp")`` or ``("fwi:elastic", "vs")`` for elastic velocities.
Both conditions also support ``"rho"``. On a coupled model these requests
isolate each medium's contribution. ``("fwi:coupled", "vp")`` combines
both contributions at the interface. Vs has no fluid contribution.

Sauce evaluates the material derivative at the midpoint, including the
frequency factor, and pairs the wavefields at the shifted endpoints.
The extended job sums frequencies by default. The example uses equal
weights summing to one to reproduce the ordinary Cartesian frequency mean.
At zero shift the result then corresponds to the raw FWI image for the
same forcing. There is no illumination normalization or smoothing.
Use these sampled images for inspection and filtering. For optimizer
derivatives use the material control basis and the corresponding objective.

For ordinary ``ImageKernelJob`` stacks, omitting ``weights`` takes the frequency
mean. Explicit nonnegative weights form a weighted sum before smoothing,
including illumination and per-image extensions. For example, ``[0.25, 0.75]``
gives the second frequency three times the contribution of the first.
Direct imaging, smoothing and control jobs align labelled arrays by frequency
and Laplace damping. Supply positional lists in job order. Packed
``ExtendedImageJob`` products also accept signed coefficients.

For transient RTM use the same grid with a fixed-step implicit or explicit
clock. Each full delay (twice the time half-shift) must be an integer
number of steps. By default a positive time half-shift pairs the source with a later
receiver sample. Automatic placement selects one CPU rank. Forced GPU
execution is unsupported. Choose a stable step for the forward mesh.

This example migrates recorded pressure data. Omit both ``observed`` and
``backpropagate`` to use synthetic data. With observations, the default
is the modeled minus recorded residual.

.. code-block:: python

   clock = fs.TimeIntegration.explicit(
       0 * u.s, 2 * u.s, dt=0.5 * u.ms, scheme="central_difference",
       f_max=30 * u.Hz,
   )
   # For an implicit solve, use this clock with the same imaging job.
   # clock = fs.TimeIntegration(0 * u.s, 2 * u.s, dt=2 * u.ms, scheme="gauss", order=4)
   forward = fs.TransientJob("pulse", acoustic_sim, time=clock, source=wavelet)
   shifts = im.HalfShifts(
       x=np.arange(-250, 251, 25) * u.m, time=np.arange(-40, 41, 2) * u.ms,
   )
   migration = im.ExtendedImageJob.from_forward(
       forward, name="pressure", grid=grid, shifts=shifts,
       observed=recorded_traces, backpropagate="data",
       images={"pressure": "pressure_correlation"},
       midpoints={"x": 3500 * u.m},
   )
   site.run(migration, procs_per_job=1, check=True)
   pressure = migration.images.open().pressure
   pressure.sel(offset_time=0).squeeze("x").plot(x="offset_x", y="z", yincrease=False)

Supply a trace store or a completed transient job with samples on every
step of the chosen clock. For a common-image-point panel, select one depth
as well and plot ``offset_time`` against ``offset_x``.

Use a Sauce build with native extended imaging. Each frequency task samples
the incident and receiver fields once per source batch, evaluates all requested
shifts and conditions, and writes a signed partial image. After all tasks
succeed, the solver's pack operation sums these images in frequency order.
Leave packing enabled. The SDK reads the finished image on
``migration.images.open()``. On a remote site only the final image payload
and its metadata are needed. No wavefield output is required.

Use ``midpoints`` to restrict accumulation and storage to selected image
locations. The grid still covers both shifted endpoints. Cuts and explicit
tuples avoid computing unwanted combinations. The returned dataset occupies
memory proportional to the requested image. Use ``dataset.to_netcdf(...)``
to export a labeled copy.

* Frequency migration uses one rank per frequency. It supports pressure
  correlation and acoustic energy on acoustic and coupled models, and
  elastic energy on elastic and coupled models. The corresponding
  FWI conditions accept a property per image. Migration averages
  shots and sums frequencies with optional real ``weights``. Put the
  source spectrum in the acquisition. Nonzero time shifts require real
  frequencies. To bound the native image accumulator, set
  ``migration.native_job.extra["extension_workspace_bytes"]`` before submission.
  The default is 512 MiB divided by the ranks per node. Larger images are
  written in slabs and updated between source batches. Solver fields and
  the returned dataset use additional memory.
* Transient migration uses one CPU rank, one shot batch, a fixed mesh
  and one receiver group. It sums shots and weights samples by step
  length. The two conditions are pressure correlation in acoustic models
  and ``displacement_correlation`` on a solid-only grid in coupled models.
  Transient extended energy and FWI conditions are unavailable.
* Implicit Newmark and generalized-alpha sample endpoints. Gauss 4/6/8
  and Radau 3/5/7 use interval midpoints. Generalized-alpha requires
  fixed or free boundaries. Implicit jobs retain the forward trajectory.
* Explicit jobs use one pressure channel in Pa with a fixed global
  step. Both centered schemes, explicit generalized-alpha and RK4
  support acoustic and coupled models. IMEX4 supports acoustic models.
  Use fixed or free boundaries. Stretched PML is available with
  second-order centered steps and acoustic RK4. Explicit jobs retain
  source samples at the required grid points over the record. Selecting
  midpoints reduces that storage. Both propagators use circular histories
  for the requested time lags.

.. _image-domain-tomography:

Image-domain velocity inversion
-------------------------------

For a fixed set of pressure reflections, use
:class:`~frequensolve.imaging.ImageDomainProblem` to evaluate and differentiate
an extended pressure image. Use the same :class:`~frequensolve.TransientJob`
template, observations, site and model controls as transient FWI. The
receiver wavefield here is driven by the observations themselves. Prepare
reflections first if the direct arrival would dominate the image.

.. code-block:: python

   import numpy as np
   import xarray as xr
   import frequensolve as fs
   from frequensolve import imaging as im

   u = fs.ureg
   # forward is a centered, fixed-step acoustic TransientJob.
   problem = im.ImagingProblem.from_forward(
       forward,
       controls=im.MeshParameters("vp", "layer0", frequency=6*u.Hz, epw=4),
       observed=reflection_store,
       site=site,
       submit_options={"procs_per_job": 1},
   )
   grid = fs.CartesianGrid(x=np.arange(0, 8001, 50)*u.m,
                           z=np.arange(0, 2001, 25)*u.m)
   shifts = im.HalfShifts(x=np.arange(-400, 401, 50)*u.m,
                          time=np.arange(-80, 81, 8)*u.ms)
   # Sharing the cip dimension selects these three points in order.
   picks = {
       "x": xr.DataArray([3000, 4000, 5000], dims="cip", attrs={"units": "m"}),
       "z": xr.DataArray([1200, 1200, 1200], dims="cip", attrs={"units": "m"}),
   }
   gathers = im.ImageDomainProblem(problem, grid=grid, shifts=shifts, midpoints=picks)
   image = gathers.image()     # cip, offset_x, offset_time
   v = problem.state.values.copy()
   penalty = gathers.dso(3*u.km/u.s) / 400
   loss = gathers.objective(penalty, normalize=True)
   value, gradient = loss.value_and_gradient(v)

The grid controls image sampling. The entries of ``v`` and ``gradient``
follow the mesh control registry, including its units, transform and active
support. For example an identity mesh perturbation to Vp authored in km/s
starts at zero and an increment of 0.1 adds 100 m/s. Keep the wave mesh and
time step fixed over the accepted velocity range.

The solver sums over shots before it computes the penalty. For a diagonal
operator P, sample weights w and image I, minimize half the sum of
``w * (P * I)**2``. Normalization divides by the sum of ``w * I**2`` and
includes the derivative of that denominator. Out-of-grid pairs appear as NaN
in the image and contribute zero to the functional. Use
``gathers.adjoint(v, dual)`` to apply the transpose to a signed image dual.
To maximize energy under a point-spread envelope, form a new objective at
the start of a stage and hold it fixed during that stage.

Labelled operators, weights and duals follow the image's named dimensions
and physical coordinates. A time axis can use milliseconds and either lag
convention. For repeated paired picks, keep identical rows in occurrence
order or supply unique offset labels. Unlabelled arrays follow image order.
Use a Sauce build with compact image factors. Scalars, per-midpoint masks
and per-shift penalties are stored once and broadcast during evaluation.
Fully varying inputs use the original dense layout.

.. code-block:: python

   envelope = gathers.illumination(v, sigma=(0.8, 1.2))
   focus = gathers.objective(envelope / envelope.max(), maximize=True)
   value, gradient = focus.value_and_gradient(v)

A conventional zero-shift reflectivity image can replace the unit spikes.
Use ``gathers.point_spread(v, reflectivity=r)`` with one real amplitude
per midpoint. For the stabilized Yang and Sava illumination ratio,
compute ``gain = gathers.illumination_gain(v0)`` once and pass
``weights=gain**2`` to the objective. The estimate sets reflectivity to
zero outside the selection. It needs a single all-zero shift.

Transient pressure inversion uses one batch of shots, a single pressure
receiver group and fixed observations. Use meshed Vp at fixed density
in a lossless acoustic medium. Stretch PML is supported. Keep the objective
file and observations readable by the solver.

* For ``central_difference``, use a build advertising
  ``imaging.transient.tomography``. MPI ranks exchange sampled image values
  in global point order. Set ``checkpoint_interval`` on the image problem
  to limit the derivative history, or omit it to store every step.
* For implicit migration, choose ``scheme="radau"`` with ``order=3`` or
  ``order=7`` in the forward job's ``TimeIntegration`` and use a solver
  advertising ``imaging.transient.tomography.radau``. Use one rank,
  ``imaging_stride=1`` and omit ``checkpoint_interval``. The full-history
  gradient stores two real endpoint components and two complex stage
  fields per conjugate pair for every element-local row, shot and step.
  Image-only evaluations store the sampled time series and current step.

The solver stacks the complete image before forming the focusing loads.
A gradient includes both the source and receiver terms. The two additional
propagations apply these loads even when the full histories are available.

Elastic and coupled image objectives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A solver reporting ``imaging.transient.tomography.vector`` or
``imaging.frequency.tomography.vector`` can migrate fixed observations into
solid displacement gathers. Use a directed displacement receiver in metres
with a point force for an elastic survey. For frequency execution the
force and receiver directions must match and be constant. For a marine
survey, use a pressure monopole and one water pressure component in Pa.
Place the image grid entirely below the seafloor. Use one dense group and
a single shot batch. Use centered second-order time stepping or pass spectrum and
weights as in the frequency example below.

.. code-block:: python

   controls = im.ControlSpace(
       vp=im.MeshParameters("vp", "lower", frequency=6*u.Hz, epw=2),
       vs=im.MeshParameters("vs", "lower", frequency=6*u.Hz, epw=2),
   )
   base = im.ImagingProblem.from_forward(
       forward, controls=controls, observed=observations, site=site,
       submit_options={"procs_per_job": 1},
   )
   problem = im.ImageDomainProblem(
       base, grid=grid, shifts=shifts, midpoints=picks, contributions="reflections",
   )
   op = problem.dso(2100*u.m/u.s)
   lin = problem.objective(op, normalize=True).linearize()
   stack = problem.read_image(lin)
   vp, vs = lin.gradient["vp"], lin.gradient["vs"]

The image sums matching Cartesian components of source and receiver
displacement. The material transpose includes both wavefields. In a
transient gradient the stiffness terms require a third full history.
The optional ``contributions`` argument also works with acoustic pressure.
Choose ``"all"`` for the ordinary product, ``"reflections"`` for opposite
vertical directions and ``"backscattering"`` for matching ones. These are
kinematic labels. Both include mode conversions and can include multiples.
Their signed sum recovers the ordinary image before applying any penalty.

Vertical separation uses the full depth range of each selected endpoint
column and, in time, the full sampled trace. The transforms are zero padded
and cropped. Allow depth margin around a pick to reduce edge effects.
Directional transient jobs keep extra source and receiver samples and
temporary storage for the transpose.
A directional ``point_spread`` uses the same branch for the adjoint
and the migration in the reflectivity normal operator.

For coupled frequency imaging the SDK multiplies the conjugated pressure
data by :math:`(2\pi f)^2` when forming the reciprocal water monopoles.
This is the transpose of the solid-force to pressure transfer. Keep the
supplied spectrum and quadrature weights unchanged. Supply velocity
perturbations in each resolved block's ``value_units``, which can differ
from the project default if the material had explicit units.

Frequency-domain pressure tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use increasing positive real frequencies and a solver advertising
``imaging.frequency.tomography.pairs``. For a sampled wavelet and a time-domain
trace store on the same clock, both spectra here use the unscaled DFT.

.. code-block:: python

   f = np.arange(2, 42) / 2.2
   dt = 0.001
   time = np.arange(2201) * dt
   a = (np.pi * 7.5 * (time - 0.24))**2
   spectrum = np.exp(-2j*np.pi*f[:, None]*time) @ ((1 - 2*a)*np.exp(-a))
   forward = fs.FrequencyDomainJob("migration", simulation, list(f))
   base = im.ImagingProblem.from_forward(
       forward, observed=observations, site=site,
       controls=im.MeshParameters("vp", "layer0", frequency=6*u.Hz, epw=4),
       submit_options={"procs_per_job": 1},
   )
   gathers = im.ImageDomainProblem(
       base, grid=grid, shifts=shifts, midpoints=picks, spectrum=spectrum,
       weights=np.full(len(f), 2*dt**2/2.2),
   )
   objective = gathers.objective(gathers.dso(3*u.km/u.s), normalize=True)
   lin = objective.linearize()
   image = gathers.read_image(lin)
   value, gradient = lin.value, lin.gradient.values

The stack weights implement positive-frequency quadrature for this
example. Supply weights consistent with the transform and the frequency
spacing of your own data. One uniform pressure monopole per shot, a single
dense pressure group in Pa and fixed data are required. An explicit unit
source multiplier is equivalent to the default. Positions in registered
survey frames are converted to global metres before pairing.

Each shot stores its spectrum and one load per receiver. The two fields
for a shot are solved together. By default each batch contains up to
32 shots (64 right-hand sides). Set ``simulation.acquisition.max_batch``
to change this limit in right-hand sides. Odd limits round down to whole
pairs, with a minimum of one pair. Each task sums signed images over batches
before the frequency stack. The SDK evaluates the scalar on the completed stack
and submits the real image dual for a second set of material gradient
tasks. Point-spread demigration is currently transient only.

For an objective gradient, the SDK saves both native wavefields per frequency
when the solver advertises ``imaging.frequency.tomography.background`` and the
site supports background reuse. Independent gradient tasks restore the fields
from the site's result storage. A missing or corrupt file triggers a paired
solve for that frequency. The SDK releases these checkpoints after the gradient
job. Image-only calls, value-only trials and standalone adjoints skip capture.
Set ``reuse_background=False`` on ``ImageDomainProblem`` to trade recomputation
for less temporary disk use.

For a worked example, see the
:download:`Cartesian extended images tutorial <../../../tutorials/09_imaging/07_cartesian_extended_images.ipynb>`.
It shows how to define the image grid and inspect signed spatial offsets.

One-way acoustic shot-record migration
---------------------------------------

Use ``im.ShotProfileJob`` for 2D acoustic shot records already sampled on a
common horizontal datum. It propagates observed pressure and source spectra
downward in Sauce. No forward job, residual or saved wavefield is required.
For a two-way simulation or coupled physics, use ``ExtendedImageJob`` above.

For example, let ``records`` contain reflection data ordered by source,
receiver and time. The direct arrival has already been muted. Use a positive
frequency band, the matching source spectrum and a one-sided Fourier weight.
All traces share the same time origin. Here ``dt`` is in seconds, ``vp`` in m/s
and position arrays are in metres. The first depth is the survey datum.

.. code-block:: python

   import numpy as np
   import xarray as xr
   import frequensolve as fs
   from frequensolve import imaging as im

   u = fs.ureg
   nt = records.shape[-1]
   f = np.fft.rfftfreq(nt, dt)
   band = (f >= 3) & (f < 23) & (f < 0.5 / dt)
   data = xr.DataArray(
       np.fft.rfft(records, axis=-1)[..., band],
       dims=("source", "receiver", "frequency"),
       coords={"frequency": ("frequency", f[band], {"units": "Hz"})},
   )
   speed = xr.DataArray(
       vp, dims=("z", "x"), coords={"z": z, "x": x}, attrs={"units": "m/s"},
   )
   shifts = im.HalfShifts.cuts(
       x=np.arange(-20, 21) * (x[1] - x[0]) * u.m,
       time=np.arange(-20, 21) * 7.5 * u.ms,
   )
   job = im.ShotProfileJob(
       velocity=speed, observed=data, signature=np.fft.rfft(wavelet, nt)[band],
       source_x=shot_x * u.m, receiver_x=channel_x * u.m,
       midpoints=x[20:-20:10] * u.m, shifts=shifts,
       padding=20, references=4, weights=np.full(band.sum(), 2.0 / nt),
   )
   result = job.run(solver="/path/to/fs2d_s", threads=8)
   section = result.section                       # (z, x)
   gathers = result.gather                        # (z, midpoint, offset)
   h = gathers.where(gathers.offset_time == 0, drop=True).swap_dims({"offset": "offset_x"})

``receiver_x`` can be shared or vary by shot. Use zero traces and a valid
position for missing receivers. Supply ``signature`` per frequency or per
frequency and shot. Its default is a unit impulse. The sum over shots and
frequencies uses each real weight once. The FFT convention is the negative
exponent in NumPy. The solver multiplies the conjugate of the source at
the midpoint minus the spatial half-shift by the receiver at the midpoint
plus the half-shift and by default applies :math:`\\exp(4\\pi i f \\tau)`. Check the lag sign
when comparing to archives. Positive time shifts in the Madagascar Sigsbee
``SRC0t`` gathers correspond to negative time shifts under the default.
Choose ``sign_convention="source_later"`` to use their time labels.

Use ``im.HalfShifts(x=..., z=..., time=...)`` for a Cartesian product,
``im.HalfShifts.cuts`` for individual axes or ``im.HalfShifts.offsets`` for
specified tuples. Acquisition and midpoint positions must land on the
uniform x axis. Spatial shifts must be integer grid steps. A nonuniform
depth axis allows a long first step through homogeneous water. Vertical
shifts require uniform depth sampling. Pairs outside the model return NaN.

The local FFTW-enabled solver uses one MPI rank and OpenMP over frequencies.
``padding`` adds tapered samples on each side. ``references`` sets the maximum
number of reference slownesses for split-step interpolation at each depth.
Use undamped spectra. A nonzero Laplace line requires a different propagator.
Frequency-labelled weights and signatures are matched to the observation
band. A signature with named ``source`` and ``frequency`` dimensions can use
either dimension order. Plain matrices use ``(frequency, source)``.

Threads share one section and gather. Each worker retains private wavefields
and the requested earlier endpoints for vertical shifts. Choose
a subset of midpoints or separate cuts to limit the size of the gathers.

Angle decomposition
~~~~~~~~~~~~~~~~~~~

Apply a local slant stack to the reduced gathers. Horizontal half-offsets
give signed reflection half-angles. Time shifts give unsigned angles
and require the migration velocity at each output sample. Supply structural
slope ``slope=dz_dx`` for dipping layers. Its default is zero.

.. code-block:: python

   angles = np.arange(0, 65) * u.degree
   horizontal = im.angle_gather(gathers, axis="x", angles=angles)
   temporal = im.angle_gather(
       gathers, axis="time", angles=angles, velocity=speed.sel(x=gathers.midpoint, method="nearest")
   )

The stack interpolates linearly along depth and sums supported shifts.
It uses the sign convention recorded on ``offset_time``, with receiver-later
as the default. Profiles may express their coordinates in compatible units.
The output retains the input amplitude unit when supplied.
There is no illumination correction or true-amplitude normalization.
For the equations and examples see
`Sava and Fomel (2006) <https://ahay.org/RSF/book/cwp/tsic/paper.pdf>`_.

.. _pressure-eiv:

Extended images from sampled wavefields
---------------------------------------

Choose the pairs of points with ``HalfShifts`` and the imaging condition
with ``im.eiv``. For example, to image one reflection, supply the incident
and backpropagated receiver fields for one shot. Backpropagate the recorded
reflection itself. Using an observed-minus-predicted residual changes the
meaning of the image.

Coordinate selection
~~~~~~~~~~~~~~~~~~~~

Name the coordinates as they appear on the fields. Independent coordinate
vectors request all combinations. Omitted components are zero.

.. code-block:: python

   import numpy as np
   from frequensolve import imaging as im

   from frequensolve import ureg as u

   dx = np.arange(-400, 400, 10) * u.m
   dt = np.arange(-80, 80) * 2.5 * u.ms
   shifts = im.HalfShifts(x=dx, time=dt)
   point = im.eiv(source, receiver, shifts, midpoints={"x": 2250, "z": 400})

For transient sampled pressure and energy, short lag lists use direct
correlation. Wide windows use zero-padded FFTs on spatial tiles. The result
keeps the requested lag order and has zero overlap beyond the recording.

The returned xarray has midpoint dimensions ``x``, ``z`` and offset dimensions
``offset_x``, ``offset_time``. A scalar midpoint selection retains a length-one
dimension. Omit ``midpoints`` for the full image, or use label arrays and
inclusive slices. Midpoint labels follow the field's native coordinate units.

By default a positive time half-shift pairs an earlier source sample
with a later receiver sample. To use the opposite convention, set
``sign_convention="source_later"`` on ``HalfShifts``, ``HalfShifts.cuts``
or ``HalfShifts.offsets``. For example, this pairs the source at
:math:`t+\tau` with the receiver at :math:`t-\tau` for every horizontal
offset. The positions stay at :math:`x-h` and :math:`x+h`.

.. code-block:: python

   shifts = im.HalfShifts(x=dx, time=dt, sign_convention="source_later")

The requested coordinates and their order are unchanged. The time
coordinate records the convention in ``offset_time.attrs["sign_convention"]``.
Use ``"receiver_later"`` for the original convention. The same choice
applies to the image, its derivative, the adjoint and shot-profile migration.

Use a mapping for coordinate names known only at run time. The same
constructor accepts Cartesian, meridional and other uniformly sampled length
axes. By default, spatial half-shifts must land on grid points. For linear
interpolation, see :ref:`sampled-offset-angle`. Pairs outside the grid,
including negative radii, return NaN.

.. code-block:: python

   cartesian = im.HalfShifts(x=dx, y=[-20, 0, 20] * u.m, z=[-10, 0, 10] * u.m, time=dt)
   meridional = im.HalfShifts({"r": dx, "z": [-10, 0, 10] * u.m, "time": dt})

For specified tuples only, share an ``offset`` dimension across the coordinates.
Both forms below request the same three pairs. The output retains the row order
and carries the coordinates ``offset_x`` and ``offset_time`` on ``offset``.

.. code-block:: python

   selected = im.HalfShifts.offsets(
       [(0, 0), (50, 0.005), (-50, -0.005)], dims=("x", "time")
   )
   paired = im.HalfShifts(
       x=("offset", [0, 50, -50]),
       time=("offset", [0, 5, -5], {"units": "ms"}),
   )
   assert selected == paired

When columns have explicit ``offset`` labels, the first labelled column
sets row order. Other labelled columns must describe the same unique labels
and may use a different order. Unlabelled columns are positional. Repeated
physical samples remain valid. A homogeneous spatial table accepts a length
unit and a time-only table accepts a time unit. For mixed columns, label the
individual axes as above or supply positional metres and seconds.

For orthogonal cuts use ``cuts``. This example evaluates 239 distinct shifts,
counting the origin once. The product of the two axes would have 12,800 pairs.

.. code-block:: python

   cuts = im.HalfShifts.cuts(x=dx, time=dt)
   image = im.eiv(source, receiver, cuts, midpoints={"x": 2250})
   space = image.isel(offset=image.offset_time == 0).sortby("offset_x")
   time = image.isel(offset=image.offset_x == 0).sortby("offset_time")

Use ``.mean("x")`` over a chosen common aperture to average midpoints.
For large images select the desired region before evaluation. The SDK loads
the contributing wavefield rows and allocates the requested output.
For sparse multidimensional offset pairs the SDK gathers donor coordinates
together when this saves work over independent spatial selections. Shots and frequency batches can be summed after imaging.

Field conventions and conditions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use matching spatial coordinates and one ``frequency`` or ``time`` dimension.
Bare shift values use metres and seconds. Field coordinates default to
metres, seconds and Hz. At a midpoint **m**, pair the source at
**m** − **h**, *t* − τ with the receiver at **m** + **h**, *t* + τ.
This is the default convention, which follows ``HalfLags``. Use
``sign_convention="source_later"`` to reverse the time shifts.
Transient fields are real with zero
outside the record. The full delay 2τ must be an integer sample count.

Supply receiver fields in forward physical time. For retained reciprocal
frequency solutions, restore the RHS scales and conjugate the reciprocal
field once. By default the spectral stack sums the real part of
``conj(source) * receiver * exp(4j * pi * frequency * tau)``. With
``source_later`` the phase exponent changes sign. Optional
``weights`` multiply the frequency bins. No additional wavelet, Fourier
normalization or illumination compensation is applied.

* ``pressure_correlation`` (default) accepts scalar pressure DataArrays or
  Datasets containing ``pressure``. Labelled pressures are converted to Pa.
  The result carries ``Pa^2`` for this unnormalized sample sum. Bare fields
  paired with labelled ones are assumed to be in Pa. If both fields are bare,
  their numerical convention is preserved. This is the undifferentiated pressure
  product. Sauce's native frequency-domain ``pressure`` kernel includes an
  additional angular-frequency factor with its reciprocal adjoint field.
* ``energy:acoustic`` uses pressure and particle velocity. The sum is the
  pressure product plus the velocity dot product weighted by squared
  midpoint impedance, (ρ Vp)². For a coupled field use the all-media channels.
* ``energy:elastic`` uses solid particle velocity and raw symmetric stress.
  Following Sauce's sign, it returns the negative sum of the
  density-weighted velocity dot product and the stress–strain contraction. Compliance uses real, isotropic midpoint properties. Zero Vs
  marks fluid. An elastic pair with a fluid midpoint or endpoint gives zero.

.. code-block:: python

   acoustic = im.eiv(
       incident, backpropagated, cuts,
       condition="energy:acoustic", material={"rho": rho, "vp": vp},
   )
   elastic = im.eiv(
       incident_solid, backpropagated_solid, cuts,
       condition="energy:elastic", material={"rho": rho, "vp": vp, "vs": vs},
   )

Energy inputs are xarray Datasets with ``velocity`` on a labeled ``component``
axis and either scalar ``pressure`` or ``stress`` on ``stress_component``.
For 2D plane strain use components x, z and stresses xx, zz, xz.
In 3D include all three normals and three distinct shears. For an
axisymmetric meridional section, reconstruct the fields at a fixed azimuth
first. Use velocities r, z and stresses rr, tt, zz, rz, including hoop
stress tt. For torsional motion include t velocity and rt and tz shears.

Supply material as a mapping or Dataset of scalars or spatially aligned
DataArrays. Labelled fields and material values are converted to SI. With
units on all required inputs, the acoustic result carries ``Pa^2`` and
the elastic result carries ``Pa``. Bare values should use consistent
units. For mixed inputs supply bare values in SI.
These operations run on sampled fields in Python and return the signed image
channel. They do not launch a solver or form a material-control gradient.

.. _sampled-offset-angle:

Subsurface offsets and angle gathers
-------------------------------------

Use ``im.eiv`` with one source field and its receiver field sampled on the
same regular spatial axes. At a midpoint *m*, the incident field is sampled
at *m* − *h* and the receiver field at *m* + *h*. The coordinate
``offset_x`` is this signed **half-offset** in metres. Zero half-offset
gives the conventional image for the same imaging condition. It differs
from a zero-degree stack, which sums responses across the aperture.

.. code-block:: python

   import numpy as np
   from frequensolve import imaging as im

   shifts = im.HalfShifts(x=np.arange(-150.0, 150.1, 6.0))
   cig = im.eiv(source, receiver, shifts, interpolation="linear")
   migrated = cig.sel(offset_x=0)
   angles = im.angle_gather(
       cig, axis="x", angles=np.linspace(-45, 45, 51),
       reduction="mean", include_fold=True,
   )
   supported = angles.where(angles.fold >= 10)

By default spatial shifts must land on samples. For a different physical
spacing, such as 6 m half-offsets on a 6.25 m grid, ``interpolation="linear"``
interpolates each donor field before forming the product. It supports
pressure correlation and acoustic inverse scattering on uniform grids.
It never extrapolates or changes native job sampling. Choose the grid
to resolve the wavefields before applying the interpolation. Select
``midpoints`` or use ``HalfShifts.cuts`` for sparse requests. Keep a common
grid, sign convention and amplitude scaling when summing shots.

Acoustic inverse scattering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``condition="isic:acoustic"`` with two xarray Datasets. Supply
``pressure_gradient`` in Pa/m in both, with one labelled ``component``
per spatial dimension. Supply source ``pressure`` in Pa. For frequency
data, supply receiver ``pressure`` in Pa and undamped frequencies in Hz.
For time data, supply receiver ``pressure_tt`` in Pa/s² evaluated on the
original physical time clock. Compute derivatives before decimation or
cropping. This interface consumes sampled fields directly.

.. code-block:: python

   cig = im.eiv(
       source_fields, receiver_fields, shifts, condition="isic:acoustic",
       material={"vp": speed, "rho": density}, interpolation="linear",
   )

With source *s* and receiver *r*, the discrete sum uses
:math:`-(s\,\partial_{tt}r/v_p^2 + \nabla s\cdot\nabla r)/\rho`.
Static midpoint speed and density use m/s and kg/m³. In frequency space
take the real part with the source conjugated and replace the receiver
second derivative by :math:`-(2\pi f)^2 r`. Provide the receiver field
in forward physical time. Restore RHS scales and conjugate time-reversed
reciprocal spectra once before use. Supply spectral quadrature and
Fourier normalization through ``weights``. For transient integration
multiply the sample sum by the time step. This is the fixed-background
acoustic reflection condition. See the
`JUDI imaging condition guide <https://slimgroup.github.io/JUDI.jl/dev/tutorials/imaging_conditions/>`_.

Angle transform and transpose
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use increasing depth ``z``. Horizontal stacks sample
:math:`z+h\tan\theta` at signed reflection half-angles in degrees.
For ``axis="time"``, provide midpoint ``velocity`` and optional structural
``slope=dz_dx``. Receiver-later half times sample
:math:`z-\tau v\sqrt{1+\mathrm{slope}^2}/\cos\theta`.
Time shifts resolve unsigned angles. A joint shift table must contain
the requested axis with the other shifts at zero.

The default ``reduction="sum"`` matches the discrete slant stack.
``"mean"`` divides by the number of finite, in-bounds contributions per
depth and angle. Both return NaN for unsupported samples. The optional
``fold`` coordinate records the count. Neither reduction applies
illumination or true-amplitude correction. See
`Sava and Fomel (2006) <https://ahay.org/RSF/book/cwp/tsic/paper.pdf>`_.

For a residual on the angle grid, use the matching transpose with the
original gather as a support template. Preserve the axis, reduction,
velocity and slope. The transpose acts on real samples with fixed masks
and unweighted discrete inner products. NaN residuals are muted.

.. code-block:: python

   offset_gradient = im.angle_gather_adjoint(
       angle_residual, cig, axis="x", reduction="mean"
   )

.. _imaging-extension:

Extension and reflectivity
--------------------------

Model extension (FWIME) attaches an auxiliary tap space to material blocks:
one symmetric half time-lag axis (``HalfLags``) or one spatial half-offset
axis (``HalfOffsets``) per field, with its own inner solve. The extended problem
satisfies the same protocol as the problem, so ``im.FWI`` accepts it
unchanged.

Both axes are symmetric. A half offset ``h`` pairs the incident field at
``x - h`` with the adjoint field at ``x + h``; a half lag ``tau`` pairs the
incident field at ``t - tau`` with the adjoint field at ``t + tau``, the
time-shift imaging condition ``I(x, tau) = sum_t u(x, t - tau) a(x, t + tau)``.
Each tap therefore delays the scattering source by ``2*tau``. Real and complex
physical frequencies are supported. For ``f = f_real + 1j*f_imag`` and half lag
``tau`` seconds, each tap is multiplied by
``exp(4*pi*f_imag*tau) * exp(-1j*4*pi*f_real*tau)``.
Adjoints retain the conjugate of the full factor; tap coordinates remain real.
For example, declare ``frequencies=[3.0-2.0j]`` on the underlying problem;
FrequenSolve exports ``f_list: [[3.0, -2.0]]``. Large imaginary-frequency/lag
products can impair conditioning; Sauce rejects factors that are not
representable in its working precision (single precision in production builds).

``HalfLags`` replaced ``Lags``, which took the full source delay
``lambda = 2*tau``. ``HalfLags(control, count, origin / 2, spacing / 2)``
reproduces the taps of ``Lags(control, count, origin, spacing)`` exactly; halve
``lag_scale`` as well when ``lag_penalty`` is used. The ``to_xarray`` lag
dimension is ``tau`` (seconds). With solvers older than the
``imaging.extension.half_lags`` capability, FrequenSolve sends the equivalent
full-delay request.

.. code-block:: python

   from frequensolve.imaging.extension import Extension, HalfLags

   ext = Extension(
       fields=[HalfLags("vp", count=5, origin=-10 * u.ms, spacing=5 * u.ms)],
       lag_penalty=1.0, lag_scale=10 * u.ms,   # damping="auto", tolerance=1e-3 by default
   )
   xp = problem.restrict(active=["vp"]).extend(ext)   # material blocks only; shares state, site and cache
   xp.capabilities()                         # real or complex frequencies; waveform terms, no source blocks
   v = xp.vector()                           # active slice of the current state
   xp.value(v), xp.gradient(v)               # reduced objective and background gradient
   # xp.normal(v) is currently available only for independent/single-frequency fits.
   B = xp.linearize(v).jacobian              # tap-space Jacobian; B.H @ r -> ExtensionVector
   solutions = xp.solve_all(v)               # one (ExtensionVector, ExtensionSolveReport) per frequency
   taps, report = xp.solve(v)                # one shared fit over the whole band
   taps.to_xarray()["vp"].sel(tau=0).plot()
   result = im.FWI(xp, stages=stages).run()  # FWIME

.. _imaging-inner-damping:

The extension's inner fit solves the Tikhonov system
``(B^H W B + lambda I + P) x = B^H W d`` for its taps (``P`` is the lag or
offset axis penalty). ``damping`` sets ``lambda``: the objective gains
``lambda / 2 * ||x||^2``. The default ``damping="auto"`` scales
it to the problem. At the start of each stage the solver estimates the largest
eigenvalue ``rho`` of ``B^H W B`` (frequency weights and data weighting
included) with a short Lanczos iteration and sets
``lambda = relative_damping * rho`` (default ``relative_damping=1e-3``). This
bounds the condition number of the fit by about ``1 / relative_damping``,
whatever the data amplitude, so the default ``tolerance=1e-3`` is reached
within the default 200 CG iterations (about 70 on a small 2D lag
example). ``lambda`` is then frozen for the stage:
every trial background of a stage minimizes the same objective, so line searches
and reduced gradients stay consistent. A new stage (other frequencies, weights,
active blocks of the inner fit or extension axes) estimates its own value.

The estimate costs at most 20 normal products, usually 5-10, and runs inside
the first solve job, so it adds no job. ``xp.inner_damping`` returns ``rho``,
``relative_damping`` and ``lambda`` (one value per frequency for independent
fits). The values are stored in ``<workdir>/extension/damping.json``, keyed by
stage and starting model, and in each ``FWI`` checkpoint, so restarts and reruns
reuse the frozen ``lambda``.

A number is an absolute ``lambda`` and skips the estimate; use it to reproduce a
known setting. Raise ``relative_damping`` (for example to ``1e-2``) when the fit
needs too many iterations; lower it for a closer fit. Combining a number with
``relative_damping`` raises. Axis penalties (``lag_penalty``,
``offset_penalty``) remain absolute weights, so with automatic damping, size
them against the reported ``lambda``.

``Extension`` defaults to ``frequency_coupling="shared"``. One tap vector is
fit to all frequencies: weighted data normals and right-hand sides are summed
before the common solve, with the regularizer added once. This is not an average
of separately fitted taps. The reduced background gradient uses those same
shared taps and frequency weights. ``solve`` returns the common taps and
aggregate report. For a shared multi-frequency fit, Sauce caches one tap file
on task 1. ``solve_all`` pairs the same read-only vector with each frequency's
own report. Use ``taps.copy()`` to edit a fit.

``taps.to_xarray()`` labels spatial axes and shifts in physical units where
known. Fields with different grids use qualified names such as ``rho__depth``.
``taps.space.pack(dataset)`` aligns labelled fields by coordinate, including
the complete offset vectors. Plain arrays use positional order.

For meshed time-lag and space-offset controls, each Sauce frequency task
forms its own covector. A final Sauce pack operation combines the columns
in frequency order. Use a solver with native extension packing. The SDK
reads one packed result for each extended residual gradient, adjoint,
tap normal, reduced model gradient or reduced normal action. The raw
adjoint uses unit weights. The other sums apply the objective weights
once. Each linearization keeps at most ``cache_capacity`` recent results
per action, including reduced normal products. A forward Jacobian action returns data at each frequency.

Reading ``lin.value``, ``lin.solve_reports`` or ``lin.gradient`` does
not download the fitted models. Access ``lin.taps`` or ``xp.solve_all()``
to retrieve them while the job cache is available. Independent fits keep
their frequency identities. The pack step never averages fitted models.
On remote sites the task covectors remain in the job cache, and the
aggregate is a durable pack artifact.

For progress images during an L2 fit, set
``gradient_checkpoints="iterations/gradient"`` on ``Extension``. Set
``gradient_checkpoint_interval=10`` to compute and export only every tenth
accepted CG iterate (default 1); skipped iterations incur no checkpoint solves.
Selected iterations export ``gradient_cg_<iteration>_<task>.h5`` and a matching JSON
completion record. These are fixed-tap background covectors, **not** stationary
reduced gradients until the inner fit converges. They add three propagation
solves per source batch and frequency per checkpoint. They reuse the existing
factors and do not restart CG. Aggregate task covectors with the same frequency
weights as the fit; the JSON data objectives are unweighted per-frequency values.

The first shared implementation supports waveform L2 values and gradients on
``LocalSite``. It launches one persistent MPI group per frequency, keeping factors
and incident checkpoints alive during the inner iteration. ``procs_per_job`` is
the spatial rank count **per frequency**; the site's total thread budget must be
at least the frequency count times that rank count. Memory is the sum of the
simultaneously resident frequency workers (including their checkpoint budgets).
All frequencies must use the same physical control basis, axis and field scales;
freeze meshed property artifacts and, for profile controls, reference units.
The solver checks these identities and maps differently partitioned coordinates
by global control ID. A failed worker fails the band; partial frequency retry or
reuse is not valid for the shared iteration.

Shared robust-loss fits, shared reduced-Schur actions and automatic remote-site
launching are not yet supported. Set ``frequency_coupling="independent"`` only
when separate per-frequency extensions are intentionally wanted; that mode
retains the existing robust and reduced-Schur workflows.

:class:`~frequensolve.imaging.ReflectivityParameters` is an ordinary block.
When the space contains one, the problem emits the joint
background-plus-reflectivity operator, and the ``reflectivity.<name>``
blocks take part in ``restrict``, gradients, the normal operator (with
background-reflectivity cross terms) and stages like any other block. A
:class:`~frequensolve.imaging.ReflectivityField` borrows a material map with
``basis="vp"`` or brings its own with ``control=im.DepthProfile(...)``.
Extension and reflectivity are mutually exclusive in one problem and the
combination is rejected at construction.

Restricting active controls freezes coefficients; it does not remove fields
from the physical prediction. A background-only stage retains every reflectivity
field at its current value and still uses the joint operator. Likewise, selecting
one reflectivity field retains the other fields. Joint-workflow restrictions
continue to apply when all reflectivity controls are inactive. At the same full
state, restrictions preserve predicted data and objective values and select only
the corresponding Jacobian columns and gradient entries.

Reflectivity scattering excludes PML cells. Independent synthetic recovery tests
must keep the absorbing-layer properties at the background values, rather than
extend the truth contrast into that excluded region.
Scattering also holds physical boundary coefficients fixed. A nonlinear truth
comparison must preserve material-dependent boundary impedances; keep contrasts
away from those boundaries when testing reflectivity accuracy.

.. code-block:: python

   space = im.ControlSpace(
       vp=im.DepthProfile("vp", "sediment", spacing=25 * u.m, transform="log"),
       refl=im.ReflectivityParameters("vp_ip", fields=[im.ReflectivityField("ip", layer=2, axis=2, basis="vp")]),
   )
   stages = [
       im.Stage([3, 5], iterations=10, active=["vp"]),
       im.Stage([5, 8], iterations=15, active=["vp", "refl"]),
   ]

Reflection waveform inversion (RWI), which refits the reflectivity inside every
background update, is disabled in this version.

Wavefield reconstruction inversion
----------------------------------

Wavefield reconstruction inversion (WRI) replaces the FWI objective by
:math:`J(m) = \min_u \tfrac{p}{\lambda^*} E(m, u) + \tfrac{1}{2}\|S^{-1}(P u - d)\|^2`
per source and frequency, where :math:`E` is the DPG PDE-residual energy,
:math:`p` the penalty and :math:`\lambda^*` the scale.
``problem.wri(penalty)`` returns a :class:`~frequensolve.imaging.WRIProblem`:
the problem's controls, observed data, frequencies, weights and state with the
WRI objective. It follows the problem protocol, so
:class:`~frequensolve.imaging.FWI`, :class:`~frequensolve.imaging.Stage`,
regularization and checkpoints work unchanged. Each action (objective and
gradient, one curvature product, a diagonal) is one ``fwi_operator`` job over
all frequencies of the view:

.. code-block:: python

   wri = problem.wri(penalty=1)
   print(wri.balance([0.1, 1, 10]))   # PDE/data split per penalty
   lin = wri.linearize()
   lin.value, lin.gradient, lin.report   # report: pde, data, relative_data_residual
   lin.normal                            # scipy LinearOperator (one job per product)
   wri.calibration                       # scale, evaluations, seconds

   # data-fitting wavefields first, then closer to the wave equation
   stages = im.Stage.bands([[3, 4] * u.Hz, [3, 4] * u.Hz, [4, 5, 6] * u.Hz],
                           iterations=6, penalty=[0.1, 1, 10])
   result = im.FWI(wri, stages, optimizer=im.LBFGS(memory=5)).run()

``wri.state`` is ``problem.state``: after the run ``im.FWI(problem, ...)``
continues with ordinary FWI from the WRI model.

**Penalty.** ``penalty`` is the dimensionless weight of wave-equation
violations relative to the data misfit. ``penalty=1`` makes the two terms
equal at the starting model; larger penalties hold the reconstructed wavefields
closer to the wave equation, towards FWI, and smaller ones let them fit the
data, which makes the objective less prone to cycle skipping, so continuation
increases the penalty. ``Stage(penalty=...)`` changes it from that stage on
(``None`` keeps the previous stage's) and ``Stage.bands`` accepts one penalty or
one per band. ``penalty`` on a stage of an ordinary problem is rejected: model
penalties belong in ``regularization=``. ``wri.balance(penalties)`` evaluates
the objective for several penalties at the current model, one job per penalty
submitted together and no gradients, and returns a
:class:`~frequensolve.imaging.WRIBalance` (``penalties``, ``values``, ``pde``,
``data``, ``pde_fraction``, ``relative_data_residual``; its ``repr`` is a
table). ``relative_data_residual`` is :math:`\|P u - d\|/\|d\|` of the
reconstructed wavefields (weighted over frequencies): near zero the data are
fitted, at large penalties it is the FWI residual.

**Scale.** Sauce minimizes :math:`E + \lambda \tfrac12\|S^{-1}(Pu - d)\|^2`
with the data weight :math:`\lambda = \lambda^* / p`: the same wavefields, and
:math:`\lambda J`. The first evaluation calibrates :math:`\lambda^*` once per
problem: objective-only jobs over the frequencies of the problem
``problem.wri()`` was called on, at the current (starting) model, until the PDE
share of the objective is within 0.05 of one half. Each step is a secant on
the log odds of the PDE share against :math:`\log\lambda`, starting at
:math:`\lambda = 1` and approaching the crossing from large data weights,
where inexact inner solves do not dominate the PDE residual; a PDE share that
rises again towards small data weights raises an error that asks for a
tighter ``SolverConfig(tolerance=...)`` or an explicit scale. A small 2D
marine model needs five evaluations, each costing about one WRI gradient.
Every stage view shares the scale; it is
kept under ``<workdir>/wri/calibration.json`` (keyed by observations, misfit,
data scale, frequencies and starting model) and recorded in FWI checkpoints.
``wri.calibration`` reports its source (``"calibrated"``, ``"stored"``,
``"checkpoint"`` or ``"explicit"``), the number of evaluations, the seconds
they took and the sampled data weights with their PDE shares;
``problem.wri(penalty, scale=...)`` skips the calibration.

**Objective scale.** Every WRI job divides by the fixed divisor
:math:`\lambda \sum_f w_f E_f`, with :math:`E_f` the observed-data energy at
frequency :math:`f` in data-scale units and :math:`w_f` the frequency weights,
so ``value = pde + data`` is :math:`J` divided by :math:`\sum_f w_f E_f` and
does not change scale during line searches; at large penalties it tends to the
relative FWI misfit :math:`\sum_f w_f \|P u_0 - d\|^2 / (2 \sum_f w_f E_f)`.
The first action runs one job without solves for the observed energies of the
frequencies it has not seen; they are kept in the same calibration file.
``wri.normalization`` returns the divisor of a view. FWI checkpoints record
each stage's penalty, scale, frequencies, weights and energies;
``run(resume=True)`` reuses them and raises when the configured stage differs.

**Formulation and data scale.** ``formulation="centered"`` (default) subtracts
the PDE energy of the ordinary forward solution, so exact data give a zero
objective and gradient; ``"original"`` keeps the uncentered broken-test
residual energy, which retains the discretization floor. Both reconstruct the
same wavefield. ``data_scale="auto"`` weights each receiver component by one
solver unit; a positive number sets :math:`S` in the receivers' units, which a
calibrated scale absorbs. ``lin.report`` (a
:class:`~frequensolve.imaging.WRIReport`) carries the per-frequency values,
``reference_pde`` (centered) and the data scales Sauce applied.

**Curvature.** ``lin.normal`` is the reduced Gauss--Newton operator selected by
``problem.wri(..., curvature=...)``: ``"metric_frozen"`` (centered default, two extra
solves per source RHS; positive, includes the reference-wavefield response and
agrees with centered Gauss--Newton at exact data) or ``"exact_gn"`` (the full
centered residual normal, four extra solves). ``"fixed_wavefield"`` and
``"joint_schur"`` (original default) are the uncentered surrogates of
``formulation="original"``.
All modes freeze Gram and receiver weights. Products of one
``apply_normal_batch`` call run as concurrent jobs and are memoized per
linearization, so :class:`~frequensolve.imaging.GaussNewton`,
:class:`~frequensolve.imaging.NewtonCG` and ``scaling="curvature"`` use them
directly. ``lin.diagonal()`` (one job) is the fixed-wavefield Gauss--Newton
diagonal. It omits wavefield relaxation, so use it as a preconditioner, not as
the diagonal of ``lin.normal``. WRI has no data-space Jacobian:
``wri.jacobian()``, ``LSRTM`` and receiver-probe ``Diagonal`` preconditioners
are rejected; use Rademacher probes.

**Requirements.** ``problem.wri()`` checks the problem when it is created and
raises before any job runs, naming the setting to change:

- depth profiles authored in the simulation. Source, reflectivity, mesh and
  interface blocks and patches are rejected, and tensor controls are disabled.
- DPG (the simulation's default for frequency-domain jobs); 2.5-D is not
  supported;
- ``Misfit.l2()`` waveform terms with the default normalization, unit term
  weights and the identity receiver projection;
- residual hooks Sauce evaluates per receiver row (``component_scale``,
  ``frequency_weight``, ``offset_power``, ``offset_taper``, ``trace_mask``,
  ``trace_weight``, ``source_spectrum_correction``). Hooks that can differ
  between sources, and sparse receiver groups, need
  ``Acquisition(max_batch=1)``; hooks that couple receivers (whitening,
  wavenumber filters) are rejected;
- one physical sample per receiver row (no fiber gauge averaging or
  post-processed receivers);
- a solver whose capability catalog lists ``imaging.wri`` (and
  ``imaging.wri.curvature.<mode>`` for curvature actions). Catalogs without
  any ``imaging.wri`` entry predate these names and are not checked.

``wri.capabilities()`` returns the same report without raising.

Windowed WRI
~~~~~~~~~~~~

A problem with ``kernel_derivative`` (``residual="derivative"`` or
``"window"``) gives centered WRI of the windowed reference prediction against
equally windowed observations, keeping the base-frequency PDE-energy metric.
An identity window gives ordinary centered WRI. Degree ``n`` costs ``n+2``
solves for the objective or ``2*(n+1)`` with its gradient, per source batch. It
requires frequency- and material-independent receiver rows and one polynomial
window for all receivers. Windowed WRI has no curvature or diagonal action, so
use :class:`~frequensolve.imaging.LBFGS`.

Low-level WRI jobs
~~~~~~~~~~~~~~~~~~

:class:`~frequensolve.imaging.WRIProblem` submits
``FWIOperatorJob(action="wri", wri={...})`` with ``wri["penalty"]`` set to
Sauce's data weight :math:`\lambda`. Use the job directly for options
the view does not expose (``misfit`` carries the observed data, e.g.
``problem.misfit.to_fs(problem.observed_groups)``):

.. code-block:: python

   calibration = im.FWIOperatorJob(
       "wri_scale", simulation, frequencies, action="wri", misfit=misfit,
       wri={"penalty": 10.0, "normalization_only": True}, objective="scale.h5",
   )
   site.submit(calibration).wait()
   divisor = calibration.wri_normalization_divisor()
   job = im.FWIOperatorJob(
       "wri", simulation, frequencies, action="wri", misfit=misfit,
       wri={"penalty": 10.0, "objective_normalization": divisor},
       objective="objective.h5", covector="gradient.h5",
   )

The calibration job performs no assembly or solves. Keep its divisor for every
model update and line search; recalibrate when the observation selection,
weights, penalty or data scales change. Without ``objective_normalization``
each task divides by its own ``penalty * observed_energy``;
``job.objective_value()`` and the covector reduction then combine tasks with
``job.wri_reduction_weights()`` (a ratio of weighted sums over frequencies, not
a sum of ratios). ``"none"`` selects the unnormalized objective.

``direction="direction.h5"`` makes the job a curvature product
(``wri["curvature"]`` defaults to ``"metric_frozen"`` for centered and
``"joint_schur"`` for original WRI); ``wri["diagonal"]="diagonal.h5"`` adds the
fixed-wavefield diagonal to a gradient job, read with ``job.diagonal_file(task)``
in the gradient's normalization. Objective gradients accept
``gram_derivative="total"`` (fluid and solid domains); the default ``"frozen"``
omits the material dependence of the Gram metric, and curvature actions
require it. The job supports full-dimensional coupled acoustic-elastic DPG with
classic elasticity; the PDE objective includes the interface continuity
penalties.

Low-level jobs
--------------

Four job classes in :mod:`frequensolve.imaging.jobs` cover every Sauce
imaging workflow. The layers above submit them; use them directly when a
workflow needs an action the problem does not expose.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Job
     - Sauce workflow
     - Use
   * - :class:`~frequensolve.imaging.FWIOperatorJob`
     - ``fwi_operator`` (``calibrate``, ``linearize``, ``jvp``, ``vjp``,
       ``normal``, ``wri``, ``solve``)
     - One action over the shared control registry, including extension,
       reflectivity and WRI.
   * - :class:`~frequensolve.imaging.ControlGradientJob`
     - ``rtm`` / ``born`` / spectral ``lsrtm_gradient`` with ``control_sensitivities``
     - Native control VJP or Born JVP; ``gram_derivative="total"``
       opts into the total DPG gradient (Gram and trial-to-test terms) for
       verification.
   * - :class:`~frequensolve.imaging.ImageKernelJob`
     - ``rtm`` / ``born`` / ``lsrtm_gradient`` with ``Imaging.grid``
     - Cartesian image kernels; ``load_images()`` returns an ``ImageSet``.
   * - :class:`~frequensolve.imaging.SmoothJob`
     - ``smooth`` postprocess
     - Smooth an existing job's per-task parts or one explicit vector.

Input files resolve relative to the project root and outputs relative to the
job result directory; task-suffixed outputs follow Sauce's
``<stem>_<task><ext>`` rule. Site artifact catalogs classify imaging outputs
by role (``image``, ``gradient``, ``objective``, ``state``,
``objective_vector``, ``extension``); the readers in
:mod:`frequensolve.imaging` (``ControlVectorFile``, ``ControlStateFile``,
``ObjectiveReport``, ``ImageSet`` ...) open them.

Saved objective states and vectors are read in three formats: the current
solver's version 5 (one manifest and one canonical HDF5 file per task, each
dataset checked against its ``fs-block-sha256-1`` digest), solver 0.4.1's
canonical version 4 and the earlier distributed version 3. Operator calls write
each task's duals in the format of its saved state: version-5 duals carry no
rank partition and use the state's precision (single). Version-5 states carry
none either, so sites size derivative actions on them like other tasks
(Sauce rejects a state only when its realized mesh differs); a reused
background checkpoint still prefers the rank count that wrote it.
Keep states with the solver build that created them and regenerate the
linearization when changing builds. Low-level
``DataVector.write_objective_vector`` callers pass
``schema="fs-objective-vector-5"`` (and optionally ``dtype``) or ``-4`` for a
canonical saved state; the default preserves the distributed version-3
convention. Remote staging does not upload a saved state or objective vector
again when a completed run on the same SLURM site wrote it there; jobs read
that copy in place.

Sauce contract mapping
----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - API
     - Sauce keys
   * - ``ControlSpace`` blocks
     - material ``parameterized`` blocks, geometry ``control``,
       ``fwi_operator.reflectivity``; ``controls.active`` is the restricted
       block order
   * - ``problem.state``
     - ``controls.state`` (``fs-control-state-1``), ``controls.state_output``,
       ``controls.manifest``
   * - ``linearize`` / ``gradient``
     - ``action=linearize``, ``covector``, ``model_gradient``
   * - ``J @ dv``, ``J.H @ r``, ``H @ dv``
     - ``jvp`` / ``vjp`` / ``normal`` with ``direction``, ``objective_vector``,
       ``covector``
   * - ``FWIOperatorJob(action="calibrate")``
     - ``action=calibrate``, ``balance`` (``normalization.scale.kind=balance_artifact``)
   * - ``FWIOperatorJob(action="wri")``
     - ``action=wri``, ``wri.{penalty, data_scale, receiver_groups, curvature}``,
       ``model_direction`` / ``model_covector``
   * - ``Extension``
     - ``fwi_operator.extension.{fields, solver}``, ``extension.direction`` /
       ``covector`` / ``manifest``, ``action=solve``, ``model_gradient``,
       ``reduced_normal``
   * - ``Misfit``
     - ``Imaging.misfit.objective_terms[]``
   * - ``Smoothing``
     - ``control_sensitivities.Smoothing`` plus the ``smooth`` postprocess
       (``Imaging.Smoothing`` for image kernels)
   * - ``sensitivity_kernel``
     - ``Imaging.grid``, ``Imaging.images``
   * - bounds, stages, regularization, optimizers, checkpoints
     - FrequenSolve only

Solver support
--------------

Native control sensitivities are supported for standard full-dimensional
acoustic and primary isotropic elastic DPG formulations. Supported acoustic
controls include compatible ``Vp``, ``Sp``, ``K``, ``beta`` and ``rho``
parameter spaces; elastic controls use the isotropic velocity/slowness,
bulk/shear, p-modulus/shear, lambda/shear and density derivative paths.
Unsupported formulations and model-dependent terms are rejected explicitly
(``problem.capabilities()`` reports them up front) instead of silently
producing incomplete gradients. Model extension supports real or complex
frequencies and requires waveform comparisons and no active source or geometry
blocks; relaxed assembly is accepted as an approximation.

Spectral field storage
~~~~~~~~~~~~~~~~~~~~~~

Spectral FWI defaults to ``"field_storage": "auto"`` in ``kernel_derivative``.
After building and solving with the solver, Sauce estimates the entire retained
field hierarchy from the DOF layout and RHS batch size. It switches to disk if
that payload exceeds 80% of currently available memory, conservatively shared
among MPI ranks on the host. Set ``field_memory_fraction`` in [0,1] to adjust
headroom, or use explicit ``"memory"`` / ``"disk"`` overrides. Unknown memory
availability selects disk. This is a budget check, not a memory reservation.
Disk mode keeps
recurrence snapshots and forward trial fields in read-only, demand-paged local
scratch files without changing precision or adding PDE solves. Use local SSD
scratch with enough free capacity. The active solve and factors remain in memory,
and operating-system paging does not impose a strict RSS limit. Scratch fields
are automatically discarded and are separate from persistent checkpoints.

Tensor-point sensitivities
~~~~~~~~~~~~~~~~~~~~~~~~~~

``ControlGradientJob``'s default ``sensitivity_quadrature="auto"`` samples
tensor-hat volume sensitivities at control nodes without cell-volume weights
for RTM images with wavefield-only assembly. Every ``FWIOperatorJob`` action keeps native quadrature under ``auto``,
so FWI gradients are exact coefficient covectors of the discrete objective (the
transpose of the JVP, as optimizers, Taylor tests and regularization weights
require); pass ``sensitivity_quadrature="tensor_points"`` to sample FWI
pullbacks at the nodes. The gridded-image mapper supports curved elements and averages shared
samples. These are approximate nodal sensitivities, not integrated coefficient
covectors, expressed per physical km^D rather than solver-coordinate volume.
Tensor controls must be full-dimensional Cartesian grids sharing one
layout per material layer. Depth-only layers keep native quadrature; mixed
tensor/depth controls within a layer are rejected pending strip integration.

Their Euclidean dot product with a direction is not the JVP, so they fail a
transpose test against it; use explicit ``"wavefield"`` for discrete
coefficient derivatives of RTM images. Forward
assembly and face terms are unchanged. Smoothing generated tensor sensitivities
uses nodal input; explicit input vectors retain their configured input role.

Material-aware volume assembly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With meshed material properties, frequency-domain seismic jobs use
material intersections by default for Gauss quadrature with automatic
or CPU assembly. The solver integrates over the parts of each wave
element that fall inside individual material cells. This also applies
to meshed model extensions. Uncut elements keep the original rule.
More cuts can increase assembly time. The linear solve can still run
on a GPU when assembly runs on the CPU.

Transient jobs, explicitly selected GPU assembly, Ainsworth quadrature,
explicit tensor-point sampling and models without meshed properties
keep their existing integration rules. Face quadrature and the sampling
grid of a Cartesian extended image are independent of this choice.

Use ``fs.Discretization(material_quadrature="wavefield")`` to reproduce
the earlier volume rule. To estimate integration error, keep the
control mesh fixed and compare gradients as you refine the wave mesh.
Total DPG Gram derivatives still require ``gram_derivative="total"``
on supported jobs.


Native material mass metric
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``im.NativeMass()`` supplies ``gamma*M^{-1}`` as the inverse metric for L-BFGS
or Newton-CG, using the consistent mass matrix on the native material geometry
and constrained basis. The objective still returns raw coefficient derivatives;
line searches and secant products retain their coefficient-space pairings.
By default, ``gamma`` is calibrated once per stage from a directional
Gauss-Newton-plus-regularization curvature. ``curvature_scale=False`` uses one.
With ``approximation="diagonal"``, assemble ``D=diag(M)`` over native material
elements, including constrained-basis contributions. Cache this positive array
by native basis identity and coefficient layout across frequency stages; apply
``gamma*g/D`` without native calls or iterative solves. A changed basis/geometry
identity triggers reassembly. This Jacobi approximation is not row-sum lumping.
The bound object's ``riesz`` method returns the unscaled L2 gradient in consistent
mode and its diagonal approximation otherwise; ``mass`` always applies ``M``. Completely active material blocks are
required; partial support masks and non-material controls are rejected.
A solver supporting native ``mass`` and ``mass_inverse`` callbacks is required
for consistent mode; diagonal mode requires ``mass_diagonal``.

Material-defined residual weighting
-----------------------------------

``Preprocess.material_weighting`` evaluates material expressions at receivers
and applies the factor W inside the residual norm, including W's Hermitian
transpose during reverse propagation:

.. code-block:: python

   acoustic = fs.physics.acoustic()
   elastic = fs.physics.elastic()
   rho_water = acoustic.materials.rho.on(domain="water")
   Sp_solid = 1 / elastic.materials.vp.on(domain="solid")
   weight = Preprocess.material_weighting(
       {1: 1 / rho_water, (2, 3): Sp_solid},
       units={1: "m^2/s^2", (2, 3): "1"},
   )
   misfit = Misfit(preprocess=[weight])

This example assumes pressure followed by two velocity components. Material
selectors choose the coefficient's side independently of the measured fields,
allowing fluid pressure and solid velocity in one interface device.
The example assumes ``Vp`` is an active authored property. If pressure slowness
``Sp`` is authored directly, use ``elastic.materials.Sp.on(domain="solid")``
instead; references do not implicitly convert material parameterizations.
Component IDs are one-based; a tuple selects a coupled tensor block. Explicit
``units`` describe the transformed traces, including the original field units.
Tensor blocks act on physical symmetric-tensor components in solver tensor
order. Blocks cannot overlap. The default ``mode="frozen"`` fixes W within a
job, including its trial evaluations, without differentiating the weights.
New jobs resample W. Use ``mode="pinned", state_file="weights.h5"`` to retain
one reference factor across jobs. ``mode="live"`` differentiates unselected
material weights; independently selected coefficients currently reject this
mode. Frequency-independent factors apply to both traces and their
spectral derivatives. Dispersive constitutive weights are rejected. Passing
compliance as W produces the metric W^H W, rather than a compliance energy
metric; those are different objectives.

Gaussian priors and posterior uncertainty
-----------------------------------------

Declare the noise and prior in the fitted objective, then request uncertainty
on the workflow:

.. code-block:: python

   problem = im.ImagingProblem(
       simulation, controls=controls, observed=observed,
       frequencies=frequencies, site=site,
       misfit=im.Misfit.l2(noise_std=data_noise),
   )
   prior = im.GaussianPrior(
       reference=problem.state,
       std={"vp": 150 * u.m / u.s, "vs": 80 * u.m / u.s},
   )
   result = im.FWI(
       problem, stages,
       optimizer=im.LBFGS(),
       regularization=prior,
       uncertainty=im.BFGSUncertainty(stages="all"),
   ).run()

   result.uncertainty.std("vp", grid=grid).plot()
   stage_uncertainty = result.stages[0].uncertainty
   covariance_direction = result.uncertainty.covariance @ direction
   result.save("inversion")
   restored = im.FWIResult.load("inversion", problem=result.problem)

``noise_std`` supplies explicit waveform L2 noise scales, with summed residual
energy. It cannot be combined with separate normalization or weighting options.
The prior contributes its value, gradient and curvature to inversion. Quantities
in ``std`` are converted to each material property's units; a scalar, array or
mapping by block name is accepted.

``BFGSUncertainty()`` saves the final stage by default; ``stages="all"`` also
saves earlier stages in their own control bases. FrequenSolve automatically
whitens by the prior, freezes the starting inverse diagonal and retains the
complete accepted BFGS history for each selected stage. The prior participates
in every objective evaluation. Sauce constructs the inverse-curvature
approximation using an exact compact factorization of the signed correction
to that diagonal. Its
rank is at most twice the number of accepted curvature pairs, plus any retained
stage seed directions. ``rank=20``, for example, retains at most twenty modes
with the largest absolute eigenvalues.
This is an approximation to posterior covariance inferred from the fitted
objective and its optimization history.

``std`` and ``variance`` return labelled xarray fields with physical units and
support masks. Passing ``grid`` computes the variance of the interpolated field
as ``diag(T C T.T)`` in Sauce, preserving correlations between coefficients.
Interpolating coefficient standard deviations would give a different result.
Cells outside the material and cells depending on frozen coefficients are
masked. Without ``grid``, meshed fields are indexed by coefficient. The
``covariance`` operator acts on the active coefficient space; saved results
retain its factors, support, units and mesh basis. Saving hard-links the
immutable factor and mesh files instead of copying them (it copies only where
the filesystem cannot link) and writes the point and support masks to
``uncertainty.h5``; ``uncertainty.json`` holds only the layout. Loading with a matching
``problem`` enables native grid projection and mesh sampling. Loading with
``space=...`` alone supports coefficient marginals and covariance actions from
the saved factors in memory.

Priors across mesh refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Meshed controls commonly refine at frequency-stage transitions. The default
A ``GaussianPrior`` accepts a labelled standard deviation per block.
The SDK converts compatible units and matches coordinates on the reference
basis before broadcasting. For example, scales of 100 m/s and 0.1 km/s give
the same velocity penalty. A scalar still applies across the block.

``GaussianPrior(mesh_measure="volume")`` uses positive lumped material-volume
weights, normalized by the complete material volume. For coefficient values
``m_i``, transferred reference values ``mu_i``, physical scales ``sigma_i`` and
normalized weights ``w_i``, its penalty is:

.. math::

   R(m) = \frac{1}{2}\sum_i w_i
          \left(\frac{m_i-\mu_i}{\sigma_i}\right)^2,
   \qquad \sum_i w_i = 1.

Here ``std`` specifies the scale of a physical field perturbation. The
corresponding independent nodal prior standard deviation is
``sigma_i / sqrt(w_i)``. A constant perturbation with constant physical scale
has the same penalty after refinement; simply assigning the same independent
nodal variance to every refined coefficient would increase the prior strength.
``mesh_measure="coefficients"`` explicitly selects that resolution-dependent
independent nodal convention instead.

At every stage Sauce lifts both the reference mean and the physical scale field
from the original reference mesh through the native constrained material basis,
then recomputes the target mesh's volume weights. Keep ``reference=problem.state``
from the original problem when refining with ``Stage(controls=...)``. Each stage
has a newly discretized prior and a fresh BFGS history. Earlier posterior factors
remain tied to their original mesh; they are not propagated as the next stage's
prior. This defines refinement of a regularization model, rather than a
mesh-independent stochastic field process.

These statistical operations currently require real material controls with the
identity transform and linear root geometry. Curved roots and mesh extensions
are rejected until their bound physical geometry can be integrated. Uncertainty
requires waveform L2 with declared noise, L-BFGS and a Gaussian prior; custom
workflow scaling, patch workflows and active bounds at the returned point are
rejected.

Native postprocessing runs Sauce's ``--curvature`` operations on CPUs. BFGS,
prior, covariance, transfer and Rickett operations are distributed over
contiguous coefficient rows; mesh transfer and sampling always run on one rank
with the whole thread budget. ``LocalSite`` launches ``curvature_ranks`` MPI
ranks (default one) that share its worker thread budget, disables Open MPI's
default one-core rank binding and honors explicit thread environment overrides.
SLURM sites run each operation on compute nodes: inside a persistent session
(``site.session(...)``), or as a batch job sized by ``curvature_run_config`` (default
``run_config``; one rank per socket unless ``ranks_per_node`` is set, one node
for mesh operations). Every rank gets its own cores (``srun --cpus-per-task``,
TACC ``task_affinity`` or Open MPI ``slot:PE`` mapping) with
``OMP_PLACES=cores`` and ``OMP_PROC_BIND=close`` unless the site environment
sets them; ranks from other ``mpirun`` launchers stay unbound. They mirror the
local curvature directory under ``<scratch_dir or work_dir>/curvature/``,
upload a history, mesh or factor file only when no same-size remote copy
exists, read remotely computed factors in place and fetch only each result and
solver log. Staged remote files are kept for reuse and count against the
remote quota until ``site.remove_curvature_files(workdir)`` deletes the mirror
of one local curvature directory (``<backend workdir>/curvature`` for
``problem.backend.curvature()``). Without ``workdir`` it considers every
mirror: ``older_than=timedelta(days=7)`` removes mirrors unused for a week and
``max_bytes=...`` then removes the least recently used ones until the rest fit
the budget; with neither, all are removed. A later operation re-uploads what it
needs.
``problem.backend.curvature(nodes=2, ranks_per_node=4)`` (or ``ranks=4``
locally) overrides resources for explicitly requested operations. The
configured solver runs as is; ``FS_seismic`` routes each request to its
backend, using the property-space ``dimension`` sent with mesh operations.
Cloud sites reject curvature before any wave solve. Each rank reads only its
own rows, but the SDK still writes complete coefficient arrays to the staged
HDF5 files, and every new BFGS history is transferred in full.

Curvature across frequency stages
---------------------------------

The default ``CurvatureTransfer.reset()`` starts each stage with its freshly
estimated diagonal metric. To reuse directions learned at lower frequencies
while measuring their curvature against the new stage's objective, request:

.. code-block:: python

   result = im.FWI(
       problem, stages,
       regularization=prior,
       curvature=im.CurvatureTransfer.refresh(rank=20),
       uncertainty=im.BFGSUncertainty(stages="all"),
   ).run()

``Stage(curvature=...)`` overrides the workflow policy for that stage. For
example, ``im.CurvatureTransfer.reset()`` deliberately discards inherited
directions at a selected transition. The first stage has no preceding curvature
and starts from its own diagonal baseline.

At a transition, Sauce compresses the previous stage's inverse-curvature
correction and FrequenSolve selects at most ``rank`` directions. Meshed material
directions are transferred through the native constrained basis in physical
coefficient units. Target basis and metric identities are checked; source
properties, geometry controls and nonlinear coefficient transforms are rejected.
Gradient differences are never interpolated across objectives. New accepted
secants belong exclusively to the new stage.

With ``refresh``, Sauce orthonormalizes the transferred directions in the target
baseline metric and removes dependent or small directions according to
``basis_tolerance`` (default ``1e-4``). FrequenSolve evaluates the target data
normal plus prior curvature on each retained direction at the accepted stage
starting model. Sauce forms and inverts the resulting small reduced Hessian to
construct the seed. Images of the iteratively solved normal are symmetric only
to the solver tolerance, so Sauce symmetrizes that Hessian and rejects a
relative asymmetry above ``symmetry_tolerance`` (default ``1e-2``; set it with
``CurvatureTransfer.refresh(symmetry_tolerance=...)``), as from an
inconsistent JVP/VJP pair. The stage's ``metrics["curvature_transfer"]`` and
uncertainty provenance record the measured ``hessian_asymmetry``.
This adds one target normal action per retained direction;
it does not assemble a full Hessian. New fine-scale directions absent from the
transferred subspace use the freshly estimated target diagonal baseline.
The inverse approximation retains that baseline in the metric-orthogonal
complement, where curvature has not been measured by the refresh.
Coupling between the retained subspace and its complement is omitted from the
seed; subsequent stage-local BFGS updates can learn it.

``im.CurvatureTransfer.warm_start(rank=20)`` transfers the old correction
relative to its own diagonal baseline, without new normal actions. For a source
inverse ``B_s^(1/2) (I + W diag(e) W^T) B_s^(1/2)``, the whitened modes ``W`` are
lifted and re-colored with the target baseline ``B_t``, so a baseline that
``scaling="curvature"``, a probed ``Diagonal`` or the stage scale below
re-estimates carries the correction with it instead of mis-scaling it. Where a
block's basis changes, its lifted whitened modes keep their source norm, so
interpolation onto more coefficients does not amplify the correction. Sauce
damps the result only if it is not positive, with one factor that keeps the
initial inverse at least one percent of its baseline in every direction.
This can accelerate optimization,
but its inherited curvature belongs to the old objective. When inherited
directions exist, warm-start stages cannot publish posterior uncertainty; use
``refresh`` before requesting uncertainty on such a stage. Saved refreshed
uncertainty records its seed provenance and target objective. Rank truncation
and the retained baseline complement remain approximations even after refresh;
refinement alone supplies no new fine-scale measurements.

Transfer currently supports full-domain L-BFGS on real material controls with
the identity transform and a fixed positive diagonal baseline. General operator
metrics and patch workflows are rejected. Meshed transfer has the same linear
root and shared initial-geometry requirements as Gaussian-prior lifting.
Directions use constrained nodal interpolation, even when model-state transfer
uses a smoothed L2 projection. These are distinct transfer operators.
Optimization bounds are supported; publishing uncertainty still requires an
interior final point. Transfer-only runs retain the optimizer's
configured limited-memory secants; uncertainty runs retain the complete stage
history. Neither policy carries old secant pairs into the new objective.
The objective must be smooth: ``FWI`` rejects TV and TGV terms, including native
smoothing configurations of those kinds, before any solve. Native Tikhonov, the
default ``problem.smoothing`` kind, is identified by its configuration, weight,
reference and frozen stage context; a custom term needs an ``identity`` on its
declaration or on its bound term.

Every stage of a transfer run, including the first and ``reset`` stages, freezes
its initial inverse so that its history remains an exact compact operator for
the next transition. Plain L-BFGS instead rescales its initial inverse at every
iteration by the scalar gamma ``s^T y / y^T y``. A frozen, unscaled baseline is
off by the ratio of the actual curvature to one: with a Gaussian prior standard
deviation of 0.01, two five-iteration stages took 112 objective evaluations
instead of 38. Without an explicit ``preconditioner``, each stage therefore
measures ``gamma0 = g^T B g / (B g)^T H (B g)`` at its starting model, using one
Hessian action (data normal plus regularization curvature) on the
bound-projected, baseline-preconditioned gradient, and freezes ``gamma0 B``
before forming a seed. The first step is then exact on the local quadratic
model; the run above takes 12 evaluations. This costs one normal action per
stage and is recorded as ``initial_scale`` in
``StageResult.metrics["curvature_transfer"]``. An explicit ``Identity`` or
fixed ``Diagonal`` preconditioner is used unscaled, as in runs without
transfer, and uncertainty stages keep the prior covariance as their baseline.

Each stage ends with at most one Sauce factorization of its history, run only
when the next stage transfers curvature from it or the stage publishes
uncertainty; both then share the factors, computed at the larger of the
uncertainty rank and the transfer rank. Nothing is factorized after the final
stage unless it publishes uncertainty.

Checkpoints retain the seed factors, identities, provenance, scaling and current
stage's optimizer pairs. Resuming in the middle of a stage restores the same
initial operator; resuming at a completed stage boundary preserves the compressed
directions needed by the next stage. A stage interrupted during its
factorization is finished before the next stage starts, so the next stage
never seeds from older factors. Changing a saved seed or its configured
policy is rejected rather than silently rebuilding a different trajectory.
Checkpoint admission also verifies the penalty, scaling and diagonal-metric
declarations before skipping a completed stage. Older curvature or uncertainty
checkpoints without these declarations require a fresh run.

Reference illumination
----------------------

For Rickett reference illumination, declare a reference image on the same
regular lattice as the linearization and use physical smoothing distances:

.. code-block:: python

   illumination = im.ReferenceIllumination(
       reference=reference_image,
       smoothing={"x": 200 * u.m, "z": 100 * u.m},
       relative_damping=0.01,
   )
   image = im.rtm(problem, illumination=illumination)

   calibration = problem.linearize().illumination(illumination)
   weights = calibration.weights
   corrected = calibration.apply(raw_image)

Calibration applies the frozen data normal to the joint reference vector once,
including coupling between material blocks. Sauce computes depth envelopes,
smooths the remigrated envelope and forms the reference-to-remigration envelope
ratio. ``calibration.apply`` reuses the reference modeling and remigration for
subsequent raw images. It returns the same typed control-vector representation
as ordinary RTM.

``relative_damping=0.01`` adds one percent of each block's maximum smoothed
remigrated envelope to its denominator. The default ``padding="reflect"``
reflects one full depth extent at each end before the analytic-signal FFT,
reducing periodic boundary contamination; an integer selects the number of
reflected depth samples and zero selects the unpadded periodic transform.
Smoothing uses box half-widths and normalized truncated windows at grid edges.
The high-level illumination API currently requires complete regular lattice
material blocks with a depth axis named ``z``, ``depth`` or ``s``. Meshed-control
illumination needs an explicit regular sampling grid and is not yet supported.

Low-level backend operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``BFGSHistory`` and ``NativeCurvature`` remain available for explicit history
archives and backend actions. ``BFGSHistory`` rejects truncated histories,
optimizer resets and mixed stages. ``NativeCurvature`` invokes Sauce's
``--curvature`` operation for inverse actions, covariance factors and
projections, Gaussian penalties, mesh transfer and Rickett weighting.
``problem.backend.curvature(**resources)`` returns one bound to the problem's
site; any other ``runner(request_path)`` may stage and execute requests itself,
returning once the request's output is available locally. Factor construction,
mesh transfer and grid projection remain in Sauce; coefficient covariance
actions reuse its cached factors in memory.

A result is published only when Sauce reports, for every dataset it read, the
``fs-block-sha256-1`` digest that FrequenSolve computed from the staged arrays;
each history's digests are computed once, in parallel. Reusable factors record
the digest of every dataset Sauce wrote. Later covariance requests must report
matching digests for the factors they read, and FrequenSolve checks factor
arrays in memory as it loads them, so no file is rehashed.
``CurvatureResult.verify()`` rechecks a factor file explicitly.

An operation on a ``BFGSHistory`` stages it as
``<workdir>/histories/<digest>.h5`` (one controls-by-pairs block, linked from the
request) and deletes the file as soon as the operation finishes, whether or
not it succeeds; no result references it. To run several operations on one
history without rewriting it, wrap them in ``with native.retain(history):``.
Remote SLURM mirrors keep their copy until ``site.remove_curvature_files()``, so
restaging a history there uploads nothing. Each operation directory keeps its
``result.h5``; the staged ``input.h5`` (directions or images, up to
rank-by-controls) is deleted once the result is verified, unless the result has
an HDF5 external link into it: warm-start factors link their unchanged
``/modes``, so that input stays with them. A failed operation keeps its input.

The archive's fixed baseline and prior scaling must describe the actual fitted
objective and coefficient chart. Ordinary L-BFGS may update its baseline by a
scalar gamma; an independently constructed fixed-baseline history does not
reproduce that changing optimizer operator. The high-level uncertainty workflow
freezes its baseline to keep this contract consistent. Existing solver builds
without these operations must be updated before using the API.

Fixed waveform-derivative objectives
------------------------------------

``SpectralObjective`` composes native spectral states and model adjoints with
standard ``FWI`` stages, regularization and checkpoints. For one frequency per
stage, ordinary waveform derivative residuals through order two can be balanced
with fixed scales::

    jets = im.SpectralJetLinearization.from_problem(raw_problem, order=2)
    scales = np.sqrt(np.mean(np.abs(jets.observed)**2, axis=0))
    definition = im.SpectralAttribute(
        "waveform_jet", order_scales=scales,
        loss="student_t", loss_scale=0.5,
    )
    objective = im.SpectralObjective(
        raw_problem, definition, order=2, feature_weights=[1, 1, 1],
    )
    result = im.FWI(objective, [im.Stage(frequencies=(2-0.5j,), iterations=5)]).run()

The raw problem uses unit-weight, unprocessed waveform L2 inputs and matching
frozen-source observed derivatives. The algebra uses time moments
``M_k = U_f^(k) / (-2*pi*i)^k``; the supplied scales have these same units.
Scaling each moment by its fixed observed RMS is equivalent to scaling each raw
Fourier derivative by its corresponding RMS. No predicted amplitude is divided
out. ``feature_weights`` multiply the loss outside its robust penalty; keep both
scales and weights fixed throughout a stage. Source/receiver reliability and
synthetic arrays are not implicitly applied.


Experimental AWI and HV objectives
----------------------------------

``problem.awi(im.AWI(...))`` fits a real finite-duration matching filter per
physical trace across a frequency band. Supply increasing frequencies on one
Laplace line, positive quadrature weights, explicit ``filter_lags`` in seconds,
``relative_floor`` and ``minimum_filter_energy``. Identity-centered regularization
makes matching data an exact zero. ``loss=im.Loss.student_t(nu=2, c2=0.25)`` applies
a robust loss to the filter RMS lag (seconds), including its exact pullback.
The squared scale ``c2`` therefore has units of seconds squared. Huber and
Tukey ``delta`` use seconds. AWI accepts compatible Pint quantities and
xarray scalars for these scales. For example, ``25 * u.ms**2`` gives the
same Student-t scale as ``0.005**2``. The legacy
``formulation="spectral_moment"`` is retained for reproduction only; it has
identity bias and spectral-notch sensitivity and does not support robust losses.

Bare frequency and lag arrays use Hz and seconds. Pint quantities and xarray
unit attributes can specify other compatible units. Labelled quadrature weights
are matched by frequency and Laplace damping. Supply an unlabelled vector in
band order. A rounded float32 band uses the corresponding solver frequencies
when each bin matches unambiguously. A unique central lag within floating-point
roundoff of zero is treated as the zero tap, with a cap of 0.1% of the local
lag spacing.

AWI sizes trace batches from the frequency and lag counts to limit temporary
matrix storage. Each trace uses the full requested lag support, and the trace
weights retain their global normalization across batches.

Optional ``regularization="gain_invariant"`` leaves zero-lag gain unpenalized
and scales the other tap penalties with predicted power, including its derivative.
``filter_kind="complex"`` fits analytic-signal filters and can absorb a constant
phase rotation without treating it as a delay. These options change the objective;
they do not guarantee a convex delay basin for arbitrary bands and lag supports.
Use enough independent spectral information to constrain the requested filter.

For shared local fits, pass ``synthetic_array=im.SyntheticArray.gaussian(sigma=...)``
and unit-bearing output-receiver ``coordinates`` to ``problem.awi``. Multiple
receiver groups require a coordinate table keyed by group name. Arrays pool
powers and cross-products, fit one filter per array center, and scatter exact
covectors to all contributing samples. They never mix shots or components.
``trace_weights`` weight array centers; they do not mask individual contributors.

AWI uses shared receiver checkpoints and bandwise gradient aggregation, with
one forward and one adjoint solve per frequency/source for finite filters.
It supports acoustic, elastic and coupled physical shots, multiple dense receiver
groups and frozen
meshed controls. No encoded shots, receiver preprocessing or source controls
are supported. Band weights belong in ``quadrature_weights``, not ordinary
FWI frequency weights. Use L-BFGS; no AWI curvature is implemented. Native mass
metrics and model regularization use the retained covector job. The ordinary
base problem's loss is not inherited.

``problem.hv(im.HV(scale=pressure_scale))`` uses native receiver-line transport
geometry. It requires a solver built with ``FS_ENABLE_HV=1``, Cartesian 2D
acoustic, elastic or coupled modeling, one MPI rank, physical shots, dense uniform
straight scalar receiver lines and material controls. Coupled hydrophone data
produce elastic solid-property gradients through the shared wave adjoint. Choose the fixed amplitude scale in pressure units.
Real and imaginary signals have independent auxiliary solves, with convergence
required before accepting the material gradient. L-BFGS and ``NewtonCG`` are
supported. The HV normal operator linearizes the coupled signal path and
deformation, eliminates their auxiliary increments, and pulls the reduced
receiver curvature through the wave Jacobian. It omits residual-weighted
second derivatives, as required for Gauss–Newton. Auxiliary factorizations
are reused across normal applications. ``hv.linearize(curvature=True)`` eagerly
retains these matrices; otherwise the first normal application prepares them
with another HV evaluation. First-order evaluations have no export overhead.
The current auxiliary curvature factors use FP32 sparse LU with relative
residual tolerance ``1e-4``. Its quadratic auxiliary energy does not inherit Student-t, synthetic
arrays or other preprocessing from the base problem. Value requests currently
also compute a gradient. Both objective views can be passed to ``im.FWI`` with
model regularization; their supported scope is experimental.

Attribute-space HV research is available separately through
``frequensolve.imaging.hv_attributes.HVAttributeProblem`` and ``HVAttribute``.
It composes saved first-order spectral jets with Gaussian-array traveltime,
compressed traveltime, normalized phase, or a normalized two-jet Hermitian
feature (``projective_jet``). The latter cancels common complex gain but retains
spectral amplitude-slope information. Phase and projective channels share one
receiver deformation. This prototype uses an independent Q1 auxiliary solver;
its spatial and path meshes require convergence checks and it does not expose
native HV curvature. It currently requires one frequency, physical shots,
unprocessed spectral observations and uniform straight receiver lines.
``floor_kind="local"`` stabilizes with observed array power; the default group
floor can bias weak damped traces toward zero traveltime. Stabilization and
relative amplitudes within an array limit exact gain invariance. Gradients use
the standard native spectral pullbacks and retain material-control field and
regularization access. This research API is not a replacement for ``problem.hv``.

Weighted objectives
-------------------

Compose existing problem views with ``im.WeightedObjective``. Each component
keeps its own misfit and observed data while sharing the model, control basis,
current point, and frequencies::

   objective = im.WeightedObjective([pressure_problem, velocity_problem],
                                    weights=[1.0, 0.25])
   value = objective.value()
   gradient = objective.gradient()

Weights multiply objective values, gradients, and receiver diagonals. They must
be finite and nonnegative, with at least one positive weight. Restrict each
component's misfit before composing it. This interface currently supports
first-order FWI; Jacobian and normal-operator workflows are unsupported. FWI
applies native regularization once outside the weighted data-objective sum.

Fixed-baseline time-lapse FWI
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a matched baseline and monitor, use a shared data layout for the
observed baseline, observed monitor and predicted baseline. Each
``SurveyVintage`` holds a snapshot of a complex ``DataVector``, a stable
acquisition identifier and physical units. Check source signatures,
coordinates, encoding, component orientation, calibration, complex
convention and row order before assigning the same identifier. A matching
array shape alone cannot establish that two surveys are comparable.

Use a fixed source and receiver array, unweighted waveform L2 and
``sensitivity_quadrature="wavefield"`` on the ``ImagingProblem``. With
DPG, ``gram_derivative="total"`` includes the derivative of the Gram
matrix in supported actions. The defaults for existing problems remain
``"auto"`` and ``"frozen"`` respectively. These settings are part of the
problem identity and persist on restricted views.

.. code-block:: python

   problem = im.ImagingProblem(
       simulation, controls=controls, site=site,
       observed=im.ObservedData(None, frequencies=frequencies),
       misfit=im.Misfit.l2(), sensitivity_quadrature="wavefield",
       gram_derivative="total",
   )
   initial = problem.linearize(gradient=False)
   key = im.SurveyVintage.inline_acquisition_id(simulation)
   reference = im.SurveyVintage(initial.simulated(), key, "Pa")
   # baseline and monitor are independently validated SurveyVintage objects.
   objective = im.DoubleDifference(baseline, monitor, reference, weights=weights)
   step = problem.linearize(trial, gradient=False)
   value, covector = objective.value_and_gradient(step)

The residual is the predicted change minus the observed change. A scalar
or one nonnegative multiplier per complex row weights the residual before
squaring. For independent errors use inverse standard deviations of the
**difference**. A zero multiplier excludes a row. The modeled-data adjoint
applies the transpose to the twice-weighted residual. Regularization on
the model change belongs in the outer optimizer. Use
``objective.effective_target()`` for the equivalent absolute target with
the same weighting.

For multiple acquisitions, call ``native_survey`` on each double difference.
Use a fresh trace store per acquisition. Define the property expressions in
each simulation using the same ``MaterialField`` objects wherever a physical
unknown is shared. The joint problem selects the fields used by each survey
and accumulates their derivatives on the shared control space.

.. code-block:: python

   wave = wave_difference.native_survey(
       wave_sim, site=site, store=run_dir / "wave.h5"
   )
   em = em_difference.native_survey(
       em_sim, site=site, store=run_dir / "electric.h5"
   )
   # Each control below is a mesh specification from a MaterialField.
   controls = im.ControlSpace(shared_control, wave_only_control)
   joint = (wave + em_weight * em).with_controls(controls)
   point = joint.linearize()
   products = point.apply_normal_batch(directions, cache=False)

Here ``em_weight`` scales the EM objective and its derivatives. It enters the
loss once. The row weights on a double difference enter before squaring.
Use bounded batches of directions and disable caching for probes that will
only be evaluated once. A direction supported only on the wave-specific
control skips the EM normal solve.

Keep the predicted baseline fixed throughout an inversion. A changed
acquisition requires registration or another forward operator. External
geometry stores need explicit content validation. A joint likelihood across
several differences that share a noisy baseline also needs a covariance
model for that shared error.

Comparing parameter sensitivity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a frozen data normal in a consistent physical scaling. For example, if
the operator acts on two real, equally sized log-property blocks with the
same active nodes, compare their response to shared spatial probes::

   sketch = im.MultiparameterSketch(
       normal, ["log_vp", "log_rho"], probes=4, batch_size=2, seed=42
   )
   print(sketch.correlations, sketch.independent_energy)
   preconditioner = sketch.inverse(1.0, mode="coupled")

Supply an orthonormal basis to select specific spatial scales. A smooth
basis can come from TensorGridMetric.smooth_basis on a tensor grid.
The projection measures the selected directions only. A low same-mode
correlation can coexist with ambiguity across shifted spatial modes.
The inverse uses a low-rank approximation and the supplied positive
damping. Include a prior explicitly when interpreting curvature as
posterior precision. The memory limit on the sketch excludes the native
solver and external linear algebra workspaces.

Common wave meshes
------------------

Adaptive mesh changes between nearby material states can dominate a small
waveform difference. Freeze the native full-domain hierarchy at each physical
frequency for a stage of the inversion. Capture on a representative model
that demands adequate resolution across the expected trial range.

.. code-block:: python

   from frequensolve import imaging as im

   band = im.WaveMeshBand.capture(problem, directory, reference=reference)
   baseline = band.linearize(zero, gradient=False).simulated()
   lin = band.linearize(trial, gradient=True)
   change = lin.simulated() - baseline
   products = lin.apply_normal_batch(directions)
   reopened = im.WaveMeshBand.open(problem, directory, identity=band.identity)

Use a fresh directory and keep the returned digest in an independent
checkpoint. Replay verifies the inputs, native mesh artifacts, survey and
frequency order. It supports real grid and profile material controls.
The views share the parent's site and backend. Keep that site open.
The implementation submits individual frequency jobs sequentially to
bound concurrency. Each can still use the site's distributed solver.

A linearization retains its objective when you subtract traces in Python.
For a matched pair of :class:`~frequensolve.imaging.SurveyVintage` objects,
recompute the predicted baseline and bind a fresh native target before
taking gradients.

.. code-block:: python

   fitted, reference = band.double_difference(
       baseline_survey, monitor_survey, baseline_controls=zero,
       store=directory / "effective.h5", weights=inverse_noise,
   )
   lin = fitted.linearize(trial, gradient=True)
   change = lin.simulated() - reference.predicted_baseline.data
   products = lin.apply_normal_batch(directions)

Pass a new store path accessible to the site. Start with wavefield
sensitivity quadrature and the total Gram derivative. Use a single dense
receiver group with matching Fourier/Laplace pairs and the same inline
acquisition for both surveys. The residual multipliers replace the previous
weights and must be identical across frequencies in each block. Zero-weight
rows are redacted from the target. The trace conversion checks rounding
against the measured change separately for each pair. The new views use
separate objective cache keys. The band digest
identifies the capture only, so preserve the data inputs separately and
rebind the target after reopening the capture.

For continuation, supply observed samples at each complex frequency,
including the negative imaginary shift in Hz. Obtain these from the
original time traces or a forward calculation at the requested shift.
Relabeling an undamped spectrum would change the objective. For a band
containing the three pairs below, select independent views as follows.

.. code-block:: python

   stages = im.Stage.frequency_laplace_bands([{
       "name": "window", "frequencies_hz": [10., 15.],
       "laplace_damping_hz": [0.5, 0., 0.], "frequency_counts": [1, 1, 2],
   }], iterations=[2, 2, 4])
   views = [fitted.restrict(s.frequencies) for s in stages]

Selection requires exact frequency pairs. Optional ``weights`` replace the
per-frequency objective multipliers on a view, scaling its value, gradient
and normal together. They leave the physical modeled traces unchanged.
Use separate matched bands when trace noise scales differ between windows.
Transfer only accepted controls across windows and recompute the loss,
gradient and curvature for each new objective.

Apply model regularization once outside the frequency sum. Use a new
stage when acquisition, control support or resolution requirements change.
Replay checks consistency. Check discretization error separately.
