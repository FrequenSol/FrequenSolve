Mesh Generation and Adaptivity
==============================

Meshes can be supplied from a file or generated from model geometry. For layered
models, generated meshes are recommended because the solver can preserve
geometry and adapt relative to surfaces, sources, receivers, and material
properties.

Related tutorials:

- :download:`Adaptive meshing <../../../tutorials/04_meshing/01_adaptive_meshing.ipynb>`
  for coarse starting meshes, wavelength-adapted refinement, and adaptivity fields.
- :download:`Coastal wedge <../../../tutorials/04_meshing/02_coastal_wedge.ipynb>`
  for meshing a thinning water layer over a dipping seabed.
- :download:`Gradings <../../../tutorials/04_meshing/03_gradings.ipynb>`
  for source, receiver, and surface refinement controls.

Generators and Supplied Meshes
------------------------------

Generated meshes use a ``BaseMeshGenerator`` subclass wrapped by
``MeshManager`` when added to a simulation:

.. code-block:: python

   sim += model.hex_mesh_generator([8, 4])
   sim.mesh.set_adapt(elems_per_wave=2.0, order=4)

``[8, 4]`` asks for 8 elements across and a target vertical edge of a quarter
of the model height. Layer surfaces stay element boundaries: each layer gets
the whole number of rows closest to that target, at least one, so thin layers
stay one element thick and ``[8, 1]`` keeps one row per layer. 3D models and
models with boreholes currently keep one row per layer.

The current external mesh path supports FrequenSolve's :term:`GMP` mesh format. Public
support for other mesh formats can be added as needed.

Earth models
------------

The 3D solver generates curved hexahedra from the model's radial interfaces.
Start with a geographic window and let the wave-resolution settings drive
refinement. No external mesh file is needed.

.. code-block:: python

   import frequensolve as fs

   earth = fs.presets.models.prem(
       latitude=(27, 31), longitude=(83, 89), max_depth=100 * fs.ureg.km,
       topography=fs.presets.topography.earth_relief(),
   )
   sim = project.new_simulation("range", dimension=3, physics=earth.physics)
   sim += earth
   sim.mesh.set_adapt(order=4, epw=2)

Omit both angle ranges for a complete spherical shell. Omit the depth as
well to include the centre. The default whole PREM globe starts with 67
roots, six per radial layer and one cube at the centre. Each window starts
with one column per patch spanning at most 45 degrees in each direction.
Use ``earth.root_count()`` to check the starting size. Saving the simulation
adds the coarse Earth generator if you supplied no mesh. An explicit mesh file
or generator takes priority. To increase the starting size, use
``sim += earth.mesh_generator(n=2)`` or give a regional pair in latitude,
longitude order, then configure adaptation.
The solver needs at least one root per MPI rank.

The outer boundary is ``surface``. A truncated model also has ``bottom``, and
a window has ``south``, ``east``, ``north`` and ``west``. The generator stores
references to the curved surfaces, so refinement can resolve features between
the root corners. Check the resolution of short-wavelength relief and small
material inclusions independently of the wave criterion.

See :download:`Earth models <../../../tutorials/03_models_and_materials/06_earth_models.ipynb>`
for the coordinate conventions, data sources, and a worked example of
local grading around a low-velocity inclusion. The same grading accepts the
name of a surface registered with ``earth.add_rbf_inclusion``.

Boolean volumes and curved blocks
---------------------------------

Construct finite volumes with ``fs.geometry`` and assign each material with
one ``ModelBuilder.add_region`` call. It returns the registered region with
its assigned ``mesh_block_id``. Here a plane sets the inlet at −30 mm.
The outlet is a sampled axial position ``x(y, z)`` near +30 mm. Water and
steel share these end surfaces. A separate graph ``z(x, y)`` defines the waterline.

.. code-block:: python

   import frequensolve as fs
   import xarray as xr

   g, u = fs.geometry, fs.ureg
   axis = g.Line(origin=(0, 0, 0), direction="x", units="mm")
   bore = g.Cylinder(axis=axis, radius=26, name="bore")
   wall = g.Cylinder(axis=axis, radius=28, name="wall")
   inlet = g.Plane(point=(-30, 0, 0), normal="x", units="mm", name="inlet")
   outlet_x = xr.DataArray(outlet_x_mm, dims=("y", "z"),
                           coords={"y": outlet_y_mm, "z": outlet_z_mm})
   outlet = g.GraphSurface(outlet_x, axis="x", units="mm", name="outlet")
   span = inlet.positive & outlet.negative
   heights = xr.DataArray(z_mm, dims=("x", "y"), coords={"x": x_mm, "y": y_mm})
   level = g.GraphSurface(heights, axis="z", units="mm", name="fluid_air")
   bubble = g.Sphere((0, 7, 1), radius=4, units="mm", name="bubble")

   water = (bore.inside & span & level.negative) - bubble
   steel = wall.inside & bore.outside & span
   water.section(g.Plane(normal="x", units="mm")).plot()

   model = fs.ModelBuilder(name="pipe", dimension=3)
   water_region = model.add_region(fs.Region("water", volume=water, physics="acoustic",
       properties={"Vp": 1500*u.m/u.s, "Rho": 1000*u.kg/u.m**3}))
   steel_region = model.add_region(fs.Region("steel", volume=steel, physics="elastic",
       properties={"Vp": 5800*u.m/u.s, "Vs": 3100*u.m/u.s, "Rho": 7800*u.kg/u.m**3}))

   sim += model
   sim += fs.BlockMeshGenerator(x_limits=(-35, 35), y_limits=(-32, 32),
       z_limits=(-32, 32), units="mm", spacing=4, far_spacing=9)
   sim += fs.BoundaryCondition(boundaries=[level.boundary, bubble.boundary],
       conditions="free")
   sim += fs.BoundaryCondition(boundaries=[bore.boundary], conditions="free")
   sim += fs.BoundaryCondition(boundaries=[inlet.boundary, outlet.boundary],
       conditions="impedance")

Volumes support intersection (``&``), union (``|``) and difference (``-``).
Use ``cylinder.inside`` and ``cylinder.outside`` to select radial volumes.
A bare cylinder also denotes its interior. Both volumes extend along the axis.
For two flat ends, use two planes to define the shared axial span.
Bare cylinder lengths use the line's units. Lines, spheres and planes read
bare lengths in the simulation's default length (metres unless the project or
simulation sets another; see :ref:`units-and-defaults`) and accept length
quantities. Graphs use the array's coordinate and
value units, or the explicit fallback. For a plane, ``positive`` is the side
its normal points toward. For a graph, ``positive`` selects coordinates above
the sampled value along the graph axis, and ``negative`` selects coordinates
below it. A curved inlet uses the same selectors as a curved outlet.

Each region defines its named material subdomain. The builder registers the
surfaces used by the volume and assigns the next unused block ID. An explicit
``mesh_block_id`` can be supplied when matching existing materials. In an overlap
the higher ``priority`` owns the material. Exposed faces take their surface name.
Here ``bore.boundary`` selects exposed steel, and
``model.interface(water_region, steel_region)`` selects the wetted interface.
Place the named inlet and outlet inside the generator box as shown.
Faces coincident with the box receive its side names, such as ``left`` and ``right``.

Curved Edges and Faces
----------------------

A generated mesh keeps the exact geometry of curved interfaces on its initial
elements. By default an element blends the relief of a curved edge or face
linearly across itself, so every refined element inside it is curved too.
``blending_rate`` opts into an extension that lets each wave of that relief die
out inside the element over a distance set by its own wavelength, leaving
straighter elements away from the interface:

.. code-block:: python

   sim.mesh.blending_rate = 1.0

The rate lies in ``[0, 1]``: ``1`` is one wavelength, smaller values decay more
slowly, and ``0`` or leaving it unset keeps the linear blend. Interfaces,
element boundaries and conformity do not change. An element that would fold
takes a smaller rate on its own. Tetrahedra, pyramids, swept and
source-projected volumes keep the linear blend.

Root Patch Preparation
----------------------

``PatchSet`` prepares whole physical roots and acquisition apertures without
wave solves. It uses native curved geometry and the existing site scheduler:

.. code-block:: python

   patches = fs.PatchSet.around_sources(
       shots_per_patch=4,
       max_offset=4 * fs.ureg.km,
       padding=2 * fs.ureg.km,
   )
   prepared = patches.prepare(sim, [3, 7.5], site=site, edge_samples=True)
   prepared.plot()

Distances require units. Omitting ``depth`` retains the full parent depth;
``depth=[0, 8] * fs.ureg.km`` requests a smaller interval. Receiver aperture is
evaluated separately for each shot. Explicit ``Patch(name=..., roots=...,
sources=...)`` entries use one-based IDs and must assign every physical shot
exactly once. The native inventory in ``prepared.geometry["roots"]`` is a compact
object of arrays indexed by one-based parent root ID: ``cell`` and ``domain``
(the authored GMP domain ID) hold one integer per root, and the axis-major
``lower``/``upper`` and ``sampled_lower``/``sampled_upper`` bounds hold one
metre array per dimension with ``root_count`` values each. Patches supply
requested and added roots and realized bounds. ``edge_samples=True`` adds nine
native samples per root edge (``edge_count`` and ``edge_points``, packed root by
root) for ``prepared.plot()``; it is off by default because the samples scale
with the parent, and plotting without them raises. ``prepared.acquisition``
records original shot/receiver IDs and retained/excluded pair counts;
``prepared.jobs`` exposes the preparation jobs.

A scalar ``max_offset`` selects a radial aperture. A vector such as
``max_offset=[4000, 2000, 500] * fs.ureg.m`` selects a box with one maximum
offset per coordinate direction. It must match the simulation dimension.
To run the selected patches, use:

.. code-block:: python

   job = fs.FrequencyDomainJob("forward", sim, [3, 7.5], patches=patches)
   result = site.run(job, check=True)
   for child in result.jobs:
       traces = child.traces.open()

Dispatch preserves physical shot IDs and each retained group's original receiver
catalog. Sparse surveys select the per-shot rows; groups with no retained rows
are omitted from that child. ``result.prepared`` exposes the selection report,
and ``result.runs`` contains the child run results in the same order. Saved jobs
retain their patch policy; identical reloads reuse committed preparation and child
outputs. Changes to the model or selection invalidate the affected results.
Direct ``site.submit(job)`` is not supported for a
patch wrapper; ``site.run(job)`` prepares and runs its child jobs sequentially.

``prepared.freeze_stage(control_state, name="stage_1", directory=stage_dir)``
atomically publishes the prepared parent geometry, acquisition selection,
canonical ``ControlStateFile`` baseline, simulation, and independent copies of
referenced input files. It uses the preparation's simulation and frequency band.
The returned snapshot retains the exact manifest identity and verifies every
file before reuse; moving the bundle preserves its identity. Published stages
are never overwritten. Experimental low-level FWI jobs can carry this bundle
alongside an explicit candidate control state; they must use the pinned simulation
definition. For one frequency, an experimental ``FWIOperatorJob`` can capture
its initial hp mesh, solver refinements and final hp mesh with
``stage_mesh="capture"`` and ``action="linearize"`` using the stage baseline.
Capture uses the configured objective context and stops before wave solves.
``snapshot.publish_mesh(capture_manifest, directory)`` atomically publishes the
companion; pass the returned object as ``stage_mesh=`` for candidate jobs.
Replay rejects changed execution settings, geometry parameters, source positions
or committed files, and verifies the final realized mesh. Staged initialization
retains the authored unit/scaling context and normal frequency-dependent PML
sizing. The stage band does not impose a common PML thickness. Shared meshed
controls with patch PML require both artifacts and retain their parent material
basis. Use ``gram_derivative="total"`` for derivatives of freshly assembled DPG
candidate solves. Accurate objective finite differences can require double
solver and MUMPS precision with tighter convergence. Flat and curved layered
acoustic/coupled stage replay is covered in 2D and 3D; general curved extrusion
validation remains deferred. ``ImagingProblem(patches=...)`` manages these
artifacts and reopens them on FWI checkpoint resume. Remote staging enumerates
the complete verified stage and mesh bundles without rewriting their bytes.
Keep these bundles and the candidate state inside the job project so their
relative layout is preserved on the execution site.

The current preparation path supports locally available physical point shots
and dense point-receiver groups in global Cartesian coordinates. The preview
shows physical roots, with heavier core edges, dotted material-support additions,
and dashed topology additions. Named ``Model.property_spaces`` artifacts must
already exist for the full parent. Preparation includes complete core-coefficient
supports before padding and records basis identities and canonical coefficient
IDs in each patch's ``material_coverage``. This covers entire core roots in each
named space; per-control masks are not yet applied. Changed artifacts invalidate
cached preparation. Preparation verifies every assigned source and retained
receiver against the actual native curved roots and rejects points that cannot
be located, naming their acquisition IDs. PML construction is not yet certified.
``ImagingProblem(patches=...)`` uses this preparation interface for composite FWI
and local updates; see the imaging guide for stage and checkpoint behavior.

Adaptivity
----------

``MeshManager.set_adapt(...)`` controls wavefield-aware mesh sizing:

.. code-block:: python

   sim.mesh.set_adapt(
       elems_per_wave=2.0,
       order=4,
       f_low=5.0,
       hmin=0.005,
       hmax=0.08,
   )

For a frequency sweep, the mesh follows each solve frequency. Use ``f_low``
to set a minimum adaptation frequency if the lowest frequencies would leave
the mesh too coarse near sources or thin layers. Leave the upper bound unset
so the mesh continues to refine when you extend the sweep.

A transient job uses one mesh across the band. Set ``TimeIntegration.f_max``
to the highest frequency to resolve. An explicit ``f_adapt`` overrides that
choice and fixes the adaptation frequency for every solve. The reference
frequency ``f0`` only controls nondimensionalization.

``order`` is the initial :term:`polynomial order` assigned to the root mesh.
``elems_per_wave`` is the requested minimum element count per wavelength after
adaptation. The practical points per wavelength are roughly
``order * elems_per_wave`` before details of element family and field basis are
considered.

Material Sizing Fields
----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Property
     - Effect
   * - ``vadapt``
     - Overrides the material wavespeed used for local wavelength sizing.
   * - ``epw_mult``
     - Multiplies the requested :term:`EPW` target locally. Values are clamped to at least ``1.0``.
   * - ``hmin``
     - Local minimum element size in length units.
   * - ``hmax``
     - Local maximum element size in length units; can force refinement independent of frequency.

Gradings
--------

Distance gradings refine around acquisition geometry:

.. code-block:: python

   sim.mesh.set_source_grading(d0=0.01, d1=0.08, factor=2.0, power=2.0)
   sim.mesh.set_receiver_grading(d0=0.01, d1=0.05, factor=1.5)

:term:`Surface gradings <surface grading>` refine around named model surfaces:

.. code-block:: python

   sim.mesh.add_surface_grading(
       "interface",
       d0=0.0,
       d1=0.04,
       factor=2.0,
       power=2.0,
       mode="abs_band",
   )

``power`` controls the transition curve between ``d0`` and ``d1``. The default
``power=1`` is linear; larger values keep stronger refinement closer to the
feature before relaxing toward the background size. ``factor`` and ``power``
may be scalars or per-axis dictionaries keyed by the active global
coordinate-system axis names, such as ``{"offset": 2.0, "depth": 1.5}``.
This matches the style used by ``elems_per_wave`` and ``order``.

Initial meshes do not need to resolve the final wavefield. A coarse generated
mesh plus :term:`mesh adaptivity` is the preferred starting point for most
tutorials.

Solver Settings
---------------

``SolverConfig`` names only the settings FrequenSolve validates:

.. code-block:: python

   sim += fs.SolverConfig()                           # fast preset, automatic solver
   sim += fs.SolverConfig(solver="gmres(10)", mode="fast", tolerance=1e-4)

``solver`` selects the linear solver: ``"auto"`` (default), ``"mumps"``,
``"pcg"``, ``"gmres"`` (restart 5), ``"gmres(N)"`` with restart ``N >= 1``,
``"shifted_laplace"`` (pass backend options such as ``laplace_shift`` as
extras) and ``"mr"`` for transient solves. New configurations write
``mode="fast"`` by default. This preset enables regularized Gram assembly
and selects low-precision patches where supported. In 3D it also selects
an iterative coarse solve and log-growth multigrid visits. Explicit
settings take precedence. For example, ``relaxed_assembly=False`` requests
an unregularized Gram while keeping the other preset choices.

Other presets are ``"robust"`` and ``"memory"``. Pass ``mode=None`` to let the
backend decide. Loading a file with no mode preserves that omission.
Current backends use ``"fast"`` in this case. Older backends may differ.
Unset ``solver``, ``tolerance`` and ``max_iter`` are also omitted.
``precision`` (``"single"`` or ``"double"``) is always written.

``execution`` chooses the device: ``"auto"`` (default; the solver decides),
``"cpu"`` or ``"gpu"``. ``"gpu"`` needs a GPU build and iterative fine and
coarse solvers, because MUMPS runs on the CPU. It replaces the raw
``simulation_overrides={"Solver/execution": "cpu"}`` passthrough, which still
works:

.. code-block:: python

   sim += fs.SolverConfig(execution="cpu")

A finished run reports the device it used as ``result.device`` (``"gpu"``,
``"cpu"``, or ``None`` when no local solver result was read), for example
``site.submit(job).wait().device``.

Set the multigrid traversal with ``cycle`` and the smoothing sweeps with
``pre_smooth`` and ``post_smooth``. These settings can also be updated on
``sim.solver``. Additional keywords such as ``grids`` and
``relaxed_assembly`` are passed to the solver unchanged and are available
in ``sim.solver.extra``.

Coarsening an adapted mesh
~~~~~~~~~~~~~~~~~~~~~~~~~~

To choose multigrid levels independently of the order in which the mesh
was refined, set ``hierarchy="tree"``. For example, to try up to five grids
on the same fine mesh, use

.. code-block:: python

   sim += fs.SolverConfig(hierarchy="tree", grids=5)

FS_MG groups complete sibling families from the refinement tree. The
``grids`` budget includes the finest grid and defaults to three (range
1 to 30). A shallow or locally refined mesh may yield fewer levels.
Changing this budget leaves the fine mesh unchanged. Control its resolution
with mesh adaptivity and omit ``refinements`` from the solver settings.

Tree coarsening requires a backend that supports ``Solver/hierarchy`` and an
implicit iterative solve. Frequency-domain ``auto`` selects GMRES. On CPU
you can use ``coarse_solver="mumps"``. With only one grid, MUMPS factors the
full system on frequency jobs. Iterative transient jobs require at least
two levels with MUMPS. Use an iterative coarse solver if the refinement tree
may have only one level. Tree setup supports MPI with replicated mesh
topology and requires the full domain without recorded carrier snapshots.

When comparing grid budgets, keep the simulation's discretization, mesh
adaptivity and solver tolerance fixed. Check the final element count,
convergence, receiver agreement and total runtime for each budget.

The default ``hierarchy="live"`` builds levels as the solver refines the mesh.
Use ``hierarchy="recorded"`` to reconstruct those same stages on the finished
mesh. Existing jobs using ``late_hierarchy`` can keep that setting if they
omit ``hierarchy``.
