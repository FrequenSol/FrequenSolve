Velocity Models, Units, and Coordinates
=======================================

FrequenSolve models are authored in Python but exported to solver contracts
with explicit units, coordinate systems, surfaces, layers, and geometry. The
goal is to keep the model readable at authoring time while making the generated
inputs auditable before a run.

Related tutorials:

- :download:`Units <../../../tutorials/03_models_and_materials/01_units.ipynb>`
  for :term:`Pint` quantities and unit handling.
- :download:`Material parameterizations <../../../tutorials/03_models_and_materials/02_material_parameterizations.ipynb>`
  for the property sets each physics accepts.
- :download:`Building models <../../../tutorials/03_models_and_materials/03_building_models.ipynb>`
  for ordered surfaces, layers, local features, and sampled :term:`xarray` properties.
- :download:`Coordinate systems <../../../tutorials/03_models_and_materials/04_coordinate_systems.ipynb>`
  for topography and surface-relative coordinates.

Property Forms
--------------

Layer properties may be constants, :term:`Pint` quantities, sampled arrays, or richer
property specifications. Use the simplest representation that still preserves
the information needed to inspect the model later.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Property form
     - Best use
     - Unit behavior
   * - Number
     - Dimensionless properties such as ``Qp``.
     - Read in the default unit for the property's dimension (SI, or the
       project's or simulation's ``units``; see `Units and Defaults`_);
       submitting reports it (see `Missing Units`_).
   * - :term:`Pint` quantity
     - Explicit dimensional values in tutorial and production scripts.
     - Serialized with ``value`` and ``units``.
   * - ``xarray.DataArray``
     - Sampled profiles, maps, and grids.
     - Coordinate attrs carry coordinate units; data attrs carry property units.
   * - Structured property
     - Coordinate-system-specific, file-backed, or expression-backed data.
     - Exported with explicit metadata so solver inputs remain inspectable.

.. _sampled-data-with-units:

Sampled data with units
-----------------------

``fs.DataArray`` and ``fs.Dataset`` are thin wrappers around the corresponding
:term:`xarray` constructors. They accept :term:`Pint` quantities for data and
coordinates and store each quantity's magnitude and unit separately. The
results are ordinary ``xarray.DataArray`` and ``xarray.Dataset`` objects.

For example, suppose a survey line uses kilometres for position and metres
for depth.

.. code-block:: python

   import xarray as xr
   import frequensolve as fs

   u = fs.ureg
   x = [0, 0.5, 1] * u.km
   depth = [200, 280, 220] * u.m

**One profile**

With plain xarray, supply the magnitudes and label the data and coordinate
with their units.

.. code-block:: python

   plain = xr.DataArray(
       depth.magnitude,
       dims="x",
       coords={"x": ("x", x.magnitude, {"units": "km"})},
       attrs={"units": "m"},
   )

With FrequenSolve, pass the same quantities directly.

.. code-block:: python

   syncline = fs.DataArray(depth, dims="x", coords={"x": x})
   xr.testing.assert_identical(syncline, plain)

**Several properties on one grid**

The same convention applies to datasets. Here the depth and P-wave speed
share the same horizontal coordinate.

.. code-block:: python

   vp = [1.8, 2.2, 2.0] * u.km / u.s

   # Plain xarray
   plain_section = xr.Dataset(
       {
           "depth": ("x", depth.magnitude, {"units": "m"}),
           "vp": ("x", vp.magnitude, {"units": "km/s"}),
       },
       coords={"x": ("x", x.magnitude, {"units": "km"})},
   )

   # FrequenSolve
   section = fs.Dataset(
       {"depth": ("x", depth), "vp": ("x", vp)},
       coords={"x": x},
   )
   xr.testing.assert_identical(section, plain_section)

Use ``section.vp.sel(x=0.5)`` to select the speed at 0.5 km. Its value is
``2.2`` and ``section.vp.attrs["units"]`` is ``"km/s"``. An explicit
``attrs={"units": "m"}`` on ``fs.DataArray`` converts a length quantity to
metres during construction. Later xarray arithmetic operates on numeric
magnitudes, so convert quantities to compatible units before combining arrays.

.. _units-and-defaults:

Units and Defaults
------------------

The runtime units system uses dimensions rather than hard-coded unit choices.
Base dimension symbols are ``L`` for length, ``T`` for time, ``M`` for mass, and
``I`` for electric current. Unit expressions such as ``km/s``, ``g/cm^3``,
``GPa``, and ``m^2`` are parsed and converted into solver scales.

Give dimensional values units with :term:`Pint`; a quantity always means what
it says, whatever the defaults:

.. code-block:: python

   u = fs.ureg
   model.add_layer(
       name="upper",
       properties={"Vp": 2.0 * u.km / u.s, "Rho": 2.2 * u.g / u.cm**3},
   )

A dimensional input given as a bare number is read in the default unit for its
dimension. There is one table of defaults for every input (model limits, depths,
properties, mesh bounds and sizes, gradings, coordinates, offsets, fibers,
motion paths, output planes and grids, ...). With nothing set it is SI:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Dimension
     - Built-in default
     - Examples
   * - ``length``
     - ``m``
     - ``x_limits``, depths, mesh bounds, coordinates, offsets, ``gauge_length``
   * - ``velocity``
     - ``m/s``
     - ``vp``, ``vs``, ``vadapt``, Scholte ``lower_bound``
   * - ``density``
     - ``kg/m^3``
     - ``rho``, ``rho_fluid``, fracture ``fluid_density``
   * - ``pressure`` (``modulus``, ``stress``)
     - ``Pa``
     - ``k``, ``mu``, ``yield_stress``, surface pressure loadings
   * - ``viscosity``, ``area``, ``slowness``, ...
     - ``Pa*s``, ``m^2``, ``s/m``, ...
     - ``viscosity``, ``kappa``, ``sp``
   * - ``angle``
     - ``deg``
     - dips, strikes, fiber ``angle``, anisotropy ``phi``/``theta``
   * - ``time``, ``frequency`` (fixed)
     - ``s``, ``Hz``
     - ``dt``, ``f_adapt``

``fs.units.BUILTIN_DEFAULT_UNITS`` holds the full table. Set the defaults for
every simulation of a project, or for one simulation:

.. code-block:: python

   project = fs.Project(
       name="survey",
       path="./survey",
       units={"length": "km", "velocity": "km/s", "density": "g/cm^3",
              "pressure": "GPa"},
   )
   sim = project.new_simulation("sim", "acoustic", 2)   # inherits the project's
   sim.units.defaults["length"] = "m"                   # overrides it for sim
   sim.unit_defaults().table()   # {dimension: (units, "simulation"|"project"|"built-in")}

Values may be unit strings or Pint units (``u.km``). The project setting is
saved with the project, so loaded projects and ``sim.copy()`` keep it.
Angles are the one exception to SI: bare angles are degrees, and
``units={"angle": "rad"}`` (project) or ``sim.units.defaults["angle"]``
changes that like any other dimension. Bare angles kept on an object
(anisotropy angles, fiber ``angle``, angular coordinate values and grids,
borehole ``add_sector`` and ``add_radial_crack`` angles, ``Motion``
``rotation_angles``) are read in the simulation's default angle when it is
exported, as bare lengths are; bare sector and crack angles are checked
against the quadrant seeds then. ``dipping_plane_2d``/``_3d`` and
``CircularTransducerArray.acquisition()`` build their geometry when called,
so they read bare angles in the defaults in scope at the call; to use a
project's, call them inside ``with fs.using_unit_defaults(project):``.
Exporting such a surface or acquisition in a simulation that reads bare
angles in another unit raises ``ValueError``.
Cylindrical, spherical and geographic systems always write ``angle_units``
(``CoordinateSystem.cylindrical("well", angle_units="rad")`` fixes it; by
default it is the default angle), and every coordinate in them is written
with the unit of each component. A unit given once applies to the axes of its
dimension; a unit of the wrong dimension, such as ``"m"`` on ``theta``,
raises and names the axis. Systems loaded from saved solver input without
``angle_units`` keep radians. Running such a system needs a solver that lists
``units.tagged_quantities``; older solvers are refused before the run.
Time and frequency defaults cannot be changed, because those inputs are
used as soon as they are given (time steps, wavelets, sweeps); pass a
quantity such as ``2 * u.ms`` instead.

Simulations saved by an SDK older than the default-units table keep their
meaning when loaded. Saving a simulation writes ``<name>.fsmeta``
next to its JSON file; a simulation file without it is read as the older SDK
and the solver read it: bare lengths in km, velocities in km/s, densities in
g/cm^3, pressures in GPa and angles in degrees
(``fs.units.LEGACY_DEFAULT_UNITS``, ahead of any project or simulation
default, shown as ``"legacy"`` by ``sim.unit_defaults().table()``), bare
material properties in the solver's registered units (``vp`` km/s, ``rho``
g/cm^3, anisotropy ``phi`` and ``theta`` radians), and the fields that were
SI then (coordinate-system origins, borehole fluid interfaces, linear-slip
stiffnesses, borehole wall sizes) in SI. Receiver coordinates written in the
then ``units.defaults["length"]`` keep those units, saved ``Motion`` paths
are seconds, metres and radians, and a job's saved output requests reach the
solver as written. Bare coordinates in an angular coordinate system raise
``LegacyUnitsError``: their lengths and angles cannot be told apart, so add
units to them in the file. Saving the simulation writes every value with its
units, after which it loads as a current file. Until it is reopened, bare
numbers added to a simulation loaded this way are read in the legacy table
too; ``sim.check_units()`` reports them with source ``"legacy"``.

Solvers that list the ``units.tagged_quantities`` capability also receive
times, frequencies, angles and other values they read in fixed units as
``{"value", "units"}``; older solvers get bare numbers in the units they
read.

The solver input never contains a bare dimensional number from a bare input:
the SDK writes each one with the units it was read in, so the solver's own
fallbacks (``km``, ``km/s``, ``g/cm^3``, ``GPa``) never decide anything.
Objects resolve bare numbers when they are exported or checked as part of a
simulation; an object used on its own (for example a model sampled before it is
added to a simulation) reads them in SI.

Inputs that read bare numbers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

"Default" is the simulation's, else the project's, else SI. Pint quantities
are read as given in every row.

.. list-table::
   :header-rows: 1
   :widths: 45 20 15 20

   * - Input
     - Dimension
     - Bare value before
     - Bare value now
   * - ``LayeredModel`` ``x_limits``/``y_limits``, surface and fracture ``depth``/``gap``, ``depth_curve``, ``perturb(std=, L0=)``, ``sampling_grid``
     - length
     - km
     - default length
   * - ``dipping_plane_2d/3d`` ``dip``/``strike``
     - angle
     - deg
     - deg
   * - Layer properties (``vp``, ``vs``, ``vadapt``; ``rho``; ``k``, ``mu`` ...; viscosities; ``kappa``; ``sp``)
     - velocity, density, pressure, viscosity, area, slowness
     - km/s, g/cm^3, GPa, cP, darcy, s/km
     - default for the dimension
   * - Properties with a material control (``ParameterizedProperty``, imaging controls): reference; control coefficients
     - property's
     - solver units
     - reference: default for the dimension, written converted to the solver units; coefficients: solver units (until the solver optimizes in authored units)
   * - Property ``valid_range``; DataArray x/y/z coordinates without units
     - property's; length
     - property units; km
     - default
   * - ``Fracture``/``BoreholeFluidInterface``/``BoreholeLinearSlip`` constitutive values
     - density, pressure, viscosity, Pa/m, length
     - SI
     - default for the dimension
   * - ``RBFSurface`` lengths; ``BlendProperty`` ``width``
     - length
     - km
     - default length
   * - Hat/B-spline controls ``origin``/``spacing``/``knots``
     - length
     - km
     - default length
   * - Borehole ``x``/``y``/``axis``, ``r``, ``width``, plug ``top``/``bottom``, grading ``wall_size``, padding ``outer_radius``
     - length
     - km
     - default length
   * - Borehole ``add_radial_crack`` ``angle``, ``add_sector`` angles
     - angle
     - deg
     - deg
   * - ``RadialModel`` lengths
     - length
     - m
     - default length
   * - ``HexMeshGenerator`` ``l_bound``/``u_bound``, ``BlockMeshGenerator`` limits and spacings, borehole spacing ``padding``/``max_size``
     - length
     - km
     - default length
   * - Gradings ``d0``/``d1`` (source, receiver, surface)
     - length
     - km
     - default length
   * - ``set_adapt`` Scholte/guided ``lower_bound``
     - velocity
     - km/s
     - default velocity
   * - ``PML`` ``max_thickness``; ``pml_advanced`` ``size_limit``
     - length
     - m; km
     - default length
   * - ``Line``, ``Plane``, ``Cylinder``, ``Sphere``
     - length
     - m
     - default length
   * - Coordinate systems: ``origin``, ``earth_radius``, ``fixed_value``, offsets; ``CartesianGrid``
     - length
     - km
     - default length
   * - Source coordinates (``add_sources``, ``PointSource``, ``SourceGeometry``, SPS and HDF5 files without units)
     - length
     - km
     - default length
   * - Receiver coordinates (``CoordsArray``, files, grids, carpets)
     - length
     - km, or ``units.defaults``
     - default length
   * - ``ReceiverFiber`` ``gauge_length``, ``channel_spacing``, ``sample_spacing``, ``radius``, ``pitch``
     - length
     - km
     - default length
   * - ``ReceiverFiber`` ``angle``; transducer ``start_angle``
     - angle
     - deg
     - default angle (deg)
   * - Anisotropy ``phi``/``theta``; ``Motion`` ``rotation_angles``
     - angle
     - rad
     - default angle (deg)
   * - Angle axes of cylindrical, spherical and geographic coordinate values and grids
     - angle
     - solver's
     - default angle (deg)
   * - ``ReceiverArray`` ``offsets``; ``offset_domain`` ``min``/``max``
     - length
     - km
     - default length
   * - ``Motion`` ``positions``
     - length
     - m
     - default length
   * - Surface pressure loadings: pressure; coordinates
     - pressure; length
     - Pa; km
     - default
   * - Output planes ``value``/``tolerance``; wavefield and VTK grids
     - length
     - km
     - default length
   * - Times, time steps, wavelets, sweeps, ``f_list``, ``f_adapt``
     - time, frequency
     - s, Hz
     - s, Hz (fixed)

Missing Units
-------------

Submitting a job checks for bare dimensional inputs whose units nothing
declared: their dimension has no default on the simulation or its project, so
they are read in the built-in SI table. Bare numbers read in a declared
default (``Project(units=...)`` or ``simulation.units.defaults``) are read as
you declared them, and times and frequencies are always seconds and hertz, so
neither is flagged. A project that declares only some dimensions is still told
about the others. Items of one list share a row, so bare coordinates on 300
sources appear once as ``sources[*].coordinates`` with their range:

.. code-block:: text

   1 input has no units (missing_units="warn"):
     path                                                  expected  assumed  from      values
     simulation.model.subdomains['sed'].properties['rho']  density   kg/m^3   built-in  2000
   Give them units, e.g. 1500 * u.m / u.s with `from frequensolve.units import ureg as u`, or attrs['units'] on a DataArray.
   Bare numbers are read in the simulation's units.defaults, else the project's Project(units={...}), else SI (built-in).
   Project(missing_units="assume") accepts the built-in units.

Before FrequenSolve 0.10.0 bare numbers meant km, km/s, s/km, g/cm^3 and GPa.
Material values written that way are implausible in SI (wave speeds below
20 m/s, slownesses above 0.05 s/m, densities below 25 kg/m^3, moduli below
1 kPa), and the table then names the older units and the project setting
that declares them:

.. code-block:: text

   These values look like km, km/s, g/cm^3, the units bare numbers had before FrequenSolve 0.10.0. If they are, declare them: fs.Project(..., units={'length': 'km', 'velocity': 'km/s', 'density': 'g/cm^3'}).

The project's ``missing_units`` setting decides what happens next:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Setting
     - On submit
   * - ``"warn"`` (default)
     - Issues a ``MissingUnitsWarning`` with the table and submits.
   * - ``"error"``
     - Raises ``MissingUnitsError`` with the table; nothing is saved or run.
   * - ``"assume"``
     - Submits without a report.

.. code-block:: python

   project = fs.Project(name="survey", path="./survey", missing_units="error")

``simulation.check_units()`` and ``job.check_units()`` list every bare input,
declared or not; print the report to see the table, or iterate over it for
each input's ``path``, ``dimension``, ``assumed`` units, ``source`` and
``value``. ``report.undeclared`` holds the inputs the setting applies to, and
``report.likely_units()`` the older units they look written in.
Zero is never reported, since it reads the same in every unit.

Coordinate Systems
------------------

Coordinate values may be raw arrays or structured values carrying ``value``,
``units``, and ``system``. Raw arrays are compact for global Cartesian
coordinates. Structured coordinate values are better when the point belongs to a
named coordinate system or when units must travel with the value.

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Concept
     - API pattern
     - Use
   * - Global Cartesian coordinates
     - ``[[x, z], ...]`` or Pint arrays
     - Simple flat models in the simulation coordinate system.
   * - Coordinate-aware values
     - Helper objects that export ``value``, ``units``, and ``system``
     - Coordinates in named systems or mixed units.
   * - Surface-relative systems
     - ``sim.add_surface_coordinate_system(...)``
     - Properties and points defined by distance below or above a model surface.
   * - Reduced coordinate systems
     - Fixed axis plus fixed value
     - 2D solves embedded in a 3D coordinate convention.

Surface-relative systems are especially useful for topography. A property can
vary with depth below the surface, and acquisition can be placed on or below the
same surface with helper methods such as ``surface.on(...)`` and
``surface.below(...)``.

On a geographic wavefield grid, use ``longitude``, ``latitude`` and ``depth``.
The shorter names ``lon`` and ``lat`` are aliases. Give each axis once.
The coordinate mapping defines the order of the grid dimensions.

.. code-block:: python

   coords = {
       "longitude": np.linspace(-180, 180, 360, endpoint=False) * u.deg,
       "latitude": [0] * u.deg,
       "depth": np.linspace(0, 500, 101) * u.km,
   }

For a receiver on this grid, ``direction=geo.up`` measures the component
along the local outward radius of the geographic frame ``geo``.

Layered Model Geometry
----------------------

Layered models are ordered. Surfaces and layers are added in sequence, and that
sequence determines which surfaces bound layer intervals. A surface becomes a
material interface because of where it appears in that sequence; there is no
separate surface flag that makes it an interface. A cutting role is orthogonal
to that ordering and tells the mesher where the model is truncated.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Geometry type
     - Purpose
   * - Interface surface
     - Bounds material intervals and therefore changes layer assignment.
   * - Non-interface surface
     - Preserves geometry for meshing, output selection, or later reference
       without changing material topology.
   * - :term:`Cutting surface <cutting surface>`
     - Becomes the lower model boundary while preserving intersecting surfaces
       for clipping by the mesher.
   * - :term:`Borehole <borehole>` or local feature
     - Adds geometry and optional subdomains that meshing and output requests
       can reference.
   * - :term:`Fracture <fracture>`
     - Defines an opened volume or a closed interface with aperture-defined
       support for a reduced fracture model.
   * - Uniform sampled view
     - ``model.sample_uniform(...)`` creates an ``xarray.Dataset`` for QC,
       plotting, and export.

Truncating Below a Surface
--------------------------

Use ``truncate(...)`` to crop an existing layered model. It accepts the same
depth, grid, unit, and coordinate-system forms as ``add_surface(...)``:

.. code-block:: python

   truncated_model = model.truncate(
       name="section_bottom",
       depth=1.5 * fs.ureg.km,
   )

The method returns an independent deep copy, so both ``model`` and
``truncated_model`` remain available. In the copy, existing surfaces fully
deeper than the cut and formation layers wholly below it are removed. Surfaces
that cross the cut remain in the ordered surface list so the mesher can clip
them. The new lower boundary is exported with an explicit cutting role:

.. code-block:: json

   {
     "name": "section_bottom",
     "interface": true,
     "cutting": true,
     "depth": {"value": 1.5, "units": "km"}
   }

Surface depths must be materialized when ``truncate(...)`` is called so the API
can determine which geometry lies wholly below the cut. To label geometry for a
custom workflow without changing the model, use
``add_surface(..., cutting=True)`` directly.

Fractures
---------

:term:`Fractures <fracture>` are specialized model surfaces. They participate in the same ordered
layered workflow as ``SimpleSurface``: place a fracture after a layer to close
that layer, or place it between two surfaces when you want the fracture geometry
without changing the material interval. The mesh generator opens the fracture
around its center ``depth`` using the one-dimensional ``gap`` aperture curve.
Use an :term:`xarray` ``DataArray`` when the aperture varies along the fracture:

.. code-block:: python

   x = np.asarray([0.0, 0.5, 1.0])
   gap = xr.DataArray(
       [0.0, 0.01, 0.0],
       dims=["x"],
       coords={"x": x},
   )

   model.add_fracture(
       name="frac",
       depth=0.5,
       gap=gap,
       physics="acoustic",
       properties={"vp": 1.5, "rho": 1.0},
   )

The ``fracture_model`` selector defaults to ``"volumetric"``. Use
``"fluid_filled"`` with fluid material ``properties`` to create an explicitly
acoustic volume. Use ``"linear_slip"``, ``"lower_dimensional_fluid"`` (acoustic waves),
``"lower_dimensional_viscous_fluid"`` (viscous acoustic flow), or
``"hydraulic"`` (diffusion/storage/leakoff) to
mesh an unopened interface in 2D or 3D:

.. code-block:: python

   model.add_fracture(
       "slip", depth=500.0, gap=gap,
       fracture_model="linear_slip", interface=False,
   )

Reduced models retain the aperture field to locate closure boundaries and the
positive-aperture support, but create no fracture volume cells or material
subdomains. They reject volume ``mesh_block_id``, ``properties``, ``physics``,
and ``p_enrich``. The two generated surface aliases remain: ``slip_top`` tags
the active interface; ``slip_bottom`` tags its welded continuation.

Reduced selectors support native transient Galerkin elasticity or coupled
acoustic–elastic jobs: multiple non-intersecting fractures, piecewise-straight in
Cartesian or axisymmetric 2D, or non-planar height graphs ``z(x,y)`` in Cartesian
3D with average-acceleration Newmark. Direct monolithic CPU solves use one MPI
rank. Backends implementing coupled fracture FGMRES also support multiple ranks
with replicated mesh topology and selected GPU configurations; use the solver
contract shipped with your backend for those execution settings. Fractures must
stay outside PML, and frequency jobs are unsupported.
In 3D, closure contours must follow generated surface-cell edges. The generator
fits aperture grid knots and coordinate-aligned closure roots. Borehole sketches
retain reduced fractures in formation while excluding borehole fluid and casing.
Mixed reduced/volumetric stacks are supported; volumetric pinch-out must follow
complete plan-cell edges. Borehole closure must fit the sketch cells. Intersecting
fracture junctions and arbitrary closure footprints remain unsupported.

Use ``constitutive`` to supply SI-valued ``fluid_density`` (kg/m³),
``fluid_bulk_modulus`` (Pa), ``dynamic_viscosity`` (Pa·s), ``leakoff``
(m/(Pa·s)), and normal/tangential stiffness (Pa/m). Defaults are water density
1000, bulk modulus 2.25e9, viscosity 0.001, and zero leakoff/tangential
stiffness. Omitted normal stiffness is bulk modulus divided by aperture for
linear slip and zero for the fluid models.

``lower_dimensional_fluid`` includes fluid inertia and acoustic propagation.
``lower_dimensional_viscous_fluid`` also resolves viscous shear through aperture
modes (``aperture_modes``, an integer from 1 to 64, default 12), using
``dynamic_viscosity`` in Pa s. Both support Cartesian 2D/3D and axisymmetric 2D coupling. Each viscous aperture
mode has two tangential components in 3D.
``hydraulic`` uses viscous diffusion, storage, and leakoff. These fluid models couple to
solid aperture motion and have sealed fracture boundaries. Request
``elastic:fracture_pressure`` for interface pressure. Current backends expose
this field over the union of fluid-bearing fractures; older backends may use
entry-specific names. Each entry retains independent constitutive data and
aperture-mode count. Resolved
``fluid_filled`` volumes use ordinary coupled acoustic–elastic physics.

When ``properties`` are provided, the :term:`Python API` assigns or uses the fracture
``mesh_block_id`` and creates the matching ``ModelSubdomain``. Material
properties stay in ``subdomains``; the fracture entry in ``surfaces`` carries
the geometry and the mesh-block reference:

.. code-block:: json

   {
     "_type": "Fracture",
     "name": "frac",
     "interface": true,
     "depth": {"value": 0.5},
     "gap": {
       "dims": ["x"],
       "coords": {"x": {"data": [0.0, 0.5, 1.0]}},
       "data": [0.0, 0.01, 0.0]
     },
     "mesh_block_id": 2
   }

This keeps fracture geometry in the ordered surface list while letting the
solver expand the opened interval internally.

Attach units to the ``depth`` quantity, the gap values, or the gap coordinate
when the model is not unitless:

.. code-block:: python

   gap.attrs["units"] = "m"
   gap.coords["x"].attrs["units"] = "m"
   model.add_fracture("frac", depth=500.0 * fs.ureg.m, gap=gap)

Reduced Cased Borehole Fluid
------------------------------

For 3D coupled transient Galerkin jobs, set
``LayeredModel(..., borehole_reduction="tube")`` to replace the fluid volumes
with axial pressure carriers. Author the boreholes, fluid materials, and
resolved casing normally; their definitions supply the section geometry and
material properties. Omitting this option retains volumetric fluid.

The tube approximation assumes long waves and continuous fluid columns without
plugs. It supports Radau-3, Gauss-4, and Newmark, including Dirac pressure
sources on the fluid axis. Reduced fractures may coexist outside sealed casing;
fluid exchange with fractures is not modeled. Request
``elastic:borehole_pressure`` for reduced pressure. Check its convergence
separately from the per-step algebraic tolerance.

Inspect Before Running
----------------------

Before submitting a job, inspect at least one exported or sampled view:

.. code-block:: python

   sampled = model.sample_uniform([151, 151])
   model.plot("vp", figsize=(7, 3), aspect="equal")
   sim.acquisition.to_fs(sim.export_context())

These checks catch missing units, wrong coordinate names, unintended layer
assignment, and flat receivers on topographic models before a remote solve has
already spent time and money.
