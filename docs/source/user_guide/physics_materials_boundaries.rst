Physics, Materials, and Boundaries
==================================

FrequenSolve simulations select a top-level physics formulation with
``project.new_simulation(..., physics=...)``. Individual model layers may also
declare ``physics=`` when a coupled model contains more than one material
family. Layer properties are authored as a dictionary and are exported with
canonical lowercase names.

Physics names are case-insensitive. Electromagnetic inputs such as ``EM``,
``electromagnetic``, and ``maxwell`` are accepted as friendly aliases and
exported with the solver-contract key ``em``. Selecting ``em`` does not
automatically create an electromagnetic model, mesh, sources, or boundaries.

Related tutorials:

- :download:`Acoustic modeling <../../../tutorials/01_modeling_basics/01_acoustic.ipynb>`
  for the simplest complete material and boundary workflow.
- :download:`Elastic modeling <../../../tutorials/01_modeling_basics/02_elastic.ipynb>`
  for shear-wave properties, :term:`attenuation`, and elastic receivers.
- :download:`Poroelastic modeling <../../../tutorials/01_modeling_basics/03_poroelastic.ipynb>`
  for :term:`Biot`-frame and pore-fluid properties.
- :download:`Coupled modeling <../../../tutorials/01_modeling_basics/04_coupled.ipynb>`
  for mixed material families in one model.

Frequency-domain geophysical EM
-------------------------------

Use a Cartesian ``physics="em"`` simulation, an ``em:geophysics`` layer with
conductivity in S/m or resistivity in ohm metres, and a frequency-domain job.
The :download:`buried conductor example <../../../examples/em_survey.py>`
builds a complete synthetic survey, checks GPU routing when requested and
uses Born fields for a small log-conductivity inversion.

.. code-block:: python

   from frequensolve import em

   stations = [[2.0, 0.035], [3.0, 0.035], [4.0, 0.035]]
   mt = em.magnetotelluric(
       stations, resistivity_ohm_m=[30, 100], thickness_m=[500]
   )
   csem = em.controlled_source(
       stations, [[1.0, 0.16]], direction=[0, 0, -1], moment=1000
   )

Choose one acquisition per simulation. Coordinates follow the simulation's
length units. MT thickness and surface elevation use metres. Set impedance
faces for the two MT plane waves. Their background supplies incident data.
Model the finite-element interior separately, including any air layer.
The example uses an earth-only box with fixed exterior data. For conductive
earth a representative ``sim.extra["em_reference_conductivity"]`` in S/m
can improve scaling. Recheck element conditioning when including air.

For a conductive survey with a known spatial scale, choose the physical
length represented by one solver unit. This example uses half a 432 m
minimum transmitter offset at 10 Hz. It keeps the DPG graph weight at one
and leaves mesh sizing to adaptivity.

.. code-block:: python

   sim.extra.update(em.conductive_scaling(
       conductivity_s_m=0.01, length_m=216.0, scale_frequency_hz=10.0
   ))

Use the larger of the absolute solve frequency and the adaptation frequency
for ``scale_frequency_hz``. For a sweep with ``f_adapt`` fixed at the band
maximum, use that maximum throughout. A single ``time_scale`` cannot hold
the physical length fixed if the scaling frequency varies across the band.
Freeze the reference during inversion. Recheck conditioning and accuracy
when changing offsets, conductivity contrast or frequency band.

Point electric current, impressed magnetic current and physical magnetic
dipole moments use A m, V m and A m² in 3D. Divide by one metre in 2D.
Specify three direction components even in 2D. Solver components in a 2D
profile are north, down and minus east. The 3D helper assumes north, east
and down. The native magnetic channel is μ₀H in tesla. In a permeable medium
it differs from magnetic flux density B.

.. code-block:: python

   fields = em.read_fields(shard, frequency_hz=4.0)
   response = em.MTResponse(fields, frequency_hz=4.0, dimension=2)
   rho_ne = response.apparent_resistivity_ohm_m[:, 0, 1]
   phase_ne = response.phase_deg[:, 0, 1]

The dense shard must contain the six channels authored by the survey
helpers. Use positive real frequencies and two independent incident
polarizations. Phases are signed for exp(+iωt). The transfer matrix stacks
the dimensionless downward tipper below the two impedance rows in ohms.
Use compatible weights when combining them. ``response.jvp`` accepts SI
field increments and ``response.vjp`` returns SI field covectors. Both keep
the incident background fixed. The example fits complex data and reserves
one frequency for prediction. It uses a common synthetic model family.

Running the example
^^^^^^^^^^^^^^^^^^^

Use a new output directory. The double precision reference uses MUMPS.
For the recovery plot, install Matplotlib and download the
:download:`plotting script <../../../examples/em_figures.py>` as well.

.. code-block:: console

   python em_survey.py --solver /path/to/fs2d --output profile --nx 32 --order 3 --invert
   python em_figures.py profile

The example uses independent MT and controlled-source fits, four
Gauss–Newton updates and six native Born solves per update. The synthetic
noise norm is 1% of the 4 Hz anomaly norm. Complex MT impedances are scaled
by the half-space impedance magnitude. The 2D current survey fits the
along-strike electric field. The 8 Hz data are used only for prediction.
At the starting model the example checks the native adjoint against all
six Born columns using a random complex weight. See
:doc:`control_sensitivities` for the observation derivative.
The arrays in each NPZ follow the stored frequency order and the station
and transmitter order in the script.

The survey starts with four physical root elements. Changing ``--nx``
changes the maximum adapted cell size while keeping the same roots.
The 3D default runs GPU-resident SYCL. Use ``--dimension 3 --nx 32 --order 2``
with a SYCL build of ``fs3d_s``. The survey selects fast single-precision
assembly and solves with FP32 Schur storage. SYCL iterative refinement
evaluates the residual and accumulates corrections on the GPU in FP64.
The correction solves use the same single-precision operator.
Collection checks device assembly and every rank's resident iterations.
For 3D CSEM subtraction start with ``--mode csem --fixed-grid --nx 16``.
This sets a common adaptation frequency and caps element size at half
the shortest skin depth in the model family. Both models retain automatic
Maxwell sizing. It can produce more cells than the nominal target count
suggests. Verify mesh consistency before
interpreting small differences near a source. A conductivity-dependent
mesh can produce a large spurious secondary signal there.
Use ``--backend mg`` with ``fs2d_s`` or ``fs3d_s`` for single-precision CPU
multigrid, or ``--backend direct`` for the double-precision reference.
For a small secondary field,
repeat both solves with ``--tolerance 1e-5`` and compare the difference
against the measurement uncertainty. A small residual for the total
field can still dominate a subtraction. For SYCL select ``--backend sycl``
and a single precision build with resident solve diagnostics. Use
``--ranks`` and ``--threads`` to set MPI and OpenMP parallelism. Local MPI
runs use ``mpirun`` and require device binding through the environment or
launcher. Validate float32 results against the double precision case.

For scheduled SYCL jobs, replace ``--solver`` with
``--prepare /absolute/remote/project``. Copy each mode and model's
``upload/`` contents to its corresponding remote subdirectory, for example
``project/mt/background/``. Generate the mesh once there on one rank.
Run the survey job for indices 1 through 4 with the configured ranks and
save each result to ``result1`` through ``result4`` with stdout in
``task.log`` in that result directory. For 2D, optional ``--linearize``
also prepares six 4 Hz background jobs. Run each at index 1, writing to
``born0`` through ``born5``. Retrieve the logs, task result JSON and trace
shards into the same directory structure beneath the local output
directory. Replace ``--prepare /absolute/remote/project`` with ``--collect``
to check convergence, device routing and the MPI transport before
exporting the compact arrays. Run the plotting script on the collected
3D directory to compare the frequency maps.
Use ``python em_figures.py volume --explore`` with a graphical Matplotlib
backend to select a station, change frequency and move the active source
among the five transmitter locations. The example maps are synthetic
response differences. Check absolute fields and convergence independently
before interpreting amplitudes.

Weighting uncertain measurements
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``--invert --uncertainty-weighted`` to simulate five times the standard
error at every fifth station. This mode reports whitened RMS per real
component in the recovery history. The unweighted 8 Hz prediction remains
an independent check.

For observations in physical units, assign separate floors to the impedance
rows (ohms) and tipper (dimensionless). For CSEM use the channel's field
units. The following arrays describe one frequency and have shape
``(stations, 3, 2)``. Set ``valid`` to a boolean mask of usable observations.

.. code-block:: python

   floor = np.array([z_floor, z_floor, tipper_floor])[:, None]
   weights = em.DataWhitening(observed, floor=floor, relative=fraction, mask=valid)
   residual = weights.apply(response.transfer - observed)
   objective = 0.5 * np.vdot(residual, residual).real
   column = weights.apply(response.jvp(born_fields))
   field_dual = response.vjp(weights.adjoint(residual))

Supply standard errors per real or imaginary component. The variance is
``floor**2 + (relative * abs(observed))**2``. Hold these weights fixed during
the inversion. Apply them after forming the observable so impedance and
tipper include the magnetic denominator. If data are rescaled, transform
their errors by the same scale.

For correlated errors, reshape the MT array to ``(stations, 6)`` and pass
``covariance=`` with one real 12 by 12 block per station, interleaving real
and imaginary parts. Flatten tangents the same way and restore the transfer
shape before ``vjp``. Masked channels are dropped before Cholesky
factorization. Each frequency can use its own uncertainties.

.. _user-guide-simulation-dimensions:

Simulation Dimensions
---------------------

``project.new_simulation(..., dimension=...)`` selects one of four geometries:

- ``dimension=3``: a full 3D model with 3D point sources.
- ``dimension=2``: a plain 2D Cartesian section in ``x``-``z``. The model is
  invariant along the omitted axis ``y``, so every point source is a line
  source along ``y``.
- ``dimension=2.5``: a 2D model with 3D point sources, obtained by summing the
  job's out-of-plane wavenumbers ``k_list`` (with ``k_weights``).
- ``dimension=2, axisymmetric=True``: a 2D ``r``-``z`` model rotated about the
  axis ``r = 0``; a source on the axis is a 3D point source.

A plain 2D simulation has an out-of-plane line length ``L``, set with
``line_length`` (default 1 km):

.. code-block:: python

   from frequensolve.units import ureg as u

   sim = project.new_simulation(
       name="section", physics="acoustic", dimension=2, line_length=100 * u.m
   )

A 2D point source of strength ``A`` (a force in N, a moment in N*m, a volume
rate in m^3/s or a pressure monopole in m^3/s^2) loads the line density
``A / L``. The same ``L`` applies to every source kind, so changing it scales
every 2D trace by the same factor: doubling ``L`` halves the traces. Source
metadata keeps the authored point strength ``A``.

A 2D trace equals the 3D response to a line of length ``L`` and strength ``A``,
in the far-field-free sense: it is the response to an infinite line of density
``A / L``, which is ``1 / L`` times the ``y``-integral of the 3D point-source
response, or equivalently the 2.5D response at ``k_y = 0`` divided by ``L``.
Near a real line of length ``L`` the two agree until waves from the line ends
arrive. To compare 2D traces with a 3D point source, account for the 2D
geometrical spreading as well as for ``L``.

Strengths that are already per unit length keep their meaning: 2D Maxwell
currents and heat sources, seafloor velocities and interface-aperture
accelerations. 2.5D, axisymmetric and 3D simulations reject ``line_length``.

Model Material Properties
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 18 24 40

   * - Property
     - Dimension
     - Applies to
     - Meaning
   * - ``Vp``
     - ``L/T``
     - Acoustic, elastic, poroelastic elastic-frame modes
     - Compressional or :term:`P-wave` speed.
   * - ``Vs``
     - ``L/T``
     - Elastic and poroelastic elastic-frame modes
     - Shear or :term:`S-wave` speed.
   * - ``Rho``
     - ``M/L^3``
     - Acoustic, elastic, poroelastic elastic-frame modes
     - Bulk mass density.
   * - ``Qp``
     - ``1``
     - Acoustic, elastic, poroelastic elastic-frame modes
     - Compressional :term:`quality factor` for attenuation.
   * - ``Qs``
     - ``1``
     - Elastic and poroelastic elastic-frame modes
     - Shear :term:`quality factor` for attenuation.
   * - ``epsilon``
     - ``1``
     - ``elastic:vti``, ``elastic:tti``, ``elastic:hti``, ``poroelastic:vti``,
       ``poroelastic:tti``
     - Thomsen-style P-wave :term:`anisotropy` parameter.
   * - ``gamma``
     - ``1``
     - ``elastic:vti``, ``elastic:tti``, ``elastic:hti``, ``poroelastic:vti``,
       ``poroelastic:tti``
     - Thomsen-style S-wave anisotropy parameter.
   * - ``delta``
     - ``1``
     - ``elastic:vti``, ``elastic:tti``, ``elastic:hti``, ``poroelastic:vti``,
       ``poroelastic:tti``
     - Thomsen-style near-vertical P-wave anisotropy parameter.
   * - ``phi``
     - angle
     - ``elastic:tti``, ``elastic:hti``, ``poroelastic:tti``
     - Symmetry-axis azimuth from ``+x`` for tilted or horizontal transverse
       isotropy (no effect in 2D).
   * - ``theta``
     - angle
     - ``elastic:tti``, ``poroelastic:tti``
     - Symmetry-axis tilt from ``+z`` for tilted transverse isotropy
       (``elastic:hti`` fixes it at 90 degrees).
   * - ``k_dry``
     - ``M/(L*T^2)``
     - ``poroelastic:direct``, ``poroelastic:direct_jkd``
     - Drained-frame bulk modulus supplied directly.
   * - ``mu_dry``
     - ``M/(L*T^2)``
     - ``poroelastic:direct``, ``poroelastic:direct_jkd``
     - Drained-frame shear modulus supplied directly.
   * - ``k_solid``
     - ``M/(L*T^2)``
     - All poroelastic modes
     - Solid-grain bulk modulus.
   * - ``k_fluid``
     - ``M/(L*T^2)``
     - All poroelastic modes
     - Pore-fluid bulk modulus.
   * - ``rho_solid``
     - ``M/L^3``
     - All poroelastic modes
     - Solid-grain density.
   * - ``rho_fluid``
     - ``M/L^3``
     - All poroelastic modes
     - Pore-fluid density.
   * - ``porosity``
     - ``1``
     - All poroelastic modes
     - Pore-volume fraction.
   * - ``tortuosity``
     - ``1``
     - All poroelastic modes
     - Inertial path-length factor for relative fluid and solid motion.
   * - ``kappa``
     - ``L^2``
     - All poroelastic modes
     - Hydraulic permeability.
   * - ``viscosity``
     - ``M/(L*T)``
     - All poroelastic modes
     - Dynamic fluid viscosity.
   * - ``qk``
     - ``1``
     - Direct poroelastic modes
     - Bulk-modulus quality factor for direct frame attenuation.
   * - ``qmu``
     - ``1``
     - Direct poroelastic modes
     - Shear-modulus quality factor for direct frame attenuation.
   * - ``viscous_length``
     - ``L``
     - JKD poroelastic modes
     - Dynamic permeability length scale used by the :term:`JKD` hydraulic model.
   * - ``biot_frequency``
     - ``1/T``
     - JKD poroelastic modes
     - Optional transition frequency for dynamic hydraulic response.

The Dimension column is unit-system independent. Values may be plain numbers
in the simulation's configured unit system or :term:`Pint` quantities with compatible
units.

Required fields depend on the selected physics. ``acoustic`` requires
``Vp`` and ``Rho``. ``elastic:iso`` requires ``Vp``, ``Vs``, and ``Rho``;
``elastic:vti``, ``elastic:tti`` and ``elastic:hti`` also require ``epsilon``.
``elastic:hti`` is horizontal transverse isotropy: a tilted medium whose
symmetry axis is horizontal, at azimuth ``phi`` from ``+x`` (along ``x`` in
2D). It accepts ``Qp``, ``Qs``, ``gamma``, ``delta`` and ``phi``; its tilt is
fixed, so a ``theta`` property is ignored with a warning. The solver never
infers HTI from the properties: select it with ``physics="elastic:hti"`` on the
layer or simulation, for example

.. code-block:: python

   model.add_layer(
       name="fractured",
       physics="elastic:hti",
       properties={
           "Vp": 3000.0,  # m/s
           "Vs": 1500.0,  # m/s
           "Rho": 2400.0,  # kg/m^3
           "epsilon": 0.1,
           "delta": 0.05,
           "gamma": 0.08,
           "phi": 30.0,  # degrees
       },
   )

Direct
:term:`poroelastic` modes require ``k_dry``, ``mu_dry``, and the shared
:term:`Biot` solid/fluid/transport properties. Elastic-frame poroelastic modes require
``Vp``, ``Vs``, ``Rho``, and the shared Biot properties. :term:`JKD` modes also
require ``viscous_length``.

For basic modeling tutorials, adaptivity-only properties are intentionally
omitted. Mesh-specific properties such as ``epw_mult``, ``hmin``, and ``hmax`` are covered in
:doc:`mesh_generation_adaptivity`.

Attenuation
-----------

Elastic :term:`attenuation` is controlled by ``Qp`` and ``Qs``. Poroelastic
direct-Biot attenuation uses ``qk`` and ``qmu`` where supported. The model-wide
attenuation configuration selects how those quality factors are interpreted:

.. code-block:: python

   model = fs.LayeredModel(
       dimension=2,
       x_limits=[0.0, 10.0] * fs.ureg.km,
       attenuation_model="kjartansson",
       reference_frequency=10.0 * fs.ureg.Hz,
   )

``kjartansson`` is the default attenuation law and uses a 10 Hz reference when
``reference_frequency`` is omitted. Model names are case-insensitive. A bare
reference-frequency scalar is interpreted as hertz; Pint quantities and
``{"value": ..., "units": ...}`` mappings may use any compatible frequency
unit.

Set ``attenuation_model="none"`` on a model to ignore ``Qp``, ``Qs``, ``Qk``,
and ``Qmu``. This disables solid-frame Q attenuation but does not disable
:term:`JKD` hydraulic dispersion.

Solver payloads may spell the reference-frequency field ``reference_frequency``,
``f0``, or ``f_ref``. They are mutually exclusive. FrequenSolve accepts all
three when loading dictionaries and emits the canonical ``reference_frequency``
spelling.

Simulation Boundary Conditions
------------------------------

Boundary conditions are added directly to simulations:

.. code-block:: python

   sim += fs.BoundaryCondition(
       conditions=["free"],
       boundaries=["z_min"],
   )
   sim += fs.PML(boundaries=["x_min", "x_max", "z_max"])

Common boundary names for generated 2D meshes are ``x_min``, ``x_max``,
``z_min``, and ``z_max``. For generated 3D meshes, ``y_min`` and ``y_max`` are
also available. Labeled external meshes may use mesh boundary labels instead.

Choose a PML preset based on the cost and reflection you can accept:

- ``balanced`` is the default automatic sizing and damping.
- ``fast`` uses a smaller layer and relaxes resolution toward the outer edge
  when all absorbing boundaries use this preset.
- ``low_reflection`` uses a wider layer and a larger volume budget.

Set ``max_thickness`` when geometry or cost imposes a maximum width:

.. code-block:: python

   sim += fs.PML(
       boundaries=["x_min", "x_max", "z_max"],
       preset="fast",
       max_thickness=fs.Q_(10, "m"),
   )

A bare ``max_thickness`` is in metres. In transient jobs all presets use
``f_adapt`` for sizing. The solver reports layer width, estimated added
volume, and damping before refinement with ``--init-no-size``. If the
width is clipped, the solver reduces the damping strength to preserve its
peak rate. Set ``pml_advanced`` on a ``BoundaryCondition`` for expert configurations.

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Condition
     - Variables/components constrained
     - Typical use
   * - ``free``
     - Mechanical traction trace ``t_hat = 0`` for elastic/poroelastic; natural/free acoustic scalar and normal-flux trace for acoustic.
     - Free surfaces or open natural boundaries.
   * - ``pml``
     - Absorbing-layer equations for all active fields in the PML region.
     - Truncating sides, bottoms, and other artificial model limits.
   * - ``fixed``
     - Primary field trace, such as ``u_hat`` for mechanical displacement or ``p_hat`` for scalar pressure-like fields.
     - Rigid, clamped, or fixed-field idealizations.
   * - ``impedance``
     - Couples primary and flux/traction traces through an impedance relation.
     - Approximate radiation or absorbing behavior without a full PML.
   * - ``dirichlet``
     - Explicitly prescribed primary trace values where supported.
     - Advanced workflows that impose boundary values.
   * - ``neumann``
     - Alias of ``free`` in the Python API.
     - Compatibility spelling for natural/free boundaries.
   * - ``sealed``
     - Poroelastic normal relative fluid-flux trace ``q_hat = 0``.
     - Sealed or undrained pore boundary, commonly paired with ``free``.
   * - ``drained``
     - Poroelastic pore-pressure trace ``p_hat = 0``.
     - Drained pore boundary, commonly paired with ``free``.
   * - ``symmetric``
     - Normal-component symmetry; it does not impose full radial-axis regularity.
     - Plane-symmetry boundaries, including boundaries away from ``r = 0`` in an axisymmetric model.
   * - ``axis`` / ``symmetric_r``
     - Radial-axis regularity. For non-torsional axisymmetric elastic runs, ``u_hat_r = 0`` and ``t_hat_z = 0``.
     - The ``r = 0`` boundary of an axisymmetric model; use ``symmetric_r`` when spelling the condition explicitly.

Poroelastic free surfaces usually combine mechanical and fluid conditions:

.. code-block:: python

   sim += fs.BoundaryCondition(
       conditions=["free", "sealed"],
       boundaries=["z_min"],
   )

Storm Loading on a Gravity Surface
----------------------------------

``GravitySurfaceBC`` couples the acoustic pressure and normal-flux traces for
linear surface gravity waves. Supplying ``pressure`` adds a nonhomogeneous
external pressure, such as a storm-pressure spectrum, without exposing those
trace variables in the authoring API:

.. code-block:: python

   pressure = xr.DataArray(
       pressure_values,
       dims=("source", "x", "frequency"),
       coords={
           "source": ["wind_sea", "swell"],
           "x": xr.DataArray(x, dims="x", attrs={"units": "m"}),
           "frequency": xr.DataArray(
               frequencies, dims="frequency", attrs={"units": "Hz"}
           ),
       },
       attrs={"units": "Pa", "system": "global"},
   )

   sim += fs.GravitySurfaceBC(
       boundaries="ocean_top",
       name="ocean_surface",
       pressure=pressure,
   )

The optional ``source`` dimension defines separate logical right-hand sides.
A dataset whose variables are sources, or a mapping from source names to data
arrays, permits each source to use a different surface grid. Spatial axes stay
in the existing xarray interpolator; the sampled frequency and source axes are
resolved by the acquisition store before interpolation.

Frequency-domain complex values are positive-frequency phasors for Sauce's
``exp(+i omega t)`` convention. FrequenSolve derives a private RHS scale from
each field's largest magnitude; users continue to supply pressure in physical
units, while Sauce solves a well-scaled RHS and records the physical scale with
the source.

Real, uniformly sampled time histories are also accepted by replacing the
``frequency`` dimension with ``time``. Set ``window="hann"`` or
``detrend="mean"`` on ``GravitySurfaceBC`` when desired. FFTW is used for
aligned Fourier bins and arbitrary requested frequencies use direct Fourier
evaluation. The transform returns the same positive-frequency phasor convention.

For reusable acquisition definitions, split the load from the boundary while
keeping the same stable boundary name:

.. code-block:: python

   sim += fs.GravitySurfaceBC(
       boundaries="ocean_top",
       name="ocean_surface",
   )
   sim.acquisition.boundary_loadings.append(
       fs.SurfacePressureLoading(
           pressure,
           boundary_condition="ocean_surface",
       )
   )

Every forced gravity surface must have a matching loading at export time. Use
``unforced=True`` only for the homogeneous gravity-surface operator. Distributed
surface-pressure loading currently requires a coupled acoustic DPG
discretization.

Coupled Models
--------------

In coupled models, a layer may specify its own material physics:

.. code-block:: python

   model.add_layer(
       name="water",
       physics="acoustic",
       properties={"Vp": 1.5, "Rho": 1.0},
   )

When layer physics is explicit, unsupported properties do not redefine the
physics family. Keep layer property dictionaries focused on properties relevant
to that layer so exported input remains easy to inspect.
