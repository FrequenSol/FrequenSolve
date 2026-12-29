Gravity and joint inversion
===========================

Use a steady job to predict gravitational attraction or its spatial derivatives
at Cartesian stations. This is a free-space mass survey. It needs no shot,
source wavelet, absorbing boundary or frequency. Dynamic self-gravitation
in seismic propagation is a separate problem.

A density anomaly
-----------------

This example uses metres with depth increasing downwards. The two instruments
are above a flat layer. The reference can have different interfaces, extents
and spatially varying density. The result is the field of the current model
minus the field of that fixed reference at the same stations. Omit the
reference to integrate the supplied mass distribution directly.

.. code-block:: python

   import copy
   import frequensolve as fs
   from frequensolve import imaging as im

   project = fs.Project(name="monitoring", path="monitoring")
   sim = project.new_simulation("survey", dimension=3, physics="gravity")
   rock = fs.LayeredModel(dimension=3, x_limits=[-100, 100], y_limits=[-100, 100])
   rock.add_surface(name="top", depth=0)
   rock.add_layer(name="reservoir", properties={"density": 2450.0})
   rock.add_surface(name="bottom", depth=200)
   sim += rock
   sim.acquisition.add_receiver_group(
       "stations", fs.PointProbe(["gz", "gzz"]),
       coords=[[0, 0, -100], [100, 0, -200]],
   )
   background = copy.deepcopy(rock)
   background.layers[0].properties["density"] = 2400.0
   survey = fs.SteadyJob("anomaly", sim, reference_model=background)
   with fs.LocalSite() as site:
       site.submit(survey, check=True).wait()
   observations = survey.results

The first station gives approximately 0.06294 mGal and 5.65 Eötvös.
The xarray dataset includes the group name and station coordinates in metres.
The signs follow the supplied axes. For elevation increasing upwards, a body
below the station with positive contrast gives negative ``gz``. Use the same
axes and datum throughout a project.

* Accelerations ``gx``, ``gy``, ``gz`` are in mGal (10⁻⁵ m/s²).
* Derivatives ``gxx``, ``gyy``, ``gzz``, ``gxy``, ``gxz``, ``gyz`` are in
  Eötvös (10⁻⁹ s⁻²). For instance ``gxz`` differentiates ``gx`` along z.
  Keep gradient probes off cell edges, corners and warped interfaces.
* Use the same channels in each station group. A label mapping such as
  ``fs.PointProbe({"vertical": "gz"})`` names the corresponding data variable.
  Existing ``ReceiverNode`` objects and their saved representation are supported.
  Seismic pressure uses ``fs.PointProbe("pressure")``. An EM station can use
  ``fs.PointProbe(["electric", "magnetic"])`` for all six Cartesian channels.

Volume meshes and local refinement
----------------------------------

A gravity job runs on one rank with threaded integration. Use the layered
model's hex or tetrahedral generator or supply an existing 3D mesh. The
default layered mesh starts with eight columns per horizontal axis and one
interval per layer. The solver integrates flat constant-density boxes
analytically. Sloping layers follow the horizon values at the corners of
each column. Check that the initial mesh resolves relief between those corners.

For a reservoir, intrusion or borehole with a conforming volume mesh, use the
usual mesh file and assign a material to each block. This example assumes a
mesh containing two blocks numbered 1 and 2.

.. code-block:: python

   field = project.new_simulation("field", dimension=3, physics="gravity")
   field.model = fs.ModelBase(dimension=3)
   field.model.add_subdomain(fs.ModelSubdomain(
       1, name="host", properties={"density": 2670.0},
   ))
   field.model.add_subdomain(fs.ModelSubdomain(
       2, name="reservoir", properties={"density": 2430.0},
   ))
   field.mesh = fs.MeshManager(file="reservoir.gmp", format="gmp")
   field.acquisition.add_receiver_group(
       "surface", fs.PointProbe(["gz", "gzz"]), coords=stations,
   )
   field.mesh.set_receiver_grading(d0=50, d1=300, factor=4)
   forward = fs.SteadyJob("attraction", field)
   controls = im.MeshParameters("density", "reservoir")

Tetrahedra, pyramids, triangular prisms and hexahedra can share a mesh.
The solver integrates planar faces and adapts quadrature on warped
bilinear faces. Use a vertex-defined GMP v2 mesh, a VTU file with PyVista
or a Gmsh file with meshio installed. Set ``format`` to ``"gmp"``, ``"vtu"``
or ``"Gmsh"``, respectively. GMP coordinates use the file's length unit
when supplied. Otherwise coordinates use the simulation's length unit.
VTU cell data can supply ``mesh_block_id`` and Gmsh physical groups supply
the corresponding integer tags. An untagged mesh needs a single material.
Higher-order VTK cells are tessellated. Export a conforming volume mesh
for implicit or curved GMP entities before running gravity. On imported
meshes a reference model assigns background materials to the same blocks.

Receiver grading is optional. In this example the target refinement factor
decreases from four to one between 50 and 300 metres from the probes. Each
local split halves the reference intervals. Axis-specific factors use the
largest requested factor for an isotropic split. With ``MeshParameters``,
grading acts on the initial material mesh once. Hanging nodes interpolate
neighboring coarse values, so the coefficient count stays fixed throughout
the fit. First-order Tikhonov regularization integrates physical gradients
on that mesh.

Spatially varying density gets additional integration cells where probes
are close or material samples are closely spaced, up to three automatic
levels. These cells add no free parameters. For accuracy checks, compare the
predicted fields under increased grading or a finer input mesh.

Monitoring
----------

For time-varying bulk density, give the material an xarray DataArray with
a strictly increasing ``time`` coordinate carrying time units. Then use
``fs.SteadyJob("monitor", sim, baseline=0)``. The zero-based index selects
one epoch to subtract. The result retains that epoch and reports time in days.

To use Sauce reservoir output, replace the layered model in a separate gravity
simulation, preserving the desired station geometry. Install PyVista to read
the PVD and its VTU frames.

.. code-block:: python

   monitoring = copy.deepcopy(sim)
   monitoring.name = "fluid_change"
   monitoring.model = fs.load_reservoir_frames("run.pvd", width=500)
   monitor = fs.SteadyJob("monitor", monitoring, baseline=0)

A 2D x-depth section extends across the given width centred at y=0.
A triangle extrudes to a prism and a quadrilateral to a hexahedron.
Omit ``width`` for 3D. The import uses each epoch's own volume cells.
The importer integrates the nodal product of porosity and the sum of phase
saturations times phase densities. This assumes constant rock mass. For
compaction or moving rock, supply bulk density instead.

Controls and observations
-------------------------

The names ``density`` and ``rho`` address the same material property. Fit a
static survey with the usual inversion workflow. The initial model below is
also the fixed background, so the initial anomaly is zero. Changing the
initial model leaves the reference unchanged.

.. code-block:: python

   start = copy.deepcopy(sim)
   start.name = "initial"
   start.model = copy.deepcopy(background)
   density = im.DepthProfile("density", "reservoir", count=2, limits=(1900, 2800))
   with fs.LocalSite() as site:
       problem = im.ImagingProblem.from_forward(
           survey, simulation=start, controls=density, observed=observations,
           misfit=im.Misfit.l2(noise_std={"gz": 0.01, "gzz": 1.0}), site=site,
       )
       fit = im.Inversion(
           problem, stages=[im.Stage(iterations=6)], optimizer=im.LBFGS(),
           regularization=im.Tikhonov(alpha=0.1),
       ).run()

Use fixed standard deviations in the displayed units. For varying station
errors, pass ``im.ObservedData(observations, uncertainty={"gz": sigma_z,
"gzz": sigma_zz})`` as the observations and omit the misfit scale. A completed steady job
can also supply ``observed``. Other choices include ``im.GridParameters`` and
``im.MeshParameters("density", "reservoir")`` on the material mesh. Control vectors represent updates in each block's units. Recover the
physical model with ``problem.simulation_at(fit.state)``.

Multiple surveys
----------------

For a local frequency job, ``reference_model=background`` computes a second
survey with the same source and probe settings. Both runs use the stationary
point loads of the imaging operator. Read the difference with
``job.traces.open()``. Native trace segments remain the absolute fields.
Use matching packed physical traces and fixed-scale waveform residuals for
differential imaging. The reference run must be available locally.

The following pattern assumes three completed forward jobs, corresponding
starting simulations in a dictionary called ``starts``, and one named
reservoir layer with matching control coordinates. The EM survey here uses
a single electric component. Set noise scales to the errors of the actual
instruments.

.. code-block:: python

   jobs = {"seismic": seismic_job, "em": electric_job, "gravity": survey}
   controls = im.ControlSpace(
       density=density,
       conductivity=im.DepthProfile("conductivity", "reservoir", count=2),
   )
   with fs.LocalSite() as site:
       joint = im.ImagingProblem.from_forward(
           jobs, simulation=starts, observed=jobs, controls=controls, site=site,
           misfit={
               "seismic": im.Misfit.l2(noise_std=0.1),
               "em": im.Misfit.l2(noise_std=1e-5),
               "gravity": im.Misfit.l2(noise_std={"gz": 0.01, "gzz": 1.0}),
           },
       )
       stage = im.Stage(frequencies={"seismic": [5], "em": [100]}, iterations=5)
       result = im.Inversion(joint, stages=[stage]).run()

Each stage sums the selected data losses and applies regularization once.
By default all datasets contribute, including steady observations. To select
a subset use ``datasets=["seismic", "gravity"]`` and give frequencies only
for active wave surveys. Check individual survey residuals and gradients,
since large signals can hide errors in the other contributions. For ordinary
acoustic, elastic and EM waveform fits with profile or grid controls, joint
and differential problems include the effect of material changes on the
wave solver's test norm.

The seismic and gravity data share density in this
example. Conductivity remains independent unless a physical relationship links
it to density. A shared auxiliary field referenced by material expressions
can link gravity and EM. For gravity, the local expression derivative uses
centred differences and the interpolation transpose maps cell derivatives to
the coefficients. Choose smooth relationships over the admissible range.


For example, the following illustrative linear laws make both a density
and a conductivity survey sensitive to the same water saturation. Choose
coefficients using local petrophysical measurements before interpreting a
field survey.

.. code-block:: python

   from frequensolve.units import ureg as u

   water = fs.PropertyExpression.field("water_saturation")
   for layer in (mass_layer, electrical_layer):
       layer.set_field("water_saturation", fs.Property(0.4, units="1"))
   mass_layer.properties["density"] = fs.Property.expr(
       water * (500 * u.kg / u.m**3) + 2200 * u.kg / u.m**3, units="kg/m^3"
   )
   electrical_layer.properties["conductivity"] = fs.Property.expr(
       water * (0.1 * u.S / u.m) + 0.05 * u.S / u.m, units="S/m"
   )
   controls = im.DepthProfile("water_saturation", "reservoir", count=2, limits=(0, 1))

Supply these two models as the corresponding starting simulations in
the joint problem. One bounded coefficient vector now updates both surveys.
