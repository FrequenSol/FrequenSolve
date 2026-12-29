Models
======

Model
-----

.. automodule:: frequensolve.model.model
   :members:
   :show-inheritance:
   :noindex:

Earth models and topography
---------------------------

.. figure:: _static/earth-models.png
   :alt: Global land and seafloor elevation, and a cutaway showing PREM density.
   :width: 100%

   Surface relief and a density cutaway from the
   :download:`Earth models tutorial <../../tutorials/03_models_and_materials/06_earth_models.ipynb>`.
   It includes the GMT Earth Relief and PREM data references.

Earth physics
^^^^^^^^^^^^^

The default model is spherical and lossless. To use radial anisotropy, attenuation
and fixed-background gravity in a whole-Earth frequency simulation, write

.. code-block:: python

   import frequensolve as fs

   earth = fs.presets.models.prem(
       anisotropy=True, attenuation=True, ellipticity=True,
       rotation=True, gravity="cowling",
   )
   source = earth.cartesian(latitude=37.2, longitude=-118.4, depth=12)
   geo = earth.geographic()

The density and speeds use the one-second reference in
`Dziewonski and Anderson (1981), Table I <https://doi.org/10.1016/0031-9201(81)90046-7>`_.
In the upper mantle between 24.4 and 220 km, Vp and Vs are the vertical speeds.
The symmetry axis follows the reference normal. The attenuating model uses
Kjartansson with Qs equal to shear Q, and reciprocal Qp equal to the weighted
average of reciprocal shear and bulk Q. The shear weight is
``4/3 * (Vs/Vp)**2``. This is a two-Q approximation in the TI region. The
published bulk Q outside the inner core is 57823. The
`SPECFEM3D GLOBE PREM implementation <https://github.com/SPECFEM/specfem3d_globe/blob/master/src/shared/model_prem.f90>`_
uses 57827. The 80 km Q change adds a layer only with attenuation enabled.

``ellipticity=True`` uses WGS84 flattening while keeping the PREM volume.
Latitude is geodetic and depth is a change in volume-equivalent radius.
The ellipsoids have constant flattening at all depths. Relief uses this same
depth convention. ``rotation=True`` adds the Coriolis term for a spin of
7.292115e-5 rad/s about +z. Both parameters also accept explicit numbers.

``gravity="cowling"`` fixes the gravitational field of the radial density
profile. PREM windows retain the interior mass below the model. For a custom
Earth, supply one constant density per shell. Its deepest density extends
to the centre. Inclusions do not update the fixed field. For a nonspherical
model the reference equipotentials follow the same concentric ellipsoids.
This approximation omits changes in gravitational potential due to waves.

Use the standard 3D forward frequency solver for coupled solids and fluids.
Solid models can also use implicit Newmark stepping with lossless materials.
Rotation and gravity exclude weak-symmetry elasticity and stretched PML.
Use a backend with Earth dynamics support for these inputs.

One Earth for seismic and electromagnetic surveys
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Attach an independent depth profile to the same geometry. Use an explicit
geographic frame on any simulation that will refer to it by name.

.. code-block:: python

   import frequensolve as fs
   from frequensolve import em

   u = fs.ureg
   relief = fs.presets.topography.earth_relief()
   earth = fs.presets.models.prem(
       ocean=True,
       topography=relief,
       conductivity=fs.presets.properties.puthe2015(),
       max_depth=1000 * u.km,
   )
   earth.add_atmosphere(height=5000 * u.km)

   seismic = project.new_simulation("waves", dimension=3, physics=earth.physics)
   mt = project.new_simulation("induction", dimension=3, physics="em")
   seismic += earth
   mt += earth
   mt += earth.geographic()

With relief, ``ocean=True`` fills negative elevations to sea level.
The sheet appears in ``earth.layers``. Only volumes get entries in
``earth.subdomains``. Without relief the uniform 3 km PREM ocean
remains an acoustic volume. The default seawater conductivity is
3.2 S/m. Change it with ``earth.layers["ocean"].conductivity``.

MT uses the electrical background below the seabed and blends into
seawater over the first 100 m above it. Thin water columns can therefore
have reduced conductance. Check convergence of your observable with mesh
resolution. The atmosphere adds a vacuum shell.

Implicit seismic jobs on a spherical Earth use a pressure-release sheet
with four radial pressure modes. Change ``earth.layers["ocean"].modes``
from 1 to 16 to check convergence. Use a free surface and an implicit
integrator such as Newmark. Specify seabed points using depth equal to
minus the solid elevation returned by ``earth.topography(...)``.
The sheet supports a static sea level and excludes Cartesian PML.
Both paths require a solver with radial water support.

During seismic mesh adaptation, a wet seabed face uses the shorter of
the local solid and water wavelengths along the face. For example,
``sim.mesh.set_adapt(order=3, epw=1, f_adapt=0.12 * u.Hz)`` gives a
water target of about 12.1 km for the PREM sound speed of 1450 m/s.
Rock controls the radial spacing by default. Ordinary mesh balancing can
refine nearby elements. The mode count controls resolution within
each water column. Check narrow channels against the adapted mesh
because a coarse face can miss a submerged patch between samples.

To include the dispersive seabed wave, use
``sim.mesh.set_adapt(order=3, epw=1, f_adapt=0.12 * u.Hz, scholte=True)``.
At each wet sample, the solver estimates the fundamental phase speed for a
pressure-release water column over a locally flat, isotropic elastic
half-space. It uses the local water depth and material properties at the
adaptation frequency. The mode adds a wavelength target along the bed and
a decay-length target into the underlying rock. A shorter water or rock
wavelength still takes precedence. To grade only along the bed, pass
``scholte={"enabled": True, "normal": {"h0": 0}}``. Check convergence
separately for strongly layered beds and for the number of pressure modes.
See `Ball et al. (2016), Appendix B <https://doi.org/10.1093/gji/ggw110>`_.

Inspect the Maxwell mesh layout with
``earth.for_physics("em").root_count()``. Save the editable shared model with
``earth.to_fs()``. A simulation stores its active material view.

The supplied conductivity comes from
`Püthe et al. (2015), Table 2 <https://doi.org/10.1093/gji/ggv407>`_.
To replace it, supply a scalar or an xarray DataArray. An override applies
only to its layer. A shared RBF inclusion overrides its host locally.
One layer can have one electrical blend, including a seafloor blend.

.. code-block:: python

   earth.conductivity = fs.DataArray(
       [0.01, 0.03, 0.1] * u.S / u.m,
       dims="depth",
       coords={"depth": [0, 20, 100] * u.km},
       attrs={"interpolation": "floor"},
   )
   earth.layers["upper_crust"].conductivity = 0.002 * u.S / u.m

Spatial interpolation
~~~~~~~~~~~~~~~~~~~~~

The ``interpolation`` attribute controls FrequenSolve sampling. An ordinary
xarray call to ``.interp()`` still follows xarray's own arguments. A string
applies to all spatial axes. A mapping such as
``{"depth": "floor", "longitude": "bezier"}`` sets individual rules.
Unspecified axes are linear. Time interpolation remains linear.

* ``floor`` uses the greatest coordinate at or below the query (interval tops).
* ``ceiling`` uses the least coordinate at or above the query (interval bottoms).
* ``nearest`` chooses the closest coordinate, breaking ties toward the lower one.
* ``linear`` and ``bezier`` interpolate between successive samples.

Coordinates must be strictly increasing or decreasing. Exact knots take
their stored values. Endpoints extend beyond the sampled range. Step axes
have zero spatial derivative in the solver. Property samples do not add
mesh interfaces. Define layers wherever a boundary must be meshed.

Station frames
~~~~~~~~~~~~~~

For a field array in Earth-centred Cartesian axes, supply station rows in
longitude, latitude order. The optional third column is depth. One event
supports local fields. A full transfer requires two independent horizontal
polarizations at the same frequency.

.. code-block:: python

   sites = [[-1.183, 60.138], [-4.484, 50.995]]
   local = em.local_fields(fields, stations=sites, simulation=mt, system="geo")
   response = em.MTResponse(
       paired_fields, frequency_hz=1/3600, dimension=3,
       stations=sites, simulation=mt, system="geo",
       components=("north", "east", "down"),
   )

The same station arguments apply to ``em.MTObjective``. Its pullback
returns sensitivities in the original Cartesian field channels.

.. automodule:: frequensolve.model.earth
   :members:
   :show-inheritance:
   :noindex:

.. automodule:: frequensolve.model.topography
   :members:
   :noindex:

Elastic stiffness and orientation
---------------------------------

A constant stiffness can be a symmetric 6 by 6 matrix or a Cartesian
3 by 3 by 3 by 3 array with minor and major symmetry. The solver uses
engineering shear strain and index order xx, yy, zz, yz, xz, xy. Give
pressure units explicitly or use the project's pressure defaults.

.. code-block:: python

   import numpy as np
   import frequensolve as fs

   C = np.diag([79., 74., 76., 21., 22., 23.])
   C[0, 1] = C[1, 0] = 32.
   C[0, 2] = C[2, 0] = 30.
   C[1, 2] = C[2, 1] = 31.
   rock = fs.EarthModel()
   rock.add_layer(
       name="fabric", bottom=30, physics="elastic:orthorhombic",
       properties=dict(rho=2700 * fs.ureg.kg / fs.ureg.m**3, stiffness=C * fs.ureg.GPa),
       orientation=fs.Orientation(azimuth=25 * fs.ureg.deg, tilt=10 * fs.ureg.deg),
   )

Use ``physics="elastic:anisotropic"`` for all 21 independent entries. The
orthorhombic subset uses the six diagonal terms plus c12, c13 and c23.
The matrix must be positive definite. Direct stiffness is lossless.
To assign a spatial field or inversion control, use named components such
as ``c11`` in the properties mapping. The converters below return mappings
you can unpack alongside density. Orientation angles can also vary in space.
``orientation="radial"`` aligns local z with the outward reference normal.

.. automodule:: frequensolve.model.stiffness
   :members: Orientation, Stiffness
   :noindex:

Constructed volumes
-------------------

.. automodule:: frequensolve.model.builder
   :members: ModelBuilder, Region
   :noindex:

Attenuation Configuration
-------------------------

.. automodule:: frequensolve.model.attenuation
   :members:
   :show-inheritance:
   :noindex:

Properties
----------

.. automodule:: frequensolve.model.property
   :members:
   :show-inheritance:
   :noindex:

Dispersion
----------

.. automodule:: frequensolve.model.dispersion
   :members:
   :show-inheritance:
   :noindex:

Control Parameterizations
-------------------------

.. automodule:: frequensolve.model.parameterization
   :members:
   :show-inheritance:
   :noindex:

Implicit Geometry
-----------------

.. automodule:: frequensolve.model.implicit_geometry
   :members:
   :show-inheritance:
   :noindex:

Layered Model
-------------

.. automodule:: frequensolve.model.layered.model
   :members:
   :show-inheritance:
   :noindex:

Layered Authoring Methods
-------------------------

.. automodule:: frequensolve.model.layered.authoring
   :members:
   :show-inheritance:
   :noindex:

Layered Sampling Methods
------------------------

.. automodule:: frequensolve.model.layered.sampling
   :members:
   :show-inheritance:
   :noindex:

Layered Surfaces And Layers
---------------------------

.. automodule:: frequensolve.model.layered.surfaces
   :members:
   :show-inheritance:
   :noindex:

Borehole API
------------

.. automodule:: frequensolve.model.layered.borehole
   :members:
   :show-inheritance:
   :noindex:
