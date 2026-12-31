Presets
========

Use ``fs.presets.models`` for an editable simulation model. If you want to
change one field first, get it from ``fs.presets.properties``. Geographic
surfaces live in ``fs.presets.topography``. Each call gives you an independent
object.

Folded sedimentary layers
-------------------------

Start with a 2D acoustic model of a marine survey area. The preset defines
the water and sediment layers, their densities and the velocity field.
You choose the acquisition, mesh and boundary conditions.

.. code-block:: python

   import frequensolve as fs

   model = fs.presets.models.folded_layers()
   model.plot("vp", aspect="equal")

For inversion, smooth the sediment velocity before constructing the starting
model. The default section has 5 m spacing along both axes. Its dimensions
are depth and horizontal distance, in that order. The filter below smooths
over 60 m vertically and 160 m horizontally.

.. code-block:: python

   from scipy.ndimage import gaussian_filter

   vp = fs.presets.properties.folded_layers_vp()
   smooth = vp.copy(data=gaussian_filter(vp.values, sigma=(12, 32)))

   truth = fs.presets.models.folded_layers(vp=vp)
   start = fs.presets.models.folded_layers(vp=smooth)

The property preset extends the beds to the top of the grid so the filter
can operate across the seabed. Both models then place 100 m of water above
the sediment. Passing ``vp=`` skips the default velocity provider. A replacement
field must cover the sediment and carry units on the values and both axes.
See the :download:`FWI tutorial <../../tutorials/09_imaging/03_fwi.ipynb>`.

Combining PREM, relief and conductivity
---------------------------------------

Combine a radial model, a geographic surface and an electrical property.
The bundled surface includes bathymetry. Adding relief alone leaves the
crust at the seafloor. See :doc:`frequensolve.model` for ocean options.

.. code-block:: python

   from frequensolve import presets

   relief = presets.topography.earth_relief()
   earth = presets.models.prem(
       ocean=True,
       topography=relief,
       conductivity=presets.properties.puthe2015(),
   )

The Preliminary Reference Earth Model (PREM) retains its layer boundaries
and polynomial material laws. The conductivity preset returns an editable
xarray DataArray in S/m with the depth of each interval top in km. Its
``interpolation`` attribute is ``"floor"``. Assign a replacement with
``earth.conductivity = field`` or override a single layer with
``earth.layers["upper_crust"].conductivity = 0.003 * u.S / u.m``.
These presets work offline.

Volcanic island
---------------

``fs.presets.models.volcanic_island()`` builds a synthetic, 30 km deep
PREM window across the date line. Two inclined sills join beneath a
caldera with a narrow chimney. The default reservoir has Vp 4.3 km/s,
Vs 1.8 km/s and conductivity 0.5 S/m. Its density comes from the upper
crust. The same geometry applies to seismic and electrical properties.
The surface follows the land and seafloor without a water layer.

Supply a replacement mapping to change the reservoir. Omitted properties
retain their background values. For example, change only the shear speed
and conductivity relative to the host rock.

.. code-block:: python

   import frequensolve as fs

   u = fs.ureg
   island = fs.presets.models.volcanic_island(
       reservoir={"vs": 2.2 * u.km / u.s, "conductivity": 0.2 * u.S / u.m}
   )
   island.plot_section(latitude=0, property="vs", units="km/s")

To use the relief on its own, call ``fs.presets.topography.volcanic_island()``.
Call its ``plot()`` method to see a shaded elevation map. Latitude runs
from −0.25° to 0.25° and longitude from 179.75° to
180.25°. See the :download:`Earth models tutorial <../../tutorials/03_models_and_materials/06_earth_models.ipynb>`
for a simulation with the default reservoir.

Marmousi
--------

The original IFP Marmousi velocity model is available from the
`Madagascar archive <https://ahay.org/RSF/book/data/marmousi/paper.pdf>`_.
Allow the first call to download the 6.9 MB
`marmvel.hh file <https://ahay.org/data/marm/marmvel.hh>`_.

.. code-block:: python

   vp = fs.presets.properties.marmousi_vp(download=True)
   model = fs.presets.models.marmousi(vp=vp)

For the complete model in one call, use
``fs.presets.models.marmousi(download=True)``. The original 4 m grid
covers 9.2 km by 3 km. The file provides P velocity in m/s. The acoustic
model assumes constant density of 1,000 kg/m³. Use ``rho=`` to supply a
different density.

FrequenSolve verifies the file size and SHA-256 digest before caching
the file under ``$XDG_CACHE_HOME/frequensolve/presets`` (by default
``~/.cache/frequensolve/presets``). Later calls verify and reuse the cache
even with ``download=True``. Without that flag, a missing or corrupt file
raises an error and no network request is made. A saved simulation includes
the resolved field so a compute node can run it offline.

Preset API
----------

Preset models
^^^^^^^^^^^^^

.. autofunction:: frequensolve.presets.models.folded_layers

.. autofunction:: frequensolve.presets.models.marmousi

.. autofunction:: frequensolve.presets.models.prem

Preset material properties
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: frequensolve.presets.properties.folded_layers_vp

.. autofunction:: frequensolve.presets.properties.marmousi_vp

.. autofunction:: frequensolve.presets.properties.puthe2015

Preset topography
^^^^^^^^^^^^^^^^^

.. autofunction:: frequensolve.presets.topography.earth_relief
