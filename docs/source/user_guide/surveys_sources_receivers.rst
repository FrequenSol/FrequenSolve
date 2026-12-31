Surveys, Sources, and Receivers
===============================

Acquisition contains a :term:`source geometry`, optional :term:`source encoding`,
:term:`receiver groups <receiver group>`, and optional :term:`sparse survey`
layouts. Coordinates are physical global coordinates by default, or
``CoordinateValue`` objects when a named coordinate system is used.

Related tutorials:

- :download:`Receivers and DAS <../../../tutorials/05_acquisition/01_receivers_and_das.ipynb>`
  for multi-component :term:`receiver devices <receiver device>`, dense groups,
  and fiber-style strain receivers.
- :download:`Sources and mechanisms <../../../tutorials/05_acquisition/02_sources_and_mechanisms.ipynb>`
  for point forces, moment tensors, and source mechanisms.
- :download:`Moving acquisition <../../../tutorials/05_acquisition/03_moving_acquisition.ipynb>`
  for moving sources and receivers.

Calibrated airgun sources
-------------------------

``AirgunSignature`` accepts a ghost-free far-field pressure-distance signature,
not chamber pressure or an imposed pressure at the source. It lowers to the
existing acoustic ``volume_injection`` source and source-spectrum contract:

.. code-block:: python

   from frequensolve.seismic import AirgunSignature, SampledWavelet
   from frequensolve.units import ureg as u

   airgun = AirgunSignature(
       SampledWavelet(samples, dt=0.001, units="bar*m", normalization="dft"),
       ghost="excluded", water_density=1025 * u.kg / u.m**3,
   )
   acq = airgun.acquisition(
       coords=[[0.5, 0.02]], frequencies=[1, 1.5, 2, 2.5, 3],
   )

Add receivers and source encoding to ``acq`` normally. Each source injects the
airgun's total volume rate. A plain 2D simulation spreads it over the
simulation's ``line_length`` (default 1 m; see
:ref:`simulation dimensions <user-guide-simulation-dimensions>`), for example
``project.new_simulation(..., dimension=2, line_length=100 * u.m)``. This does
not equate 2D line-source spreading with a 3D airgun at every range. These sources currently require acoustic physics and
frequency-domain/frequency-synthesis jobs.

To calibrate a synthetic shape, use ``AirgunSignature.from_wavelet(shape,
strength=10*u.bar*u.m, measure="peak_to_peak", ghost="excluded")`` with a
dimensionless ``SampledWavelet``. ``measure="peak"`` means maximum absolute
sample. There is no implicit wavelet normalization. ``dft`` matches Sauce's
sampled-data transform; ``integral`` multiplies by the time step and must match
the transform convention of the observations.

The monopole conversion is ``Q(f)=4*pi*S(f)/(rho*2*pi*i*f)`` and supports
nonpositive imaginary frequencies and the analytic first frequency derivative.
Zero complex frequency is rejected. The supplied signature must exclude the
source ghost; deghost measured signatures and remove the measurement propagation
delay before conversion so the clock is source-relative. Array directivity
and airgun bubble dynamics are not inferred from a single signature.

Survey Receivers
----------------

A :term:`receiver device` owns one or more :term:`components <component>`.
Device names are optional; the receiver group name is the public survey
identifier. For a hydrophone, map the recorded component name to the field
it measures. The key ``p`` is the name to request when reading traces.

.. code-block:: python

   hydrophone = fs.ReceiverNode(components={"p": "pressure"})

Use ``add_component`` or a list of ``ReceiverComponent`` objects when specifying
directions, units or instrument responses.

.. code-block:: python

   node = fs.ReceiverNode()
   node.add_component(name="v_z", field="velocity", direction=[0.0, 1.0])
   node.add_component(name="p", field="pressure")

   acq.add_receiver_group(
       name="surface",
       device=node,
       coords=[[x, 0.05] for x in np.linspace(0.1, 0.9, 81)],
   )

Supported fields depend on physics:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Physics
     - Common fields
   * - Acoustic
     - ``pressure``, ``velocity``
   * - Elastic
     - ``velocity``, ``displacement``, ``stress``, ``strain``, ``pressure``
   * - Poroelastic
     - ``velocity``, ``fluid_flux``, ``stress``, ``pressure``, ``strain``, ``displacement``, ``fluid_displacement``

For Cartesian elastic and coupled surveys, a receiver such as
``fs.ReceiverComponent(name="uz", field="displacement", direction=[0, 1], units="m")``
samples solid motion. The qualified name ``elastic:displacement`` selects the
same field. Use pressure or particle velocity in the fluid. The acoustic
receiver registry does not expose particle displacement. Receiver support
is independent of the fields available to a volume writer.

Radial and tangential receivers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A named coordinate axis follows the receiver position. For a ring in the
2D x–z plane, centre a cylindrical frame on the source. With its local x
axis pointing east and y axis pointing up, positive angles run
counterclockwise from the right on a depth plot.

.. code-block:: python

   polar = fs.CoordinateSystem.cylindrical(
       "polar", origin=source_point, axis_alignment={"x": "east", "y": "up"}
   )
   sim.add_coordinate_system(polar)
   ring = fs.ReceiverNode()
   ring.add_component("radial", "velocity", direction=polar.r)
   ring.add_component("tangential", "velocity", direction=polar.theta)
   coords = fs.CoordsArray(
       coordinates=[[400, angle] for angle in range(0, 360, 5)],
       units=["m", "deg"],
       system=polar,
   )
   acq.add_receiver_group("ring", ring, coords=coords)

The radial channel is positive outward. The tangential channel is positive
in the direction of increasing angle. Both measure total velocity here.
For separate P and S waves, use ``p_velocity`` and ``s_velocity`` with the
same directions, as in tutorial 5.2. The frame stays centred on its
declared origin for every shot.

Surface and geographic receivers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a geophone follows the ground, use the same surface to place the
station and orient its channels. The solver evaluates the directions at
each receiver. For the 2D hill in tutorial 3.4, positive normal motion
points into the ground and positive tangential motion follows increasing x.

.. code-block:: python

   ground = sim.model_surface("topography", normal="down")
   geophone = fs.ReceiverNode()
   geophone.add_component("vn", "velocity", direction=ground.normal)
   geophone.add_component("vt", "velocity", direction=ground.tangent)
   acq.add_receiver_group("surface", geophone, coords=ground.on(line_x))

The default ``normal="up"`` points out of the ground. In 3D,
``ground.tangent_x`` is the same as ``ground.tangent``, the projection of the
local x axis onto the surface. The other tangent, ``ground.tangent_y``, is
the cross product of the normal with the first tangent. Reversing the
normal also reverses this second tangent.

Use the frame's direction properties when the frame is already registered
on the simulation.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Frame
     - Receiver directions
   * - Cartesian
     - ``local.x``, ``local.y``, ``local.z``
   * - Cylindrical
     - ``polar.r``, ``polar.theta``, ``polar.z``
   * - Spherical
     - ``sphere.r``, ``sphere.theta`` (azimuth), ``sphere.phi`` (polar angle)
   * - Geographic
     - ``geo.east``, ``geo.north``, ``geo.down``, ``geo.up``

Geographic points use longitude, latitude and depth. For a vertical
geophone, choose ``geo.up`` for positive motion away from the Earth's centre
or ``geo.down`` for positive motion toward it. Both directions follow the
local vertical at each station.

.. code-block:: python

   geo = fs.CoordinateSystem.geographic("stations")
   sim.add_coordinate_system(geo)
   geophone = fs.ReceiverNode()
   geophone.add_component("vu", "velocity", direction=geo.up)

Typed Fields and Material Expressions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Physics namespaces expose symbolic quantities as attributes:
``fs.physics.acoustic()``, ``fs.physics.elastic()``,
``fs.physics.coupled()``, ``fs.physics.poroelastic()``, and
``fs.physics.electromagnetic()``.
Fields and materials carry units and tensor shape; values resolve against the
simulation at receiver locations. Select components with ``velocity.z``,
``strain.xx``, or ``strain["x", "z"]``. Use ``.to("MPa")`` for output units.

.. code-block:: python

   acoustic = fs.physics.acoustic()
   elastic = fs.physics.elastic()
   momentum = elastic.materials.rho * elastic.fields.velocity
   strain = elastic.materials.compliance @ elastic.fields.stress
   acq.add_receiver_group("momentum", momentum, coords=coords, domain="solid")
   acq.add_receiver_group("strain_xx", strain.xx, coords=coords, domain="solid")

Typed quantities can also be added to a reusable receiver device:

.. code-block:: python

   device = fs.ReceiverNode(name="pv")
   device.add_component("pressure", acoustic.fields.pressure)
   device.add_component("velocity", acoustic.fields.velocity)
   acq.add_receiver_group("pv", device, coords=coords, domain="water")

   derived = fs.ReceiverNode(name="derived")
   derived.add_component("momentum", momentum)
   derived.add_component("strain_xz", strain.xz)
   acq.add_receiver_group("derived", derived, coords=coords, domain="solid")

Device vector and tensor components expand to names such as ``velocity.x``,
``velocity.z``, and ``strain.xz``. Scalars keep their authored name. Typed vectors
also accept constant numeric ``direction`` vectors for a single projected
measurement. String field names remain supported. A group resolves a copy of
its device, so the authored expressions remain available when reusing the device.

Acoustic and elastic fields request physics-qualified plans, such as
``acoustic:pressure`` and ``elastic:velocity_all``. A support-aware Sauce backend
averages each channel over only the mapped elements where its physics is active,
using the same weights for adjoint injection and receiver derivatives. Valid zero
values still count; eligibility comes from the plan's physics mask.
Normalization applies to the resulting channel's support, rather than separately
to each child of an expression. Arithmetic combining acoustic-qualified and
elastic-qualified fields is rejected by the SDK. Record those fields as separate
components. Likewise, generic fields with different support should be recorded
separately before combining their sampled values.

.. code-block:: python

   device = fs.ReceiverNode(name="obn_device")
   device.add_component("pressure", acoustic.fields.pressure)
   device.add_component("velocity", elastic.fields.velocity)
   acq.add_receiver_group("OBN", device, coords=interface_coords)

Omit the group domain here so both interface sides remain mapped. A group domain
restricts all components: ``domain="solid"`` excludes fluid elements, so acoustic
pressure is zero there. A channel with no compatible mapped element remains zero.
Older backends average masked zeros into interface measurements and dilute them.

For generic fields that route to the active physics, use ``fs.physics.coupled()``:

.. code-block:: python

   coupled = fs.physics.coupled()
   device = fs.ReceiverNode(name="pv")
   device.add_component("pressure", coupled.fields.pressure)
   device.add_component("velocity", coupled.fields.velocity)
   acq.add_receiver_group("pv", device, coords=coords)

Generic pressure is fluid pressure or solid negative mean normal stress. Generic
velocity and stress use the active acoustic/elastic plans; generic strain and
displacement retain the backend's elastic-only definitions. Generic interface
fields average their supported values from both sides. Common scalar properties,
such as ``coupled.materials.rho`` and ``coupled.materials.Sp``, can scale fields;
material-dependent sampling still requires an unambiguous material layer.
Shared scalar properties are local references regardless of namespace:
``elastic.materials.rho * acoustic.fields.velocity`` can sample density and
velocity in an acoustic layer. The factory name does not select a material side.
Material references address active authored properties; they do not implicitly
convert between material parameterizations. For pressure slowness in a model
authored with ``Vp``, use ``1 / acoustic.materials.vp.on(domain="water")``.
Use ``acoustic.materials.Sp.on(domain="water")`` when ``Sp`` is authored directly.
At a fluid--solid interface, select the material side independently of field
support with ``.on(domain=...)``:

.. code-block:: python

   rho_water = acoustic.materials.rho.on(domain="water")
   rho_solid = elastic.materials.rho.on(domain="solid")
   compliance = elastic.materials.compliance.on(domain="solid")
   device.add_component("fluid_momentum", rho_water * acoustic.fields.velocity)
   device.add_component("strain_xz", (compliance @ elastic.fields.stress).xz)
   acq.add_receiver_group("derived", device, coords=interface_coords)

The selector accepts a material subdomain name or positive mesh block ID. It
samples that material at the receiver coordinates without changing the field's
support. The selected domain must contain the receiver point; missing sides raise
an error. No material averaging or extrapolation is implied. A group domain
restricts field sampling, while explicit material selectors bind independently.
Omit the group domain when measuring fields from both sides in one device.
Each material reference retains its selector through arithmetic. Calling
``.on()`` on a compound material expression replaces every reference's selector.
Unselected material references require an unambiguous mapped material layer.
Constitutive tensors require an elastic selected material and retain their
Mandel representation.

``.on()`` chooses the material side; receiver responses still sample the current
model. Wavefield sampling, wavefield adjoints and frequency derivatives are
supported. Full model derivatives that request the direct material tangent of a
selected receiver response are currently unsupported and raise an error. Existing
unselected response material derivatives remain available. For model inversion,
retain measured pressure/velocity channels and use selected materials in fixed
objective weights instead. Material dependencies are written only when requested
in ``materials=``.
In 2.5D, generic full velocity and stress lack a common acoustic/elastic shape;
select ``coupled.fields.velocity.x`` or ``.z``, or use physics-qualified fields.

A full vector or symmetric tensor records all its independent components;
a selected entry records one. For multiple quantities in one group, pass a
mapping such as ``{"pressure": acoustic.fields.pressure,
"momentum": acoustic.materials.rho * acoustic.fields.velocity}``.
Labels are ``x,z`` and ``xx,zz,xz`` in Cartesian 2D, or ``x,y,z`` and
``xx,yy,zz,yz,xz,xy`` in 3D. Coupled group labels include the quantity name,
for example ``momentum.z``. Simulation export resolves dimensions; standalone
authoring may supply ``dimension=2`` or ``dimension=3`` to the factory.

``*`` permits scalar material scaling, ``+``/``-`` combine compatible
expressions, and ``@`` applies elastic compliance or stiffness to a symmetric
field tensor. Expressions remain linear in wavefields. Symmetric tensor
intermediates use Mandel packing; public shear entries are physical values.
Tensor expressions currently require Cartesian 2D or 3D. Constitutive component
selection and general nonlinear wavefield products are not supported.

Only registered channels are written. To record source-independent material
diagnostics explicitly, use ``materials={"rho": elastic.materials.rho,
"S": elastic.materials.compliance}`` on the receiver group. Compliance diagnostics
use Mandel matrices in the ``<receiver_group>_properties`` HDF5 dataset.
Internal compliance dependencies are never automatically
written. Material-only outputs use this diagnostics path, which preserves
source-independent physical values. Material diagnostics currently require
dense sampling; ordinary expression channels also support sparse sampling. ``domain`` accepts a numeric
mesh block ID or an exact, unique material layer name; interface material
sampling needs an explicit side.

The poroelastic namespace initially exposes velocity, fluid flux, stress, and
pressure with scalar frame/fluid properties. Elastic constitutive tensors are
available through the elastic namespace. Electromagnetic quantities retain the
solver's existing field-unit conventions. In single precision, the existing
automatic electromagnetic scaling can overflow material/field products; explicit
unit scales or ``disable_scaling=True`` may be needed. Availability is checked against
the selected native formulation. This API requires an expression-aware Sauce
backend; older backends cannot consume expression-bearing receiver components.

Physical and Encoded Receiver Arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ReceiverArray`` places a physical array of receiver nodes around every
coordinate in a receiver group. Offsets stay compact in the acquisition JSON;
Sauce expands them when it maps receiver points:

.. code-block:: python

   device = fs.ReceiverArray(
       components=[fs.ReceiverComponent(name="pressure", field="pressure")],
       offsets=[[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]],
       offset_units="m",
       reduction="mean",
   )
   acq.add_receiver_group("surface", device, coords=receiver_coordinates)

Use ``reduction="sum"`` to sum the physical nodes or ``"none"`` to retain
every expanded node. ``ReceiverNodeArray`` remains as a deprecated loading shim
and new files always use ``ReceiverArray``.

``EncodedReceiver`` evaluates independently weighted responses on one fixed
receiver geometry. Complex coefficients are conjugated conveniently for
frequency-domain time reversal and are written to the simulation HDF5 input
store, not embedded in JSON or receiver metadata. Its weight tensor is ordered
as ``(encoding, component, receiver)``:

.. code-block:: python

   array = fs.EncodedReceiver(
       reduction="sum",
       components=[
           fs.ReceiverComponent(name="vx", field="velocity", direction=[1, 0]),
           fs.ReceiverComponent(name="vz", field="velocity", direction=[0, 1]),
       ],
       encoding_names=["focus_a", "focus_b"],
       weights=np.stack([response_at_target_a, response_at_target_b]),
   ).time_reversed()
   acq.add_receiver_group("surface", array, coords=receiver_coordinates)

Each target response above has shape ``(component, receiver)``. The resulting
channels are named ``focus_a:vx``, ``focus_a:vz``, and so on. For a scalar
device, ``(encoding, receiver)`` is accepted as a convenience. For split
real/imaginary weights over a single receiver, use the explicit shape
``(encoding, 1, 1, 2)``. A real ``(encoding, 1, 2)`` tensor means two receivers;
this shape is otherwise ambiguous.

Use ``reduction="mean"`` for normalized encoding or ``"none"`` to retain one
trace per receiver point. The bulk tensor path is preferred for production: it
uses vectorized validation, streams real/imaginary blocks to HDF5, and
``time_reversed()`` does not copy authored tensors. External weight tables must
be conjugated before they are attached. ``add_encoding(...)`` is a
convenient incremental builder. Base component descriptors occur only once;
large explicit encoding-name lists are also moved to HDF5 to keep acquisition
metadata small.

Acquisition-owned HDF5 payloads use separate ``file`` and ``dataset`` fields.
The older ``file:dataset`` locator is accepted when loading existing receiver
coordinate definitions, but new exports do not produce it. An existing weight
table can be attached with ``ReceiverWeightTable`` without loading or copying
its values in Python. Interim files that used a weighted ``ReceiverArray`` are
accepted by both FrequenSolve and Sauce, but new exports use
``EncodedReceiver``.

DAS
---

``ReceiverFiber`` represents a fiber-style receiver. ``gauge_length`` is the
:term:`DAS` :term:`gauge length`, ``channel_spacing`` is the
:term:`channel spacing` between reported channels and defaults to
``gauge_length``, and ``sample_spacing`` controls the :term:`sample spacing`
used along the gauge. If ``sample_spacing`` is omitted,
``points_per_gauge`` may be used instead. Helical fiber response adds
``radius`` and exactly one of ``angle`` or ``pitch``. ``angle`` is the winding
angle from the cable axis and must be strictly between 0 and 90 degrees. Plain
angle values are degrees, and angular :term:`Pint` quantities may use degrees
or radians. Length-like DAS fields accept Pint quantities, or bare numbers in
the simulation's default length.

.. code-block:: python

   u = fs.ureg

   das = fs.ReceiverFiber(
       gauge_length=10 * u.m,
       channel_spacing=10 * u.m,
       sample_spacing=2 * u.m,
       radius=2 * u.cm,
       angle=60 * u.deg,
   )
   das.add_component(name="eps_tt", field="strain", direction=[1.0, 0.0])

Use ``field="strain_rate"`` (or ``"strain-rate"``) to measure the time derivative of strain, with
default output units ``1/s``. ``field="strain"`` remains dimensionless strain;
choosing a fiber device does not implicitly differentiate the response.

.. code-block:: python

   das = fs.ReceiverFiber(
       gauge_length = 23.93 * u.m,
       points_per_gauge = 129,
       coordinate_mode = "gauge_centers",
   )
   das.add_component(name = "strain_rate", field = "strain_rate")

The fiber uses the local cable tangent and its usual gauge averaging for both
quantities. Point and array receivers also accept ``strain_rate``;
``elastic:strain_rate`` and component names such as ``strain_rate_xx`` are
supported. These are native Sauce receiver fields: frequency-domain jobs
apply ``i*omega`` to strain, and transient jobs sample the accepted rate state.
FrequenSolve exports ``strain_rate`` directly; use a solver build with native
strain-rate receiver support. Sauce also accepts the hyphenated spelling in
handwritten job inputs.
Match the observed data's units when choosing between strain and strain rate.

For measured channel locations with nonuniform spacing, use
``coordinate_mode="gauge_centers"`` and supply those locations as the receiver
group's coordinates in cable order. The native backend reconstructs the plain
cable through the centers, extends endpoint tangents by half a gauge, and
averages axial strain around each center. This mode requires at least two
centers and omits ``channel_spacing`` and helical parameters. A field of
``"elastic:strain"`` without an explicit direction follows the cable tangent.

.. code-block:: python

   das = fs.ReceiverFiber(
       gauge_length=23.93 * u.m,
       points_per_gauge=129,
       coordinate_mode="gauge_centers",
       components=[fs.ReceiverComponent(name="strain", field="elastic:strain")],
   )
   acquisition.add_receiver_group(name="das", device=das, coords=centers, domain=2)

Survey Sources
--------------

Use ``kind="force"`` for a point force. Supply a unit vector for the
direction and a force for the amplitude. This example applies 20 kN along
the positive z axis in a 2D model.

.. code-block:: python

   survey = fs.Acquisition()
   survey.add_sources(
       kind="force",
       coords=[[0.6, 0.02]] * fs.ureg.km,
       direction=[0, 1],
       amplitude=20 * fs.ureg.kN,
   )

``kind="vector"`` remains a compatibility alias. The SDK preserves the
spelling you supply when exporting the acquisition. Use the alias when
targeting an older solver that only accepts ``vector``.

Other point source kinds include ``scalar``, ``tensor``, ``monopole`` and
``dipole``. ``SourceGeometry`` describes physical source points. When
``source_encoding`` is omitted, each point is one identity :term:`source field`.
``SourceEncoding.named`` can instead combine named points into sparse fields:

.. code-block:: python

   geometry = fs.SourceGeometry.points(
       kind="scalar",
       coords=[[0.25, 0.05], [0.75, 0.05], [0.45, 0.08], [0.55, 0.08]],
       names=["left", "right", "pair_pos", "pair_neg"],
   )
   encoding = fs.SourceEncoding.named({
       "left": {"left": 1.0},
       "right": {"right": 1.0},
       "difference": {"pair_pos": 1.0, "pair_neg": -1.0},
   })
   acq = fs.Acquisition(
       source_geometry=geometry,
       source_encoding=encoding,
   )

For dense complex arrays, weights have encoding-major shape
``(n_encoded, n_source)``: each row describes one encoded source over the
physical source points. This matches encoded-receiver weights and the
field-major solver storage. Saved simulations move them into HDF5
automatically; the inline JSON form is retained only for small
direct-serialization examples.
Forward responses can be time-reversed while installing the encoding:

.. code-block:: python

   acq.encode_sources(
       responses_at_target,
       names=["focus"],
       conjugate=True,
   )

Frequency-dependent weights have shape
``(n_frequency, n_encoded, n_source)``. Passing the matching physical
frequency axis stores one chunked HDF5 tensor and lets each Sauce task read
only its slice:

.. code-block:: python

   acq.encode_sources(
       frequency_codes,
       frequencies=[2.0, 2.5, 3.0],
       names=["blend_1", "blend_2"],
   )

Large homogeneous source catalogs, dense source encodings, and large inline
sparse surveys are externalized automatically when a simulation is saved. The
JSON retains only compact HDF5 references; custom source and encoded-field
names are stored in HDF5 only when they differ from generated defaults.
Source-encoding ``reference_coordinates`` are deprecated: physical source
geometry and the simulation coordinate system are the authoritative location
description.

Use ``acq.source_point_count()`` for physical geometry size and
``acq.source_field_count()`` for the number of solver RHS fields. New code
should use ``add_sources()``, ``add_encoded_source()``, and
``source_encoding``. A small compatibility shim still accepts the deprecated
``source_groups``, ``add_source_group()``, and ``add_compound_source()`` APIs;
they are never serialized. Legacy untagged and ``fs-acquisition-1`` payloads
are migrated on input and always re-exported as ``fs-acquisition-2``.
The solver chooses efficient internal :term:`source batches <source batching>`
automatically.

Source Amplitudes
~~~~~~~~~~~~~~~~~

.. important::

   Acoustic/coupled ``scalar`` now means ``pressure_monopole``: its physical
   strength is in m³/s², with a default of 1 m³/s². To retain the former
   moment-source loading and N·m amplitude, use ``kind="isotropic_moment"``
   (or the legacy ``monopole`` spelling). Elastic ``scalar`` remains a moment
   source. Check source kind and units when migrating acoustic simulations.

``amplitude`` follows the Sauce ``fs-acquisition-2`` source-basis contract.
Without a physical strength, a source uses its kind's default strength:

- ``force`` sources default to 1e6 N.
- Opt-in acoustic ``volume_injection``: volume injection rate, 1 m³/s in every
  dimension.
- Acoustic/coupled ``scalar`` and ``pressure_monopole``: 1 m³/s².
- Elastic ``scalar``, explicit ``isotropic_moment``, legacy ``monopole``,
  ``gradient``, ``dipole`` and ``tensor``: 1e9 N·m.

These are point strengths in every dimension. A plain 2D simulation spreads each
one over its ``line_length`` L. The default of 1 m gives a line rate of 1 m²/s
for a 1 m³/s volume rate and a line force of 250 kN/m for a 250 kN force.
Set ``line_length=1 * fs.ureg.km`` to spread the same total force over 1 km,
giving 250 N/m. See
:ref:`simulation dimensions <user-guide-simulation-dimensions>` for the relation
between 2D and 3D traces.

The default scales the direction or mechanism, so a force direction of length 2
gives 2e6 N. A plain number is a dimensionless multiplier. It scales explicit
unit-bearing direction components when present; otherwise it scales the default
strength, so ``amplitude=3.0`` on a ``volume_injection`` source gives 3 m³/s. A Pint quantity
or explicit ``value``/``units`` mapping is an exact physical source strength:

.. code-block:: python

   u = fs.ureg

   acoustic = fs.Acquisition()
   acoustic.add_sources(
       kind="volume_injection",
       coords=[[0.5, 0.05]],
       amplitude=1.0 * u.m**3 / u.s,
   )

   elastic = fs.Acquisition()
   elastic.add_sources(
       kind="force",
       coords=[[0.5, 0.05]],
       direction=[0.0, 1.0],
       amplitude=20.0 * u.kN,
   )

Vector amplitudes have force dimensions, conventionally ``N``. Explicit acoustic
``volume_injection`` amplitudes are volume rates; acoustic/coupled ``scalar``
amplitudes use ``m^3/s^2``. Explicit ``isotropic_moment`` and legacy ``monopole``
retain ``N*m``. If a direction already contains physical units, use a dimensionless
top-level amplitude; Sauce rejects simultaneous physical units on both the
direction and amplitude. Physical strength belongs to ``source_geometry``;
``source_encoding`` coefficients remain dimensionless complex multipliers.

For ``volume_injection``, signatures describe the volume rate Q(t), not measured
pressure. Sauce loads Q in the pressure–velocity equations and iωQ in the frequency-domain
pressure equation, using the exp(+iωt) convention. No source-density division is
applied. The reciprocal measurement for a unit volume-injection source is pressure::

   pressure = acoustic.source_geometry.reciprocal_receiver(physics="acoustic")
   hydrophone = fs.ReceiverNode(name="hydrophone", components=[pressure])

``PointSource.reciprocal_receiver`` provides the same component for one explicitly
typed source. These helpers define ideal measurements; they do not swap survey
geometry, copy source signatures or instrument transfer functions, or run a
reciprocal simulation. ``response`` remains unused.

Volumetric injection is explicitly opt-in. Explicit ``isotropic_moment`` and
legacy ``monopole`` retain their moment-source units and loading behavior. The pressure reciprocal helper requires ``volume_injection``;
it does not reinterpret legacy sources. The new kind requires an updated Sauce
build and is supported for ``physics="acoustic"`` only.
For volume injection, transient acoustic pressure loads the analytic time
derivative of smooth source signatures. A step volume-rate signature is rejected because its derivative is
an impulse. Fresh volume-injection transient runs require an initially quiet signature
(value and first derivative below 1e-8 of their characteristic scales); delay a
Gaussian or Ricker pulse sufficiently, or start the run earlier.

The same amplitude forms are accepted by :class:`frequensolve.PointSource` and
inside the ``defaults`` mapping for inline, HDF5, and SPS source geometries.

Traces are responses to this physical strength, not to a unit source. Trace
reads record it in ``source_strength``, ``source_strength_units`` and
``source_strength_origin``; see :doc:`traces_paraview_outputs`.

Writing SPS survey files
------------------------

Use ``Survey.to_sps`` to share a Cartesian acquisition as source, receiver and
relation files. This spread records receivers within 600 m of each shot.
Channels restart at one for each shot, in receiver order.

.. code-block:: python

   spread = fs.Survey.offset_domain(
       sources=[[0, 10], [1000, 10]],
       receivers=[[0, 50], [500, 50], [1000, 50]],
       units="m",
       max=600 * fs.ureg.m,
   )
   paths = spread.to_sps("line", field_records=[101, 102])
   survey = fs.Survey.from_sps(*paths, units="m")

The returned paths are ``line.s``, ``line.r`` and ``line.x``. Export uses metres by
default and rounds coordinates to a tenth of the output unit. Supply both
catalogs in the same Cartesian frame. The final coordinate keeps its sign
and is written as elevation with zero point depth. For 3D, pass
``dimension=3`` when reading the files.

Export assigns source and receiver IDs as station numbers on lines 1 and 2.
Reimport assigns IDs in file order. Existing relations keep their field
records and channels, but original line names and station labels are not
preserved. Use the imported survey for
:doc:`SEG-Y trace matching <traces_paraview_outputs>`.

Sparse Survey Layouts
---------------------

:term:`Dense surveys <dense survey>` evaluate all source/receiver/component
combinations. :term:`Sparse surveys <sparse survey>` select a subset or define
rules such as offset windows:

.. code-block:: python

   survey = fs.SparseSurvey.offset_domain(
       "near_offsets",
       min=0.0,
       max=0.35,
       metric="horizontal",
   )

   acq = fs.Acquisition()
   acq.add_sources(kind="scalar", coords=sources)
   acq.add_sparse_receiver_group(
       "near_offsets",
       node,
       coords=receivers,
       survey=survey,
   )

Use ``SparseSurvey.from_product(...)`` or ``SparseSurvey.from_pairs(...)`` when
explicit :term:`trace` pairs are easier to define directly. Sparse survey inputs should
describe public trace identity: source ids, receiver ids, component names, and
weights. Internal sample maps and point ranges are runtime details and should
not be authored directly.

Both factories build a columnar ``SparseTraceTable`` and write its NumPy
columns directly to HDF5 for production-sized surveys. Existing column arrays
can be attached without constructing one ``SparseTrace`` per row:

.. code-block:: python

   table = fs.SparseTraceTable(
       source_id=source_ids,
       receiver_id=receiver_ids,
       receiver_position_id=receiver_position_ids,
       component=components,
   )
   survey = fs.SparseSurvey.from_table("selected_traces", table)

Custom ``EvalSample`` and ``TraceSample`` tables are unsupported because Sauce
currently does not consume them. Older JSON containing ``eval_samples`` or
``trace_samples`` is rejected with a migration error; remove those tables and
express receiver geometry and sampling through supported receiver-group APIs.
Large supported trace catalogs continue to be packed into HDF5 automatically.

Acoustic pressure-wavelet sources
---------------------------------

For a wavelet applied directly to the acoustic pressure equation, use
``acq.add_sources(kind="pressure_monopole", coords=coords)`` or
``SourceGeometry.pressure_monopole(coords)``. Physical amplitudes use
``m^3/s^2`` and default to 1. The wavelet is not differentiated in transient
Galerkin. A Ricker produces a Ricker-shaped direct pressure arrival in a
homogeneous 3D medium, including an on-axis axisymmetric source; planar 2D
propagation and heterogeneous media may alter the received shape. Planar 2D
spreads the strength over the simulation's ``line_length``.

Explicit ``volume_injection`` remains a volume-rate history in ``m^3/s``.
Acoustic/coupled ``scalar`` now aliases ``pressure_monopole`` in both
transient and frequency jobs. Use ``isotropic_moment`` (or legacy ``monopole``)
for the former moment convention in ``N*m``; elastic-only scalar is unchanged.
The new kind requires a backend supporting ``pressure_monopole``; older
backends reject it rather than silently reinterpret the source.

Compact spatial sources
-----------------------

Omit ``support`` to use a compact Gaussian with automatic width on new
Cartesian seismic forward jobs. The job supplies the bandwidth and Sauce
samples the local material speed at each source. The same acquisition can
therefore serve several jobs without storing a guessed width.

- ``TransientJob`` uses ``time.f_max`` or, when omitted, the larger of
  the mesh and source bandwidths. The nominal transfer of 0.98 gives
  approximately ``sigma = 0.032 * c_min / f_max`` throughout the run.
- ``FrequencyDomainJob`` and standard ``TimeDomainJob`` sweeps use the
  same frequency-domain rule. The nominal transfer defaults to 0.99.
  Each task uses the largest of its absolute real frequency, ``f_low``
  and ``f_adapt``. With no positive frequency it keeps the original load.

Pass ``point_source="dirac"`` to the job for singular point loads.
Explicit supports always take precedence. Automatic sizing does not apply
to frequency derivatives, axisymmetric or 2.5D sweeps. See
:doc:`projects_jobs_sites` for details. Check mesh resolution near the
source even when the width is selected automatically.

``GaussianSupport`` attaches a finite spatial profile to one physical source.
Its width has physical units and remains unchanged when the mesh is refined::

    source = fs.PointSource(
        "shot", coordinates=[0, 0] * fs.ureg.m,
        kind="force", direction=[0, 1], amplitude=1e6 * fs.ureg.N,
        support=fs.GaussianSupport(sigma=2 * fs.ureg.m),
    )
    geometry = fs.SourceGeometry.inline(kind="force", sources=[source], domain=2)
    simulation.acquisition.set_sources(geometry)

``simulation.acquisition.add_sources(..., support=fs.GaussianSupport(...))``
and ``SourceGeometry.points(..., support=fs.GaussianSupport(...))`` apply the same
profile to each new source without combining their identities. Time functions and
source encoding are authored normally. The installed Sauce solver must support
the spatial-support contract; older solvers must not be used with this option.

Sauce samples a radial Gaussian with a smooth taper to zero at one sigma.
It subdivides intersecting elements into boxes at most half a sigma wide, uses
a modest positive quadrature rule, and normalizes the retained
integral across ranks. ``boundary="truncate_renormalize"`` is the default;
``boundary="reject"`` rejects clipped volume supports. Other materials are
excluded by the geometry's ``domain`` selection, and PML is always excluded.
Clipping preserves total force but shifts its centroid; the solver reports the
retained mass and centroid displacement. Empty overlap is an error.

For elastic surface traction, set ``surface="<mesh surface name>"`` on the
support. This integrates along an exterior free/Neumann surface rather than
through its adjacent volume; it requires ``truncate_renormalize``. Set an explicit
``tolerance`` to opt into adaptive quadrature; ``boundary="reject"`` also uses
adaptive quadrature, defaulting to ``1e-4``. Cartesian acoustic and elastic forward
simulations include GSLS acoustic isotropic moments with sample-local materials
and checkpoint/restart. Source-control/inversion workflows remain unsupported.
No state smoothing is applied.
