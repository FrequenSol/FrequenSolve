Traces, ParaView, and Imaging Outputs
=====================================

Outputs are job-owned. :term:`Trace` output is enabled by default; :term:`ParaView`
and wavefield outputs are requested on jobs when needed.

Related tutorials:

- :download:`Traces <../../../tutorials/08_outputs/01_traces.ipynb>`
  for :term:`TraceDataset <trace dataset>` reads, :term:`HDF5`-backed data, and
  :term:`SEG-Y` export.
- :download:`VTK outputs for ParaView <../../../tutorials/08_outputs/02_vtk_outputs.ipynb>`
  for :term:`VTK`/:term:`VTU` field, surface, plane, and :term:`PML` output controls.
- :download:`Wave-mode decomposition <../../../tutorials/08_outputs/03_wave_mode_decomposition.ipynb>`
  for P and S velocity outputs.
- :download:`RTM and LSRTM <../../../tutorials/09_imaging/02_rtm_and_lsrtm.ipynb>`
  for :term:`RTM` and :term:`FWI`-gradient image requests.
- :download:`Acoustic modeling output workflow <../../../tutorials/01_modeling_basics/01_acoustic.ipynb>`
  for the first end-to-end trace and ParaView output workflow.

TraceDataset
------------

``RunResult.traces()`` returns ``TraceDataset``:

.. code-block:: python

   traces = result.traces(upscale=4)
   group = traces.groups[0]
   component = traces.components(group)[0]
   source = traces.sources(group)[0]

   fd = traces.fd(group, component, source)
   td = traces.td(
       group,
       component,
       source,
       fs.RickerWavelet(f=15.0),
       upscale=4,
   )
   ld = traces.ld(
       group,
       component,
       source,
       fs.RickerWavelet(f=15.0),
       upscale=4,
   )

``RunResult.traces()`` and ``RunResult.wavefields()`` require successful output
files. For failed, cancelled, or timed-out runs, inspect ``result.status`` and
``result.logs()`` before attempting to read traces or wavefields.

:term:`Trace` reads return :term:`xarray` ``DataArray`` objects. Trace files
are :term:`HDF5`-backed and may be consolidated into a local cache with
``traces.consolidate()``. :term:`SEG-Y`
export is available through the trace-record helpers when the ``seismic-io``
extra is installed.

Optional postprocessing wavelets are applied when :term:`time-domain` traces are reconstructed. For
``RickerWavelet``, the peak is placed at physical time zero while the generated
signal still includes pre-zero-time samples. If ``center`` is not supplied,
``RickerWavelet(f=...)`` uses the quiet-onset center ``1.24 / f``, the same
default delay as ``TimeFunction.ricker``, so its traces line up with transient
runs.

Trace values are the response to the source's physical strength, not to a unit
source. When a source gives no amplitude, the solver assumes the default
strength for its kind: 1e6 N for ``force`` sources and 1e9 N·m for
moment sources. Each returned ``DataArray`` records what it is relative
to in its attributes:

- ``units``: data units of the component, such as ``Pa`` or ``m/s``.
- ``source_strength`` and ``source_strength_units``: the physical load, such as
  ``1e9`` ``N*m``. Force sources report the force magnitude and moment tensors
  report the scalar moment.
- ``source_strength_origin``: ``specified`` when the input fixed the strength,
  ``default`` when the default strength was assumed, and ``scaled_default``
  when a bare numeric ``amplitude`` multiplied that default.
- ``source_kind``: the source kind, such as ``force`` or ``monopole``.
  Older files may report ``vector`` for a force.
- ``wavelet``, ``wavelet_f``, ``wavelet_scale``, ``wavelet_center`` and
  ``wavelet_units``: the wavelet applied, when there is one. Wavelets are
  dimensionless shapes (``wavelet_units == "1"``), so they do not change the
  source strength.

To compare responses per unit source, for example when checking reciprocity,
divide by ``source_strength``. Encoded sources superpose several physical
sources, so they report ``source_encoding`` and only the properties their
sources share. Outputs written before the solver recorded source strength have
no ``source_strength`` attributes.

Comparing time gathers
~~~~~~~~~~~~~~~~~~~~~~

Pass a dictionary of titles and gathers to ``plot_gather``. By default the
panels appear side by side. Use ``ncols=1`` to stack them. Set ``A`` for a shared
amplitude limit, or ``clip_percentile`` to scale each gather independently.

.. code-block:: python

   fig, axes = fs.plot_gather({"Vertical": vz, "Horizontal": vx}, A=limit, cmap="gray")

Converting observed traces for Sauce
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``convert_traces`` writes the canonical HDF5 observed-data store consumed by
Sauce. It accepts SEG-Y files (with the ``seismic-io`` extra), streamed
``.npy`` files, NumPy arrays, and xarray ``DataArray`` or ``Dataset`` objects.
Time and frequency gathers returned by our trace readers can be written directly:

.. code-block:: python

   from frequensolve.seismic import convert_traces

   convert_traces(td, "observed-time.h5")
   convert_traces(fd, "observed-frequency.h5")

   convert_traces(
       "observations.npy", "observed.h5",
       dt=0.002, t0=0.0, component="p",
       frequencies=[5.0, 7.5, 10.0],
   )
   convert_traces("observations.sgy", "observed-segy.h5", component="p")

The optional ``array.fs.to_trace_store(...)`` shorthand is available after
importing ``frequensolve.seismic.trace_record`` to register the xarray accessor.

NumPy input defaults to ``(trace, time)``. Use ``dims=("source", "receiver",
"time")`` for dense cubes, or include a ``component`` dimension. Xarray uses its
named time/frequency axis and source, receiver, component, or trace dimensions;
select ``variable="pressure"`` for a Dataset containing multiple variables.
Unlabeled time coordinates and numeric ``dt``/``t0`` use seconds. Unlabeled
frequency and Laplace coordinates use Hz. Conversion honors compatible units
on xarray coordinates, including ``attrs["units"] = "ms"`` for time or
``"kHz"`` for frequency. Incompatible units raise an error.
Frequency gathers may carry scalar or per-frequency ``laplace`` and
``time_power`` coordinates, and complex values or a ``complex=["real", "imag"]``
axis. Time input must be real and uniformly sampled.

Source and receiver identifiers come from xarray coordinates (``source_id`` /
``receiver_id`` or ``source`` / ``receiver``), the gather's ``source_id`` attribute,
or one-based indices. For flattened arrays, ``source_ids`` and ``receiver_ids``
can supply one identifier per trace; the default is one source with sequential
receivers. Component names come from a coordinate, ``long_name``, the DataArray
name, or the explicit ``component`` argument. Use ``component_map={"p": 1,
"vx": 2}`` to match the acquisition's component output numbers. Without a map,
component numbers follow sorted unique names. When reading observations,
a channel name that identifies exactly one output takes precedence over
a conflicting component number. The reader warns on such a conflict.
Legacy stores without names use the numbers. Source and receiver IDs
must match the configured Sauce acquisition geometry. A zero in the
optional ``survey/traces/active`` column marks a trace as missing. The
reader applies the selected missing-trace policy and retains the original
row numbers for all other traces. The converter does not infer physical
units, coordinates, source encoding, or instrument response from sample values.

SEG-Y reads fixed-length traces without assuming a regular inline/crossline
geometry. By default it uses ``FieldRecord`` for source IDs and ``TraceNumber``
for receiver IDs. ``segy_headers`` accepts alternate byte positions for
``source_id``, ``receiver_id``, ``dt``, ``t0``, and ``time_scalar``; interval and
delay fields use microseconds and milliseconds, respectively, and the delay is
multiplied by the SEG-Y time scalar (bytes 215-216; negative divides) so
sub-millisecond first-sample times survive. ``t0=`` (seconds or a Pint time)
overrides the header delay. ``write_segy`` writes several shots, or a whole
``TraceDataset`` group, to one file with ``FieldRecord`` = source id and
``TraceNumber`` = receiver id, which this reader maps back. ``endian="little"`` supports
little-endian files. Both writers use a signed 16-bit delay and a decimal
time scalar. A 35 s delay, for example, is stored as 3500 with scalar 10.
If exact encoding is impossible, the writer warns before rounding to whole
milliseconds within range and raises ``ValueError`` outside that range.
Differing per-trace intervals or delays are rejected;
align those recordings explicitly before conversion. Coordinates and amplitudes
are not rescaled. Verify that SEG-Y channel identifiers match the acquisition's
receiver numbering, especially when channel numbers restart for each shot.

If you have SPS geometry, pass the same survey used for the acquisition.
Each SEG-Y field record and channel number together identify one source
and receiver pair.

.. code-block:: python

   survey = fs.Survey.from_sps("line.s", "line.r", "line.x", units="m")
   observed = fs.convert_traces(
       "line.sgy", "observed.h5", survey=survey, component="p"
   )

The traces can be a subset or arrive in a different order. Trace IDs start
at one in SEG-Y file order. Unmatched headers or duplicate keys in the
survey raise an error. To select alternate field record and channel headers,
use the ``source_id`` and ``receiver_id`` entries in ``segy_headers``, respectively.
Without a survey, ``source_ids`` and ``receiver_ids`` can supply explicit IDs.

To write a synthetic recording for the same spread, supply one row of real
samples per survey relation, in relation order, with a uniform time axis.
The writer takes the positions, field records and channel numbers from
the survey.

.. code-block:: python

   recorded = fs.DataArray(
       samples * fs.ureg.Pa, dims=("trace", "time"), coords={"time": t * fs.ureg.s}
   )
   fs.write_segy(recorded, "synthetic.sgy", survey=survey)

Conversion streams bounded blocks with a 64 MiB working-buffer target
(``batch_bytes``). NumPy files use contiguous block reads in their stored order;
time-first layouts are tiled across time instead of repeatedly scanning the file.
The minimum block is one trace, or one time slice for time-first input. Library
workspaces, metadata, and existing caller arrays are additional memory. Lazy
xarray inputs are selected before samples are materialized; their underlying
chunk sizes and task concurrency also affect memory and repeated-read costs.
SEG-Y samples are read in bulk through the native library.

``frequencies`` optionally prepares an unnormalized Fourier cache from time
samples, including the ``t0`` phase. Four or more matching Fourier bins use a
batched FFT; other selections use blocked real matrix products with reusable
kernels. Frequency caches use chunks spanning many traces for one frequency,
matching Sauce's selected-frequency reads. It preserves the time samples for later
frequency/Laplace/time-moment requests. Output is published only after successful
conversion; existing files require ``overwrite=True``. These files are observed
stores, not packed solver-output manifests for ``TraceDataset.open``.

Configure Sauce's observed input as ``{"_type": "SeismicStore", "file":
"observed.h5"}``, together with the matching acquisition and appropriate
``source_basis``. No Zarr reader or conversion is introduced by this API.

Derivative-assisted time reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``TimeDomainJob`` accepts the same ``phase_derivatives`` maximum as
``FrequencyDomainJob``. A positive value selects ``forward_df`` while retaining
the job's uniform frequency sweep, so receiver and gridded-wavefield results
include ``_df`` through the requested order. This can be combined with
``laplace`` or ``damping_factor``; the derivatives are taken with respect to
real physical frequency along the fixed Laplace-damped contour.

.. code-block:: python

   damped = fs.TimeDomainJob(
       name="damped_derivatives",
       simulation=sim,
       f_min=0.0,
       f_max=3 * f0,
       T_max=1.0,
       damping_factor=10.0,
       phase_derivatives=3,
   )

An experimental Hermite path can reduce the number of solved frequencies while
retaining the target time window:

.. code-block:: python

   job = fs.TimeDomainJob(
       name="time_hermite",
       simulation=sim,
       f_min=1.0,
       f_max=3 * f0,
       T_max=1.0,
       reconstruction="hermite",
       sample_every=4,
       high_frequency_taper=4.0,  # transition width in hertz
       interpolation_time_shift=0.35,
   )

   result = site.run(job)
   traces = result.traces()
   gather = traces.td(group, component, source, fs.RickerWavelet(f=f0))

This selects the solver's ``forward_df`` workflow and normally keeps every
fourth frequency. The trace reader reconstructs the omitted spectrum with a
cubic Hermite interpolant. It first interpolates the unweighted solver response
from ``R`` and ``R_df``, then evaluates and applies the wavelet on the dense
frequency grid. Hermite reconstruction automatically requests at least first
order; a larger explicit ``phase_derivatives`` value retains higher-order
datasets for other analysis.

``interpolation_time_shift`` removes a reference linear phase before the
Hermite interpolation and restores it on the dense grid. A positive value
``tau`` demodulates a delayed response proportional to
``exp(-2j * pi * f * tau)``. The transformed Hermite slope includes the phase
factor's derivative as well as the solver response derivative. Choose the
shift near the arrival time whose phase rotation should be flattened; a single
shift cannot simultaneously flatten separated arrivals, and receiver-dependent
travel times may require reconstructing receivers with different shifts.

With ``high_frequency_taper=True``, reconstruction adds a virtual endpoint one
solved-frequency interval above the highest frequency. Both its value and slope
are zero, producing a continuously differentiable rolloff instead of abruptly
padding the last nonzero sample with zeros. A positive number may be supplied
instead to set the continuation width in hertz; the numeric width is preserved
in saved jobs and trace manifests. This option also works with
``reconstruction="standard"``. It automatically requests the first phase
derivative and uses the simulated slope at the highest frequency for the
continuation; all original frequency samples remain unchanged.

Frequency derivatives double the information available at each frequency but
do not remove the frequency-domain sampling limit imposed by late arrivals.
Check the reconstructed traces against a standard sweep when increasing
``sample_every``; sampling every fourth target frequency is deliberately an
aggressive experimental setting.

:term:`Laplace-domain` time sweeps can be requested with
``TimeDomainJob(..., damping_factor=...)`` or the lower-level
``TimeDomainJob(..., laplace=...)`` offset. ``traces.ld(...)`` reconstructs the
damped Laplace-domain time series directly. ``traces.td(...)`` applies the
matching amplitude compensation automatically when Laplace metadata are present;
pass ``laplace_compensation="off"`` to inspect the uncompensated result.
A damped sweep starts with the zero-frequency sample ``f = -i*sigma``, a
regular solve that carries the mean of the damped trace; an undamped sweep
starts at ``df``.

Phase-derivative and Helmholtz wavefields
-----------------------------------------

``FrequencyDomainJob`` and ``TimeDomainJob`` can request physical-frequency
derivatives through fourth order. The value is the highest order to compute;
Sauce also writes every lower order, including the base field at order zero:

.. code-block:: python

   job = fs.FrequencyDomainJob(
       name="elastic_derivatives",
       simulation=sim,
       f_list=[20.0],
       phase_derivatives=4,
       outputs=[
           fs.WavefieldOutput(
               name="p_velocity",
               field="p_velocity",
               grid=grid,
           ),
           fs.WavefieldOutput(
               name="s_velocity",
               field="s_velocity",
               grid=grid,
           ),
       ],
   )

   result = site.run(job)
   wavefields = result.wavefields()
   s_velocity_d3f = wavefields.fd(
       "s_velocity_d3f",
       "s_velocity",
       source=1,
   )

A positive ``phase_derivatives`` value selects Sauce's ``forward_df`` workflow
and serializes its maximum as ``derivative_order``. Use an integer from 0
through 4; zero is the ordinary forward solve unless derivative-assisted time
reconstruction or tapering requires first order. Naming a wavefield output
``s_velocity`` therefore makes its third-order result available as the
``s_velocity_d3f`` group. The first-order suffix is ``_df``.

When a physical-frequency derivative trace group is reconstructed directly,
``traces.td(...)`` and ``traces.ld(...)`` apply ``i**order`` before the real
inverse transform. Raw derivatives alternate between anti-Hermitian and
Hermitian symmetry; this phase factor restores Hermitian parity and yields the
real time-moment representation. Frequency-domain reads remain raw and
unchanged.

A wavelet supplied to a trace reader multiplies the selected spectrum. For
example, reading ``receivers_d4f`` with a wavelet applies the pulse to the
fourth moment of the impulse response. To obtain the fourth moment of the
**recorded trace**, include the pulse derivatives using the product rule.
Tutorial 6.A1 shows how to combine the five groups with time-weighted copies
of the pulse and check the result by direct multiplication in time.

The ``p_velocity`` and ``s_velocity`` fields request the compressional and
shear Helmholtz projections. Sauce enables decomposition automatically when either
field is requested, for both frequency-domain and transient jobs. No separate
simulation option is required. Component forms such as ``p_velocity_x`` and
``s_velocity_z`` are also accepted. Advanced projection settings can still be
passed as the simulation's ``helmholtz_projection`` option.

Native ``velocity`` alone needs no projection. In transient jobs, projection runs
at spatial output times and receiver sample times that need projected fields;
ordinary traces do not trigger additional solves. See :doc:`transient` for the
supported transient outputs and projection settings.

Request ``velocity``, ``p_velocity``, and ``s_velocity`` together to retain
undecomposed velocity alongside both projections in one job. The same names
work for receivers, wavefields, and ParaView. For example:

.. code-block:: python

   outputs = [
       WavefieldOutput(name=field, field=field, grid=grid)
       for field in ("velocity", "p_velocity", "s_velocity")
   ]

Axisymmetric harmonic acoustic, elastic, and coupled simulations support the
same fields with the default ``s_projection="complement"``. The projection uses
cylindrical volume weighting and physical radial velocity, including Galerkin's
regularized radial displacement. Use ``p_velocity_r`` / ``s_velocity_r`` for
radial components and ``_z`` for axial components; ``_x`` aliases ``_r``.
S is weakly orthogonal to discrete potential gradients. Axisymmetric transient velocity projection uses the same complementary split;
ordinary pressure, displacement, and strain outputs may accompany it. Torsional
projection channels remain unsupported.

For Cartesian frequency-domain jobs, use
``helmholtz_projection={"s_projection": "solenoidal"}`` for a dedicated S
projection instead of the default complementary field (raw minus P).
Axisymmetric simulations and transient jobs reject this mode.
Both potentials share one auxiliary solve. Do not set the legacy ``part``
option when retaining ordinary velocity: that option intentionally replaces it
with the selected part. The undecomposed output is the auxiliary element-local
L2 copy of physical velocity, not a P or S projection; derived Galerkin velocity
is represented by its L2 approximation.

VTK / ParaView Output
---------------------

:term:`ParaView output` is usually requested from a single-frequency job:

``VtkOutput`` is the public authoring name because VTU/VTR is the normal output
path. The same request can select XDMF when needed, and it continues to serialize
under the solver's ``Outputs.ParaView`` contract.

.. code-block:: python

   job = fs.FrequencyDomainJob(
       name="freq_20hz",
       simulation=sim,
       f_list=[20.0],
       outputs=[
           fs.VtkOutput.domain(
               name="pv",
               fields=["pressure"],
               properties=["vp", "rho", "Domain", "Rank"],
               show_pml=True,
               upscale=1,
               order=2,
           )
       ],
   )

The public API exposes domain, surface, and grid targets. ``domain`` means the
entire computational domain in both 2D and 3D; it maps to the solver's
dimension-independent ``"volume"`` target internally:

.. code-block:: python

   fs.VtkOutput.domain(fields=["pressure"])
   fs.VtkOutput.surface(surfaces="top", fields=["pressure"])
   fs.VtkOutput.surface(
       plane={"axis": "z", "value": 0.25, "units": "km"},
       parts=["real", "imag", "abs"],
   )

Configured requests are available as ``job.outputs.vtk``. ``job.vtk_outputs``
maps each request name to the folder it writes into. Requests share the default
``ParaView`` folder unless they set ``path=``, and the solver names every file
after its request: ``<name>_<index>.vtu`` (or ``.vtr``) for each frequency or
snapshot, plus ``<name>.pvd`` listing the snapshots of a transient job.

Use ``result.output_file(name)`` when one file should match. For example, to
open a wavefield requested at a single frequency:

.. code-block:: python

   run = site.submit(job)
   result = run.wait()
   path = result.output_file("pv")
   mesh = fs.read_vtu(path)

The result asks the site to fetch missing files on demand. Pass
``fetch_missing=False`` to check only the local copy. If no file is available,
the call raises ``FileNotFoundError``. If several files match, it raises
``ValueError``, even when only one has been downloaded.

A survey can produce multiple files at one frequency when the solver
processes the shots in batches. For a static property grid, choose one
shot for the output and request the desired units directly:

.. code-block:: python

   velocity = fs.VtkOutput.grid(
       name="velocity",
       grid=grid,
       items=[fs.output_property("vp", units="km/s")],
       sources=[1],
   )

This selects which results to write. The simulation still uses the full survey.

For a transient output named ``"pulse"``, select the collection by suffix
or list all the snapshots:

.. code-block:: python

   collection = result.output_file("pulse", suffix=".pvd")
   snapshots = result.output_files(base="pulse", suffix=".vtu")

For an existing project, ``job.run_metadata.output_file("pv")``
checks the saved inventory and requires the file to be local.

Besides material properties, two element labels can be requested:
``Domain`` is the model domain (layer or material region) id of each element,
and ``Rank`` is the MPI rank that owns it (all zeros on one rank). Outputs
written by older solvers call ``Rank`` ``Subdomain``; ``plot_vtu`` reads either
name, and matches property names such as ``Vp`` and ``vp`` without regard to
case. Material arrays take the lowercase property name, so a request for
``"Vp"`` writes ``vp``. Frequency-domain field arrays are named
``<field>_<source>_re``, ``_im`` and ``_abs``; transient samples are real and
are named ``<field>_<source>``, such as ``pressure_1``.

VTU point coordinates are always in metres, whatever length unit the model was
authored in, and the files record that unit (``fs_units``). 2D meshes
(``.vtu``) and grids (``.vtr``) both lie in the x-y plane, with the model's
vertical axis along y, so they overlay in ParaView. Grids written by older
solvers lie in the x-z plane instead; ``plot_vtu`` shows either layout in the
same x-depth view.

A domain output writes the result of each solve by default. The following
request saves the final mesh with the P-wave speed on it.

.. code-block:: python

   fs.VtkOutput.domain(name="mesh", properties=["vp"], show_pml=False)

``order`` controls the :term:`polynomial order` used when exporting fields for
visualization. The domain and surface helpers accept ``upscale`` values from 0
through 2 under their target mesh options; omission means 0. Use ``upscale=0``
for a native, low-cost mesh :term:`QC` view, and increase it when smoother field
images are more important than smaller files. Grid targets do not accept
``upscale``.

With a solver that supports ``target.mesh.high_order``, opt in to one VTU
Lagrange cell per element or selected side with

.. code-block:: python

   fs.VtkOutput.domain(name="wave", fields=["pressure", "velocity"], high_order=True)
   fs.VtkOutput.surface(name="skin", shell=True, fields=["pressure"], high_order=True)

This option ignores visualization ``order`` and forces ``upscale=0`` for that
request. Quads and hexes support different degrees per element and per axis.
The writer rotates their local axes so ``HigherOrderDegrees`` lists the active
degrees in ascending order. This prevents ParaView from confusing faces with
swapped degrees such as 3 × 4 and 4 × 3. Physical coordinates, vector
components and the optional ``Order`` property keep their original axes.

Curves, triangles and tetrahedra use one degree. Wedges have a triangular
degree and an independent axial degree. VTK reserves 21-node wedges for a
special quadratic basis, so a (1, 1, 6) wedge is sampled as one (1, 1, 7)
cell. Pyramid volumes, grids, property meshes and XDMF are unsupported.
Older solvers may ignore this option.

The writer samples physical fields at element-local nodes, preserving jumps
across elements. ParaView interpolates the components as nodal data. It does
not receive native H(curl) or H(div) coefficients. Curved geometry and
derived fields can introduce interpolation error. The writer leaves hanging
sides at their own sample positions, so curved nonconforming interfaces can
show small gaps.

In ParaView, **Nonlinear Subdivision Level** 1 uses all face nodes. Level 0
uses only corners. Increase the level to smooth curved surfaces. If distinct
degree pairs still have the same node count after sorting (for example,
2 × 5 and 1 × 8), use level 1 to avoid distortion in ParaView 6.2.0.

VTK/PyVista Helpers
-------------------

``read_vtu`` and ``plot_vtu`` provide quick Python inspection of solver :term:`VTU`
files and of the ``.vtr`` rectilinear grids written by ``VtkOutput.grid``:

.. code-block:: python

   mesh = fs.read_vtu(result.output_file("pv"))
   fs.vtu_fields(mesh)
   fs.plot_vtu(mesh, field="pressure", part="real", scalar_bar=True)

A strong source can wash out the rest of a wavefield picture. Pass
``clim_percentile=98`` to set the colour limits so that about 2 % of the
picture is drawn in the end colours; values count by the area they cover, so
the small cells around sources and receivers do not decide the scale. To show
part of the model, pass ``bounds=(xmin, xmax, zmin, zmax)`` in the file's
coordinate units (metres) or as Pint quantities, and ``vertical_exaggeration``
to stretch depth. Use ``points`` for sources or receivers and ``lines`` for
interfaces. Both accept coordinates in mesh units or as Pint quantities.

Pass a dictionary of titles and files to compare meshes. To compare regions
of a single mesh, pass a dictionary of titles and extents as ``bounds``.
Use ``clim`` to give all panels the same colour scale.

.. code-block:: python

   fs.plot_vtu(mesh, "pressure", clim_percentile=98, bounds=(2000, 6000, 0, 1500))
   clim = fs.vtu_clim(mesh, "pressure", percentile=98)
   fs.plot_vtu({"Baseline": baseline, "Monitor": monitor}, "pressure", clim=clim)
   fs.plot_vtu(mesh, "vp", bounds={"Full": (0, 6000, 0, 1500), "Detail": (2000, 3000, 0, 250)})

:term:`ParaView` remains the recommended application for large meshes, multiple
datasets, and interactive analysis. :term:`PyVista` is best for lightweight notebook
figures and saved screenshots.

Imaging Output
--------------

Imaging and inversion outputs are produced by ``frequensolve.imaging`` (see
:doc:`imaging`). Sensitivity kernels and :term:`RTM` images on a Cartesian
grid come back as an :class:`~frequensolve.imaging.ImageSet` whose ``raw``,
``smoothed`` and ``incremental`` datasets are :term:`xarray` ``Dataset``
objects on the requested grid with ``(z, x)`` dimensions:

.. code-block:: python

   import numpy as np
   from frequensolve import imaging as im

   u = fs.ureg
   grid = fs.CartesianGrid(
       x=np.linspace(0, 1.2, 161) * u.km,
       z=np.linspace(0, 0.5, 81) * u.km,
   )
   kernels = im.sensitivity_kernel(problem, grid, properties=["vp", "rho"], condition="fwi")
   kernels.raw["vp"].plot.imshow(x="x", y="z", yincrease=False)
   kernels.image_file()                     # the aggregate image.h5
   kernels.read_images("raw", part=1)       # one per-frequency part

Observed data may be supplied as a trace-producing job, a
:term:`TraceDataset <trace dataset>`, or a filesystem path. Receiver-group
names in the observed data must match the :term:`simulation` acquisition,
because the misfit pairs observed and simulated receiver groups by name.
Residual weights, tapers, masks and receiver filters are
:class:`~frequensolve.imaging.Preprocess` hooks attached to the
:class:`~frequensolve.imaging.Misfit`.

For a specific Cloud run, pass the dataset returned by
``observed_result.traces()`` to retain its run directory and frequency metadata.

Gradients and inversion results are control-space objects rather than
grids: a :class:`~frequensolve.imaging.ControlVector` renders with
``to_xarray()`` and ``plot()``, and an :class:`~frequensolve.imaging.FWIResult`
saves its final state, history and stage summaries to a directory with
``save()``. An :class:`~frequensolve.imaging.ImageKernelJob` that has already
run can be reopened from local files with ``job.load_images()`` without
contacting an execution site.

Acquisition wavelets and transfer functions
---------------------------------------------

Use ``SampledWavelet`` for a measured recording. Its samples, sample interval
``dt`` and first-sample time ``t0`` are immutable; importing never normalizes,
recenters, windows or resamples the recording. NumPy arrays/``.npy``, a single
xarray ``time`` series, and a selected SEG-Y trace are supported. SEG-Y import
uses the trace interval and recording delay and requires explicit amplitude
units. NPY import requires an explicit clock.

.. code-block:: python

   import numpy as np
   from frequensolve.seismic import SampledWavelet, GainDelay, SourceSignature

   force = SampledWavelet.from_npy("force.npy", dt=0.001, t0=-0.02, units="N")
   shape = force.relative_to(1000, units="N")
   # Set the corresponding physical source amplitude to 1000 N as well.
   signature = SourceSignature(
       shape * GainDelay(delay=0.003),
       frequencies=[5, 10, 15],
       laplace=[0, -0.1],
   )
   acquisition.source_signature = signature

A shared signature applies to every physical source. A mapping such as
``{1: shape_a, 2: shape_b}`` must cover all one-based physical source IDs.
Sauce applies these factors before source encoding. Export writes reusable,
content-addressed HDF5 tables in bounded frequency blocks; shared response
objects are evaluated once per block. Include every solve frequency and
Laplace coordinate explicitly. Tables require a matching task coordinate;
there is no automatic extrapolation or conversion of an undamped table to a
damped one. ``laplace`` is the nonpositive imaginary frequency in **Hz**.

The discrete transform is ``sum(x[n] * exp(-2*pi*i*(f+i*laplace)*t[n]))``.
Default ``normalization="dft"`` matches trace-store extraction; the explicit
``"integral"`` option multiplies this sum by ``dt``. Choose the convention to
match the data being compared: these differ in amplitude by the sample
interval. DFT coefficients belong to their recording clock: frequency-domain
gathers (``traces.fd(..., wavelet)``) and exported source signatures use the
recording's spectrum as given. Time synthesis (``traces.td(..., wavelet)``)
treats the recording as a continuous signal and moves its spectrum onto the
synthesis clock ``1/(2*f_max)``, so trace amplitudes do not depend on the
recording's ``dt`` or ``normalization``. Traces that already include a source
signature are reconstructed as stored: sample that signature on the
synthesis clock for physical time-domain amplitudes.
``relative_to`` divides the sample amplitudes by a reference strength; it
does not change the Fourier convention. Direct evaluation above recording
Nyquist fails. Time reconstruction treats frequencies above that band as zero.

``GainDelay(gain=..., delay=...)`` accepts a complex gain (including a fixed
phase) and a delay in seconds; a positive delay gives negative Fourier phase.
Multiply responses to compose a source wavelet and source response only when
the measured wavelet does not already include that response.
``TabulatedSpectrum`` uses exact lookup by default. Explicit
``interpolation="linear"`` interpolates real/imaginary parts inside its band;
it does not extrapolate or infer values at other Laplace coordinates.
The default ``spectral_derivative="total"`` exports the evaluator's exact
first physical-Hz derivative. Exact tabulated spectra must supply derivatives;
``"frozen"`` explicitly requests zero derivative instead.

A transfer function is the complex multiplier ``H(f)`` in ``Y(f) = H(f) X(f)``:
its magnitude is gain and its argument is phase. ``TransferFunction`` is the
public evaluation interface; ``GainDelay`` and ``TabulatedSpectrum`` can describe
transfer functions. A ``SampledWavelet`` retains a recording, and a
``SourceSignature`` specifies the emitted waveform; composing it with a source
transfer function gives ``Q_emitted(f) = H_source(f) Q_drive(f)``.

``SpectralResponse`` is an exact compatibility alias for ``TransferFunction``;
``ReceiverResponse`` aliases ``ReceiverTransferFunction``. The receiver field
``response`` is currently unused and reserved for future reciprocal-survey
support. It is not an alias for ``transfer`` and has no calibration behavior.
New serialized jobs use ``transfer`` for transfer functions.

``ReceiverTransferFunction`` accepts the same inputs as ``SourceSignature``. Assign it
to a receiver device's ``transfer`` or an individual ``ReceiverComponent``'s
``transfer``, then export through its ``ReceiverGroup``. IDs index physical
receiver points, including expanded array nodes, before encoding/reduction.
Transfer functions are dimensionless scalar calibrations per component; component
units remain unchanged. The native forward, conjugate adjoint and first
frequency derivative include the response. Cross-component response matrices,
fiber calibration, higher frequency derivatives, and material-dependent Born
frequency jets with a varying receiver response are not supported.

Source signatures require an existing Sauce source-signature-capable backend;
receiver responses require a backend with this receiver-response contract.
Older backends must not be used for response-bearing inputs.

Trace metadata records whether a source signature or receiver response was
applied. Use ``traces.td(group, component, source=...)`` with no wavelet to
reconstruct already shaped data. Applying another source filter to such data
raises unless ``allow_additional_filter=True`` is explicit. Raw or older
trace stores without this provenance cannot detect double application.

Analytical wavelets no longer need assignment-based evaluation:

.. code-block:: python

   from frequensolve.seismic import RickerWavelet

   definition = RickerWavelet(f=15, center=0.12)
   sampled = definition.sample(np.arange(1000) * 0.001)
   spectrum = sampled.at_frequencies([5, 10, 15])
   definition.plot()  # Uses its own plotting grid; leaves the definition alone.

``sample`` returns a new immutable recording. Trace readers and plotting leave
the analytical definition unchanged; callers that previously read back
``wavelet.times`` after plotting or reconstruction should retain the returned
samples instead. Legacy ``times`` assignment and ``evaluate`` remain available.
