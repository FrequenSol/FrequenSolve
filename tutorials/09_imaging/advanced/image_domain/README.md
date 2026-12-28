# Image-domain velocity inversion with FrequenSolve

The examples use reflection data to estimate a smooth P-wave velocity model. The receiver field is driven by the recorded data themselves. The objective measures focusing of the signed migrated image. No waveform residual or reflectivity inversion is required.

## Start with a survey

The three notebooks below use the public SDK and a configured `fs.Site()`. Each contains its own survey, plotting code and recorded results. Running all cells launches full simulations. Choose a fresh scratch directory and a solver with image-domain tomography. These acoustic surveys use fourth-order elements and at least two elements per wavelength.

1. [Image two velocity anomalies](reproductions/01_anomalies.ipynb) introduces the forward job, observation store, image grid, common image points and illumination.
2. [Sweep a flat reflector](reproductions/02_reflector.ipynb) requests time and space cuts across nine migration velocities and tests how the scoring window changes the result.
3. [Recover a Gaussian lens](reproductions/03_lens.ipynb) checks a velocity gradient and runs the same inversion with transient and harmonic simulations. This is the longest example.

## Additional experiments

See [01 · Transient tomography](01_transient_tomography.ipynb) for the two-anomaly reconstruction. Continue with [02 · Harmonic comparison](02_frequency_comparison.ipynb) to compare signed common-image-point gathers, inspect the gradient checks, and separate image energy from focusing. The experiments use synthetic observations.

For higher-resolution image-domain diagnostics, see [05 · Dense Marmousi](05_dense/05_dense_marmousi.ipynb) and [06 · Marine sensitivity](05_dense/06_coupled_sensitivity.ipynb). The former separates control resolution from lag sampling. The latter uses nine shots and 177 receivers to compare physical trace perturbations with migration changes at fixed data. Read the [run requirements and limitations](05_dense/README.md) before starting.

## Run the additional experiments

**Inspect the saved experiment.** The optional shareable bundle contains executed copies. The source checkout runs live by default. To rerun the plots and calculations, keep the `reference` folder beside the notebooks. Install NumPy, Matplotlib, Jupyter and IPython, open this folder in Jupyter, and choose Run All. No simulation is submitted in replay mode. The reference files contain arrays and figures, without wavefield histories.

**Run new simulations.** Use a Python environment with FrequenSolve, NumPy, SciPy, xarray, h5py, Matplotlib and Jupyter. The matching double-precision Sauce seismic executable must advertise `imaging.transient.tomography` for the first notebook and both that and `imaging.frequency.tomography` for the second. These are development features. Check the capabilities of your installed build. The frequency example uses the CPU direct MUMPS solver. Set `FS_SOLVER_PATH` to the local fs2d executable or its directory before launching Jupyter. Set `SOLVE = True` and run the cells in order. A new output directory keeps each run separate.

The accompanying [survey and inversion code](../../../../examples/cascaded.py) and [plotting code](../../../../examples/cascaded_figures.py) implement the example. From a source checkout they live in the SDK examples directory. A fresh run generates its own observations. A transient gradient needs several GiB for this example. Start with one local worker, one rank per task and sufficient scratch space. The full inversion takes many solves. Each frequency can run independently.

## From an existing forward job to a Vp update

Here `forward` is a configured stationary acoustic `fs.TransientJob`, `observations` is a pressure trace store and `site` can read the files. Use a single pressure receiver group. Ensure that direct waves and unwanted events have been removed if they dominate the reflection image. Replace the example material name and picks with those of your survey.

```python
import numpy as np
import xarray as xr
import frequensolve as fs
from frequensolve import imaging as im

u = fs.ureg
grid = fs.CartesianGrid(
    x=np.arange(0, 8001, 50) * u.m,
    z=np.arange(0, 2001, 25) * u.m,
)
shifts = im.HalfShifts(
    x=np.arange(-400, 401, 50) * u.m,
    time=np.arange(-80, 81, 8) * u.ms,
)
picks = {
    "x": xr.DataArray([3000, 4950], dims="cip", attrs={"units": "m"}),
    "z": xr.DataArray([1275, 1100], dims="cip", attrs={"units": "m"}),
}
base = im.ImagingProblem.from_forward(
    forward,
    controls=im.MeshParameters("vp", "layer0", frequency=6*u.Hz, epw=4),
    observed=observations, site=site,
    submit_options={"procs_per_job": 1, "timeout": 1200},
)
p = im.ImageDomainProblem(base, grid=grid, shifts=shifts, midpoints=picks)
v0 = None  # use the authored model
penalty = p.dso(3*u.km/u.s) / 400
obj = p.objective(penalty, normalize=True)
lin = obj.linearize(v0)
image = p.read_image(lin)
print(lin.value, lin.gradient.values.shape)
image.isel(cip=0).plot(x="offset_x", y="offset_time")
```

With a common `cip` dimension, two x and two z coordinates define two points. Ordinary coordinate vectors select their Cartesian product. Use `im.HalfShifts.offsets(..., dims=["x", "time"])` for explicit pairs in metres and seconds. Use `p.image(v)` to migrate without computing a gradient. The spatial axes of the image grid control sampling. The model and its gradient use the original independent property coefficients, including mesh constraints and authored units. Here an optimizer updates Vp increments in km/s.

## Control the transient memory footprint

Use the centered second-order propagator and a Sauce build advertising
`imaging.transient.tomography.replay` for these two options.
For example, a 0.5 ms propagation step and 8,000 steps allow a 5 ms image
interval. A 200-step checkpoint interval stores the two wave variables and
PML history every 100 ms. Both legs replay their segments in memory during
differentiation. These settings leave trace sampling and the propagation
step unchanged.

```python
p = im.ImageDomainProblem(
    base, grid=grid, midpoints=picks,
    shifts=im.HalfShifts(
        x=np.arange(-400, 401, 50) * u.m,
        time=np.arange(-80, 81, 5) * u.ms,
    ),
    imaging_stride=10,
    checkpoint_interval=200,
)
lin = p.objective(p.dso(3*u.km/u.s) / 400, normalize=True).linearize()
```

The stride must divide the step count and twice each half-time must be
an integer multiple of the image interval. No anti-alias filter is applied.
Choose the interval using the highest significant frequency of the actual
wavefields. Halve the interval on representative shots and compare both
the signed image and the gradient. On a 15 Hz acoustic reflector, using
5 ms images during 0.25 ms propagation changed the image by 0.050% and
the normalized DSO gradient by 0.0043% in relative L2 norm. With 20 ms
images the respective errors were 12.4% and 8.95%. These figures are specific
to that survey and aperture.

The default stride is one. Omitting the checkpoint interval saves the
complete derivative histories. Checkpointing preserves the discrete
gradient at the chosen imaging cadence and adds two propagation sweeps.
For an image alone, `im.ExtendedImageJob.from_forward` also accepts
`imaging_stride` for centered second order. Radau-3 and Radau-7 support acoustic Vp and solid Vp and Vs
in elastic and coupled models. Use a fixed step, one CPU rank, full history,
`imaging_stride=1` and no checkpoint interval. Use free or fixed boundaries
for solid Radau sensitivities. The acoustic path also supports fixed PML.
Use `fs.SolverConfig.from_fs({"mode": "fast"})` for the implicit survey.
The initial source and receiver propagations form the image. Two more
propagations apply the derivative of the stacked image to both fields.

### Run centered acoustic image gradients with MPI and a GPU

Select `fs.SolverConfig.from_fs({"execution": "gpu"})` on the forward
simulation before building the template. Use a supported single-precision
GPU executable with fixed observations, one shot batch and direct meshed
Vp controls. For a two-rank image job, keep the base waveform problem at
its default rank count and set the rank count on the image problem.

```python
p = im.ImageDomainProblem(
    base, grid=grid, shifts=shifts, midpoints=picks, procs_per_job=2,
    imaging_stride=4, checkpoint_interval=160,
)
obj = p.objective(p.dso(3*u.km/u.s) / 400)
lin = obj.linearize()
image = p.read_image(lin)
```

Calling `linearize()` at the authored point discovers the control layout
in the image job. Reading `base.state` first launches a separate waveform
evaluation, which still needs a CPU. The device retains the primary
wavefields and accumulates mass products. The host combines compact donor
samples across ranks, evaluates the shifts and projects the final Vp
gradient. Check `execution_explicit` and `tomography_device_steps` in the
transient manifest. The vector, point-spread and Radau paths remain on CPU.

## What the objective measures

For signed spatial and temporal half-shifts h and τ, the source is sampled at (x−h, t−τ) and the receiver field at (x+h, t+τ). Thus the total separation is twice each half-shift. Positive and negative offsets need not agree. The signed shot and time or frequency sum is taken before squaring. Invalid pairs outside the image grid are masked. Spatial shifts must be integer steps on the image grid. Twice each transient half-time must align with the image clock.

| Requested quantity | API | Interpretation |
| --- | --- | --- |
| Differential semblance | `p.objective(p.dso(speed))` | Minimize half the sum of squared image amplitudes multiplied by squared distance. Speed can be scalar or one positive speed per midpoint. |
| Energy-normalized DSO | `p.objective(p.dso(speed), normalize=True)` | Divide by weighted image energy. Both terms are differentiated. Empty energy is invalid. |
| Illumination focusing | `p.objective(p.illumination(v0), maximize=True)` | Maximize image energy under a smoothed point-spread envelope. Transient only. |
| Illumination weighting | `p.illumination_gain(v0)` | Stabilized remigrated reflectivity divided by initial reflectivity, normalized by peak magnitude. Pass its square as objective weights. Transient only. |
| Custom differentiable loss | `p.adjoint(v, dual)` | Apply the image Jacobian transpose to a real array with the exact image shape. The caller supplies the derivative of the loss with respect to the stack. |

For a diagonal multiplier P and nonnegative weights w the objective is ½ Σ w P² R². `maximize=True` negates the score. `normalize=True` divides by Σ w R². A fixed scalar factor affects the derivative by the same factor. Dividing distance by 400 m makes the example penalty dimensionless. The optimizer in the example also rescales each stage by its starting score.

Use `obj.value(v)` for a trial or `obj.value_and_gradient(v)` for the scalar and flat material gradient. The picks, P and w stay frozen inside one objective. Passing local velocity samples to `dso` does not differentiate P through the current velocity. Rebuild the objective to change the samples. A centered finite difference must use the same picks, velocity scale and illumination on both sides.

## Harmonic execution

Use `fs.FrequencyDomainJob` in place of the transient template and supply one complex source spectrum and one real stack weight per frequency to `im.ImageDomainProblem`. The code below assumes a delayed Ricker pulse and an unscaled DFT of time traces at 1 ms spacing. Change both factors to match your transform. Using unit weights on nonuniform frequencies will change the effective wavelet.

```python
f = np.arange(2, 42) / 2.2
t = np.arange(2201) * 0.001
a = (np.pi * 7.5 * (t - 0.24))**2
spectrum = np.exp(-2j*np.pi*f[:, None]*t) @ ((1 - 2*a)*np.exp(-a))
forward = fs.FrequencyDomainJob("band", simulation, list(f))
base = im.ImagingProblem.from_forward(
    forward,
    controls=im.MeshParameters("vp", "layer0", frequency=6*u.Hz, epw=4),
    observed=observations, site=site, submit_options={"procs_per_job": 1},
)
p = im.ImageDomainProblem(
    base, grid=grid, shifts=shifts, midpoints=picks,
    spectrum=spectrum, weights=np.full(len(f), 2*0.001**2/2.2),
)
value, gradient = p.objective(p.dso(3*u.km/u.s), normalize=True).value_and_gradient()
```

The SDK reads the fixed observed pressure spectra, pairs the incident shot sources with reciprocal conjugated-data sources and builds the union of required endpoint locations. Each Sauce frequency task solves both sets of right-hand sides and writes one signed image. Pack sums those images. The SDK forms the objective and image dual on the packed stack. The native adjoint accumulates both wavefield contributions. Compatible builds can reuse the background solves. Set `reuse_background=False` on the image problem to recompute them.

For light Laplace damping, replace `f` with `f - 0.2j` in Hz **before** evaluating the spectrum. Use a time trace store from `fs.convert_traces`. The reciprocal load uses the conjugated data transform at the conjugate frequency. The signed time-shift phase uses the full complex frequency on both derivative legs. Damping amplifies late observations in the reciprocal transform, so check the resulting gathers against an undamped run. The native point-spread and illumination estimators require transient simulation. Frozen sample weights work in either domain.

## Elastic and coupled data

| Survey | Observed samples | Correlated fields | Meshed controls |
|---|---|---|---|
| Acoustic | Pressure | Pressure | Vp |
| Elastic | Directed displacement | Solid displacement dot product | Vp, Vs |
| Coupled | Pressure in the water | Solid displacement dot product | Solid Vp, Vs |

For a Radau template, configure the simulation and time axis before creating the same image problem shown below. The trace store must use the matching time axis. The example uses a 10 Hz wavelet on a two-dimensional lossless survey. Adapt the step to the bandwidth of the data.

```python
simulation.solver = fs.SolverConfig.from_fs({"mode": "fast"})
simulation.mesh.set_adapt(order=4, elems_per_wave=2, f_adapt=10, f_low=10, adapt_sources=0)
forward = fs.TransientJob(
    "template", simulation,
    time=fs.TimeIntegration(0, 0.48, dt=0.008, scheme="radau", order=7, pml_frequency=10),
    source=fs.TimeFunction.ricker(10, delay=0.20),
    point_source="dirac",
)
```

The corresponding Radau-3 check uses `order=3` and `dt=0.004`. Use a Sauce build advertising `imaging.transient.tomography.radau.vector`. The vector gradient uses the same solid interpolation on the two legs. In a coupled survey the interface history includes both pressure traction and the normal solid acceleration.

[03 · Solid and marine image checks](03_vector_tomography.ipynb) uses two shots over a flat interface. The notebook compares the two directional images, checks both velocity derivatives and distinguishes a reduction in the image penalty from recovery of the layer speeds. A separate transient test isolates a known density reflector using paired synthetic data. See the run record in the shared bundle for failed trials.

Supply one directed `displacement` receiver component in metres in an elastic simulation. The frequency job uses a fixed `force` source in the same direction. For a coupled survey use a water pressure monopole and a pressure component in Pa. Sample all displacement image points in the solid. The simulator correlates corresponding components, sums across shots and differentiates through both wavefields. The controls can use independent meshes.

```python
grid = fs.CartesianGrid(x=np.arange(40, 561, 20)*u.m, z=np.arange(140, 461, 20)*u.m)
picks = {"x": [300], "z": slice(180, 420)}
shifts = im.HalfShifts(
    x=np.arange(-80, 81, 20)*u.m, z=[-20, 0, 20]*u.m,
    time=np.arange(-24, 25, 4)*u.ms,
)
controls = im.ControlSpace(
    vp=im.MeshParameters("vp", "lower", frequency=6*u.Hz, epw=2),
    vs=im.MeshParameters("vs", "lower", frequency=6*u.Hz, epw=2),
)
base = im.ImagingProblem.from_forward(
    forward, controls=controls, observed=observations, site=site,
    submit_options={"procs_per_job": 1},
)
gathers = im.ImageDomainProblem(
    base, grid=grid, shifts=shifts, midpoints=picks, contributions="reflections",
)
lin = gathers.objective(gathers.dso(2100*u.m/u.s), normalize=True).linearize()
image = gathers.read_image(lin)
vp, vs = lin.gradient["vp"], lin.gradient["vs"]
```

Use `contributions="all"` for the original stack, `"reflections"` for opposite vertical directions or `"backscattering"` for matching directions. Directional selection works for acoustic pressure too. It uses the entire depth aperture at the selected lateral sites and adds sampled histories to a transient job. A solid gradient requires one additional full FE position history. For frequency jobs also supply the spectrum and weights from the preceding section. In a coupled frequency job the SDK already weights the reciprocal water load by squared angular frequency. Do not repeat this in the supplied stack weights. Check each block's `value_units` before packing model perturbations.

## Automatic selection of common-image points

[04 · Marmousi](04_marmousi/marmousi.ipynb) runs a reduced 2D experiment with
a structure-based picker. Start with a signed zero-shift image with physical
x and z coordinates. Review the priority map and freeze the selected coordinates
for each inner optimization. Along and across specify the exclusion distances
relative to the structure.

```python
picks = im.pick_cips(zero_shift, along=150*u.m, across=75*u.m, max_points=360)
selected = im.ImageDomainProblem(
    base, grid=grid, shifts=shifts, midpoints=picks.midpoints,
)
priority = picks.attributes.priority
```

## Limits and interpretation

* The first two notebooks target acoustic pressure with direct meshed Vp controls, fixed density, fixed geometry and one CPU rank per task. These examples use centered second-order time stepping with optional checkpoints in memory. Their harmonic examples use positive real frequencies, unit unencoded point monopoles, a common spectrum and one dense pressure group in Pa. All paired sources must fit one batch. The SDK holds dense source encodings and the packed stack. The vector notebook uses the same rank and batch limits.
* [Díaz and Sava (2017)](https://doi.org/10.1190/GEO2016-0318.1) show the correct signs for both anomalies using conventional DSO and improved recovery using illumination. The notebook reconstructs the experiment with chosen acquisition and optimization details. The original baseline equalizes initial pick energies and uses a constant speed. The local-speed variants remove that equalization and refresh the local speed between stages. The illumination experiment refreshes the envelope between stages. The paper refreshes it every iteration. Normalized DSO is an extra diagnostic.
* [Yang and Sava (2015)](https://doi.org/10.1111/1365-2478.12204) use a reflectivity normal operator for illumination. `point_spread(v, reflectivity=r)` supports this operation. The example gain uses a stabilized quotient and zero reflectivity outside selected points. A full dense image and a sparse set of picks generally give different gains. The Marmousi notebook reports the depth sensitivity of this weighting on a reduced survey.
* [Díaz and Sava on backscattering](https://doi.org/10.1111/1365-2478.12232) isolate directional cross terms before measuring lag energy. Applying a lag penalty to the total pressure image includes other terms. The directional split and its transpose are available. The vector check uses a horizontal interface and does not reproduce that paper’s full inversion.
