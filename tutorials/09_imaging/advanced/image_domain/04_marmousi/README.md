# Sparse common-image points on Marmousi

See [Dense Marmousi](../05_dense/05_dense_marmousi.ipynb) for the 5 m × 2 ms gather rerun, the coverage audit, and a second objective. New pilot records include the raw gradient evaluated in the constrained mesh basis as `raw_q1`.

[Open the notebook](marmousi.ipynb) to inspect synthetic data, reference and starting migrations, automatic picks, illumination, signed space–time gathers, the adjoint derivative check and a velocity update. The [driver](marmousi.py) uses the production Sauce acoustic finite-element integrator, pressure migration and image-domain gradient through FrequenSolve. No wavefield export is required.

This reduced experiment follows [Yang and Sava (2015)](https://doi.org/10.1111/1365-2478.12204), sections 2.1–2.3 and 3. It tests the workflow behind Figures 5–8. It uses a central 8 km crop, a two-way 4 Hz transient propagator, 7 shots, 799 receivers and a single line-searched update. Their 15 Hz, 61-shot, downward-continuation and 20-iteration study also includes angle-domain displays that are outside this test.

## Inspect the saved results

The shared archive has an executed notebook and compact arrays. In Jupyter, keep `results.npz` and `local-speed.npz` beside the notebook and choose Run All. Replay needs Python, NumPy, Matplotlib, IPython and Jupyter. It reads signed stacks and recomputes the numerical checks. The archive omits the original velocity file, full traces, solver and wavefield histories.

Both directional derivatives passed. Neither first step improved velocity recovery. The reference grid RMS error was 255.159 m/s before inversion.

| Frozen DSO speed | Relative derivative error | Change in J | Change in weighted image energy | Change in J / energy | Grid RMS after the step |
|---|---:|---:|---:|---:|---:|
| 2500 m/s | 1.26 × 10⁻⁷ | −14.89% | −15.68% | +0.94% | 255.391 m/s |
| Local starting speed | 1.34 × 10⁻⁷ | −14.60% | −16.05% | +1.73% | 255.400 m/s |

In both trials image energy fell faster than the objective. The accepted step reduced amplitude while the normalized measure of focusing worsened. Changing the penalty speed did little to address that behavior.

The pick locations span the section, but their influence is concentrated near the surface. The 72 points below 2 km account for 20% of all picks, 4.25% of the scalar-speed objective with unit weights, and only **0.042%** after illumination weighting. Above 1 km the corresponding objective share rises from 68.85% to **96.99%**. A longer inversion would need to assess this imbalance, including the impact of sparse acquisition and limited bandwidth. This single update cannot establish the outcome of the paper’s full experiment.

## Run new finite-element jobs

Use a development FrequenSolve environment containing `im.pick_cips`, `im.ImageDomainProblem`, NumPy, SciPy, xarray and h5py. The double-precision Sauce `fs2d` must advertise acoustic transient tomography and waveform controls. Use a local MPI-capable machine with several free GiB of scratch and memory for time histories. The driver requests one worker with two threads. Use a fresh output directory on every run.

Get the original [Madagascar Marmousi velocity file](https://ahay.org/data/marm/marmvel.hh). Its SHA-256 must be `644597dd0789f16b832c61e3f7c35fc64633e54a54ac26419970b6daa92c99b0`. The model and sampling are described in [Madagascar’s data collection](https://www.ahay.org/RSF/book/data/book.pdf#page=13). The driver verifies the checksum before decoding the 2301 × 751 big-endian single-precision grid.

```bash
export FS_SOLVER_PATH=/path/to/fs2d
export MARMVEL_PATH=/path/to/marmvel.hh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python marmousi.py --model "$MARMVEL_PATH" --solver "$FS_SOLVER_PATH" --output constant
python marmousi.py --model "$MARMVEL_PATH" --solver "$FS_SOLVER_PATH" --output local --local-speed
```

From a source checkout the notebook defaults to live execution. Setting `SOLVE = True` reruns those experiments in a fresh folder under the current directory. Set `COMPARE_LOCAL = False` to limit a new run to the paper's scalar-speed convention. For command-line output set `source` and `variant` in the first notebook cell to your two output files and run in replay mode. Optional `--iterations N` requests further steps in the driver. The notebook compares the first accepted step by default.

## Apply the picker to another survey

The input is a real signed zero-shift xarray image with regular x and z coordinates. Use the coordinate units when constructing a mask. The coordinate values below are in metres. Exclusion radii and smoothing widths accept Pint lengths.

```python
import numpy as np
from frequensolve import imaging as im, ureg as u

# base already pairs a forward job and an observation store.
zero = im.ImageDomainProblem(base, grid=grid, shifts=im.HalfShifts(x=[0] * u.m))
image = zero.image().squeeze(drop=True)
picks = im.pick_cips(
    image, along=100*u.m, across=200*u.m, window=125*u.m,
    max_points=360, min_score=0.02,
    mask=(image.x >= 900) & (image.x <= 7100) & (image.z >= 400) & (image.z <= 2800),
)
if not len(picks):
    raise ValueError("Check the migration, aperture and priority threshold")
extended = im.ImageDomainProblem(
    base, grid=grid, midpoints=picks.midpoints,
    shifts=im.HalfShifts(x=np.arange(-300, 301, 50)*u.m,
                         time=np.arange(-100, 101, 20)*u.ms),
)
gain = zero.illumination_gain(stabilization=0.01)
weights = image.copy(data=gain).sel(**picks.midpoints).values**2
objective = extended.objective(extended.dso(2500*u.m/u.s)/400, weights=weights)
trial = objective.linearize()
stack = extended.read_image(trial)
```

The driver reuses the initial migration when evaluating the gain to avoid an extra solve. Inspect `picks.attributes` before launching an inversion. Both coordinate vectors in `picks.midpoints` have the same `cip` dimension, so the solver receives paired locations. They also work with `im.ExtendedImageJob.from_forward`. The selection uses only the initial image. Keep the pick locations, illumination weights and penalty speed fixed during finite differences and line search.

## Read the arrays

- `truth`, `initial`, `perturbation`, `update0` and `update1` are in m/s on the `(x, z)` model grid. `update1` evaluates the constrained bilinear control field.
- `rtm`, `rtm_truth`, `rtm_updated`, picker attributes and `gain` use `(grid_z, grid_x)`. `shot` is a decimated view of the center shot.
- `cip_x`, `cip_z`, `speed` and `weights` use the same descending priority order. `image0` and `image1` have shape `(cip, hx, tau)`. Spatial coordinates and half-offsets are in metres. `tau` is a temporal half-shift in ms.
- `j0`, `j1`, `g0`, `d0`, `fp`, `fm`, `epsilon` and `trials0` preserve the objective, directional check and trial values. Independent mesh increments `v0` and `v1` are in km/s. `points` is the independent-node coordinate table in metres and `target` holds the reference change there in m/s.

## Reference environment

The saved cases used Python 3.10.17, NumPy 1.26.4, SciPy 1.15.3, xarray 2025.4.0 and h5py 3.13.0 with a development FrequenSolve checkout. The local double-precision acoustic `fs2d` used for the recorded run had SHA-256 `2e0b315a710085e6414766ea64be3ec10ae6791aac8efe1acea83d571fbc9089`. Figure replay used Matplotlib 3.10.3 and nbclient 0.10.4.
