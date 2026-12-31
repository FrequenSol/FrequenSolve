# FrequenSolve Tutorials

These notebooks teach the FrequenSolve Python SDK through worked simulations. Saved outputs let you inspect
the results without running a solver. The getting-started, AWS and HPC notebooks show local setup only.
Run the remaining cells there with your own configured site to submit jobs. Some advanced imaging examples
can take considerably longer than the introductory notebooks.

Start with **1.1 Your First Simulation**: it introduces the project, simulation, job, site, and result objects that
every later notebook reuses. After that, the sections can be read in any order. Notebooks in an `advanced/` folder
assume the rest of their section.

## Layout

| Section | Folder | Topics |
| --- | --- | --- |
| 0 Getting started | `00_getting_started` | A minimal first-run script and notebook. |
| 1 Modeling basics | `01_modeling_basics` | One model, step by step: acoustic, elastic, poroelastic, and coupled media; 2D, 2.5D, 3D, and axisymmetric models. |
| 2 Sites | `02_sites` | Running on the cloud, on HPC clusters, and locally; saving and reloading projects and jobs. |
| 3 Models and materials | `03_models_and_materials` | Units, material parameterizations, building models, coordinate systems, anisotropy, and [Earth models](03_models_and_materials/06_earth_models.ipynb). |
| 4 Meshing | `04_meshing` | Adaptive meshing from coarse starting meshes, a coastal wedge, gradings, and borehole meshes. |
| 5 Acquisition | `05_acquisition` | Receivers and DAS, sources and moment-tensor mechanisms, moving acquisition, and instrument response. |
| 6 Time domain | `06_time_domain` | Frequency-domain versus transient modeling, PMLs, time-integration schemes, explicit versus implicit cost, local time stepping, and attenuation. |
| 7 Interfaces and boreholes | `07_interfaces_and_boreholes` | Gravity and wetted surfaces, fractures, and cased boreholes. |
| 8 Outputs | `08_outputs` | Traces, ParaView/VTK output, P/S wave-mode decomposition, first arrivals, and dispersion. |
| 9 Imaging | `09_imaging` | Objectives and gradients, RTM and LSRTM, frequency and time-domain FWI, recorded data, control types, regularization, source inversion, [Cartesian extended images](09_imaging/07_cartesian_extended_images.ipynb), and [transient lag gathers](09_imaging/advanced/02_extended_imaging.ipynb). |
| 10 Performance | `10_performance` | Wall time, memory, solver settings, encoded shots, and checkpoints. |

## Running the notebooks

1. Install the extras for your site and plots. For local runs with Matplotlib and PyVista, use
   `pip install "frequensolve[parallel,visual]"`. Sections 8.1 and 9.6 also use `seismic-io`.
2. Configure a default execution site (Section 2). Ordinary notebooks submit through `fs.Site()`. Only the
   site tutorials name a specific backend.
3. Run the cells in order. Each notebook writes its project under `./scratch/<name>` next to the notebook. If a solver
   cell fails, the job's `logs/` and `results/` folders in that project show why.

The [tutorial index](../docs/source/tutorials/index.rst) lists dependencies for each notebook.
