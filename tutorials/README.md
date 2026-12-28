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
| 3 Models and materials | `03_models_and_materials` | Units, material parameterizations, building models, and coordinate systems. |
| 4 Meshing | `04_meshing` | Adaptive meshing from coarse starting meshes, a coastal wedge, gradings, and borehole meshes. |
| 5 Acquisition | `05_acquisition` | Receivers and DAS, sources and moment-tensor mechanisms, and moving sources and receivers. |
| 6 Time domain | `06_time_domain` | Frequency-domain versus transient modeling, PMLs, time-integration schemes, explicit versus implicit cost, and local time stepping. |
| 7 Interfaces and boreholes | `07_interfaces_and_boreholes` | Gravity and wetted surfaces, fractures, and cased boreholes. |
| 8 Outputs | `08_outputs` | Traces, ParaView/VTK output, and P/S wave-mode decomposition. |
| 9 Imaging | `09_imaging` | Objectives and gradients, RTM and LSRTM, FWI, control types, imaging parameterizations, [Cartesian extended images](09_imaging/07_cartesian_extended_images.ipynb), and [image-domain velocity inversion](09_imaging/advanced/image_domain/README.md). |
| 10 Performance | `10_performance` | Diagnostics and habits for scaling up. |

## Running the notebooks

1. Install FrequenSolve with the extras the notebook needs, for example `pip install "frequensolve[visual]"`.
2. Configure a default execution site (Section 2). Ordinary notebooks submit through `fs.Site()`. Only the
   site tutorials name a specific backend.
3. Run the cells in order. Each notebook writes its project under `./scratch/<name>` next to the notebook. If a solver
   cell fails, the job's `logs/` and `results/` folders in that project show why.

The Sphinx documentation links these notebooks as downloads; it does not execute them.
