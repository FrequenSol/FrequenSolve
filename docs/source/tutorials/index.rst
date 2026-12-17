Tutorials
=========

The tutorial notebooks live under `tutorials
<https://github.com/FrequenSol/FrequenSolve/tree/v2/tutorials>`__
in the GitHub repository. They are linked from the documentation site as
notebook files rather than rendered or executed during the Sphinx build. This
keeps documentation builds independent of local solver, cloud, and :term:`HPC`
availability.

Running a Notebook
------------------

1. Install the :term:`Python API` and any extras listed in the notebook table below.
2. Download the notebook from this page or the `FrequenSolve repository
   <https://github.com/FrequenSol/FrequenSolve/tree/v2/tutorials>`__.
3. Open it in JupyterLab, Jupyter Notebook, VS Code, or another notebook
   environment.
4. Configure a default :term:`site` before running solver cells. Ordinary
   tutorials resolve it through ``fs.Site()`` and do not assume a specific
   backend. The dedicated cloud, local, and HPC site tutorials document their
   account, solver, credential, and cluster requirements explicitly.
5. Run cells in order. If a solver cell fails, inspect the generated
   :term:`project` directory, :term:`job` logs, and :term:`run result`
   before rerunning.

The Requirements column below lists prerequisites in addition to the base
``frequensolve`` install. Terms such as :term:`EPW`, :term:`PML`, :term:`DAS`,
:term:`RTM`, and :term:`FWI` are defined in :doc:`../glossary`.

How to Use These Tutorials
--------------------------

The notebooks are ordered as a learning path. Start with acoustic modeling even
if your target problem is elastic, :term:`poroelastic`, or coupled: the first
tutorial introduces the project layout, layered model vocabulary, generated
meshes, acquisition objects, jobs, traces, logs, and :term:`ParaView output`.
Later notebooks reuse that same shape and add one idea at a time.

Each tutorial should leave the reader with three concrete artifacts:

1. A small project directory whose generated inputs can be inspected.
2. One submitted job cell that returns a result and leaves logs/results in
   place for inspection.
3. A plotted or listed result that shows what the selected option changed.

The companion user-guide pages define the catalog-style tables and conceptual
reference material; the notebooks show the same concepts in complete runnable
workflows.

Learning Path
-------------

Read Section 1 first; after that, the sections can be read in any order. Notebooks
in an ``advanced/`` folder assume the rest of their section. Section 0
(``tutorials/00_getting_started``) is the minimal first-run script described in
:doc:`../acoustic_starter`.

Modeling Basics
---------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 1.1 Your First Simulation
     - Project layout, layered models, adapted meshes, sources, receivers, traces, and VTK output.
     - ``visual`` plus a configured site for solver cells.
     - :download:`01_acoustic.ipynb <../../../tutorials/01_modeling_basics/01_acoustic.ipynb>`
   * - 1.2 Elastic Waves
     - S and Rayleigh waves, and :term:`attenuation` through ``Qp``/``Qs``.
     - ``visual`` plus a configured site.
     - :download:`02_elastic.ipynb <../../../tutorials/01_modeling_basics/02_elastic.ipynb>`
   * - 1.3 Poroelastic Waves
     - :term:`Poroelastic <poroelastic>` layers, pore pressure, and the slow P wave.
     - ``visual`` plus a configured site.
     - :download:`03_poroelastic.ipynb <../../../tutorials/01_modeling_basics/03_poroelastic.ipynb>`
   * - 1.4 Coupled Media
     - Water, elastic rock, and a porous reservoir in one model, with domain-specific receivers.
     - ``visual`` plus a configured site.
     - :download:`04_coupled.ipynb <../../../tutorials/01_modeling_basics/04_coupled.ipynb>`
   * - 1.5 Dimensions
     - 2D, 2.5D, 3D, and axisymmetric acoustic models and their cost.
     - ``visual`` plus a configured site.
     - :download:`05_dimensions.ipynb <../../../tutorials/01_modeling_basics/05_dimensions.ipynb>`

Sites
-----

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 2.1 Running On FrequenSol Cloud
     - Cloud authentication, submission, storage, and result download.
     - ``cloud``, account, license, and network access.
     - :download:`01_aws_site.ipynb <../../../tutorials/02_sites/01_aws_site.ipynb>`
   * - 2.2 Running On HPC Clusters
     - :term:`SLURM` run configuration, remote paths, and result download.
     - ``hpc``, :term:`SSH`/:term:`SLURM` credentials, allocation, and cluster solver.
     - :download:`02_hpc_sites.ipynb <../../../tutorials/02_sites/02_hpc_sites.ipynb>`
   * - 2.3 Running On This Computer
     - Local :term:`Dask`-backed execution with an installed solver.
     - ``parallel`` and a local solver configured in ``site.toml``.
     - :download:`03_local_site.ipynb <../../../tutorials/02_sites/03_local_site.ipynb>`
   * - 2.4 Saving And Loading Projects And Jobs
     - Reopening projects, simulations, jobs, and finished results.
     - Configured site only for rerun cells.
     - :download:`04_save_load_projects_jobs.ipynb <../../../tutorials/02_sites/04_save_load_projects_jobs.ipynb>`

Models and Materials
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 3.1 Units
     - :term:`Pint` quantities, unit metadata, and the missing-units policy.
     - ``visual`` plus a configured site.
     - :download:`01_units.ipynb <../../../tutorials/03_models_and_materials/01_units.ipynb>`
   * - 3.2 Material Parameterizations
     - Accepted property sets for each physics and how the solver chooses among them.
     - ``visual`` plus a configured site.
     - :download:`02_material_parameterizations.ipynb <../../../tutorials/03_models_and_materials/02_material_parameterizations.ipynb>`
   * - 3.3 Building Models
     - Surfaces, variable properties, random heterogeneity, embedded bodies, and gridded models.
     - ``visual`` plus a configured site.
     - :download:`03_building_models.ipynb <../../../tutorials/03_models_and_materials/03_building_models.ipynb>`
   * - 3.4 Coordinate Systems
     - Topography, surface-relative coordinates, and surface-normal components.
     - ``visual`` plus a configured site.
     - :download:`04_coordinate_systems.ipynb <../../../tutorials/03_models_and_materials/04_coordinate_systems.ipynb>`

Meshing
-------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 4.1 Adaptive Meshing
     - Coarse starting meshes, wavelength adaptation, and polynomial order.
     - ``visual`` plus a configured site.
     - :download:`01_adaptive_meshing.ipynb <../../../tutorials/04_meshing/01_adaptive_meshing.ipynb>`
   * - 4.2 Coastal Wedge
     - A water layer that thins to zero thickness at a shoreline.
     - ``visual`` plus a configured site.
     - :download:`02_coastal_wedge.ipynb <../../../tutorials/04_meshing/02_coastal_wedge.ipynb>`
   * - 4.3 Mesh Gradings
     - :term:`Source <source grading>`, :term:`receiver <receiver grading>`, and :term:`surface <surface grading>` gradings.
     - ``visual`` plus a configured site.
     - :download:`03_gradings.ipynb <../../../tutorials/04_meshing/03_gradings.ipynb>`
   * - 4.4 Borehole Mesh
     - An axisymmetric cased and cemented :term:`borehole`.
     - ``visual`` plus a configured site.
     - :download:`04_borehole_mesh.ipynb <../../../tutorials/04_meshing/04_borehole_mesh.ipynb>`

Acquisition tutorials
---------------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 5.1 Receivers And DAS
     - :term:`Receiver devices <receiver device>`, receiver groups, and :term:`DAS` cables.
     - ``visual`` plus a configured site.
     - :download:`01_receivers_and_das.ipynb <../../../tutorials/05_acquisition/01_receivers_and_das.ipynb>`
   * - 5.2 Sources And Mechanisms
     - Point forces, moment tensors, and radiation patterns.
     - ``visual`` plus a configured site.
     - :download:`02_sources_and_mechanisms.ipynb <../../../tutorials/05_acquisition/02_sources_and_mechanisms.ipynb>`
   * - 5.3 Moving Acquisition
     - Moving sources and receivers, Doppler shift, and towed streamers.
     - ``visual`` plus a configured site.
     - :download:`03_moving_acquisition.ipynb <../../../tutorials/05_acquisition/03_moving_acquisition.ipynb>`

Time Domain
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 6.1 Frequency-Domain And Transient Modeling
     - ``TimeDomainJob`` versus ``TransientJob``, and :term:`PML` truncation.
     - ``visual`` plus a configured site.
     - :download:`01_frequency_vs_transient.ipynb <../../../tutorials/06_time_domain/01_frequency_vs_transient.ipynb>`
   * - 6.2 Time Integration Methods
     - Implicit and explicit schemes, time-step selection, and amplification factors.
     - ``visual`` plus a configured site.
     - :download:`02_time_integration.ipynb <../../../tutorials/06_time_domain/02_time_integration.ipynb>`
   * - 6.3 Explicit Vs Implicit Cost
     - Step size and cost of explicit and implicit stepping on two coastal meshes.
     - ``visual`` plus a configured site.
     - :download:`03_explicit_vs_implicit_cost.ipynb <../../../tutorials/06_time_domain/03_explicit_vs_implicit_cost.ipynb>`
   * - 6.4 Local Time Stepping
     - Global versus local time stepping on a model with a thin, fast layer.
     - ``visual`` plus a configured site.
     - :download:`04_local_time_stepping.ipynb <../../../tutorials/06_time_domain/04_local_time_stepping.ipynb>`
   * - 6.A1 Spectral Derivatives And Smooth Time Windows
     - Frequency derivatives of the wavefield as smooth time windows.
     - ``visual`` plus a configured site.
     - :download:`01_spectral_derivatives_windowing.ipynb <../../../tutorials/06_time_domain/advanced/01_spectral_derivatives_windowing.ipynb>`

Interfaces and Boreholes
------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 7.1 Gravity Surfaces And Wetted Surfaces
     - Sea-surface gravity waves and the coupled water-rock seabed.
     - ``visual`` plus a configured site.
     - :download:`01_gravity_and_wetted_surfaces.ipynb <../../../tutorials/07_interfaces_and_boreholes/01_gravity_and_wetted_surfaces.ipynb>`
   * - 7.2 Fractures
     - Reduced fracture laws: linear slip and a lower-dimensional fluid.
     - ``visual`` plus a configured site.
     - :download:`02_fractures.ipynb <../../../tutorials/07_interfaces_and_boreholes/02_fractures.ipynb>`
   * - 7.3 Cased Borehole
     - Sonic array waveforms and the Stoneley wave in a cased, cemented borehole.
     - ``visual`` plus a configured site.
     - :download:`03_cased_borehole.ipynb <../../../tutorials/07_interfaces_and_boreholes/03_cased_borehole.ipynb>`

Output tutorials
----------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 8.1 Traces
     - :term:`TraceDataset <trace dataset>`, :term:`xarray` reads, wavelets, and :term:`SEG-Y` export.
     - ``seismic-io`` for :term:`SEG-Y` plus a configured site.
     - :download:`01_traces.ipynb <../../../tutorials/08_outputs/01_traces.ipynb>`
   * - 8.2 VTK Outputs For ParaView
     - Domain, surface, plane, and grid :term:`VTK` outputs of fields and properties.
     - ``visual`` plus a configured site.
     - :download:`02_vtk_outputs.ipynb <../../../tutorials/08_outputs/02_vtk_outputs.ipynb>`
   * - 8.3 Wave-Mode Decomposition
     - P and S parts of the particle velocity in VTU and trace outputs.
     - ``visual`` plus a configured site.
     - :download:`03_wave_mode_decomposition.ipynb <../../../tutorials/08_outputs/03_wave_mode_decomposition.ipynb>`

Imaging
-------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 9.1 Objectives And Gradients
     - ``ImagingProblem``, misfits, and gradients.
     - Configured site.
     - :download:`01_objectives_and_gradients.ipynb <../../../tutorials/09_imaging/01_objectives_and_gradients.ipynb>`
   * - 9.2 RTM And LSRTM
     - :term:`RTM` and least-squares RTM on a Marmousi-like model.
     - Configured site.
     - :download:`02_rtm_and_lsrtm.ipynb <../../../tutorials/09_imaging/02_rtm_and_lsrtm.ipynb>`
   * - 9.3 Full-Waveform Inversion
     - Multi-stage :term:`FWI` from a smooth starting model.
     - Configured site.
     - :download:`03_fwi.ipynb <../../../tutorials/09_imaging/03_fwi.ipynb>`
   * - 9.4 Control Types
     - Control families and what each one can express.
     - Configured site.
     - :download:`04_controls.ipynb <../../../tutorials/09_imaging/04_controls.ipynb>`
   * - 9.5 Imaging Parameterizations
     - Elastic parameter charts, cross-talk, and mixed control spaces.
     - Configured site.
     - :download:`05_imaging_parameterizations.ipynb <../../../tutorials/09_imaging/05_imaging_parameterizations.ipynb>`
   * - 9.7 Cartesian Extended Images
     - Compare Vp and Vs gathers from one coupled migration and filter along half-offset.
     - Configured site with extended FWI imaging and Matplotlib.
     - :download:`07_cartesian_extended_images.ipynb <../../../tutorials/09_imaging/07_cartesian_extended_images.ipynb>`
   * - 9.A1 Misfit Functions
     - Misfits against cycle skipping and outliers.
     - Configured site.
     - :download:`01_misfits.ipynb <../../../tutorials/09_imaging/advanced/01_misfits.ipynb>`
   * - 9.A2 Extended Imaging
     - Time-lag and subsurface-offset extended images.
     - Configured site.
     - :download:`02_extended_imaging.ipynb <../../../tutorials/09_imaging/advanced/02_extended_imaging.ipynb>`

Performance
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 40 20 16

   * - Notebook
     - Focus
     - Requirements
     - File
   * - 10.1 Performance
     - Run timings, resources, problem size, and source and receiver grouping.
     - Configured site.
     - :download:`01_performance.ipynb <../../../tutorials/10_performance/01_performance.ipynb>`

Related User Guide Pages
------------------------

- :doc:`../user_guide/physics_materials_boundaries`
- :doc:`../user_guide/api_to_contracts`
- :doc:`../user_guide/projects_jobs_sites`
- :doc:`../user_guide/site_configuration`
- :doc:`../user_guide/velocity_models_coordinates`
- :doc:`../user_guide/mesh_generation_adaptivity`
- :doc:`../user_guide/surveys_sources_receivers`
- :doc:`../user_guide/traces_paraview_outputs`
- :doc:`../user_guide/imaging`
- :doc:`../glossary`
