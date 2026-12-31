Ensemble data assimilation
==========================

Use ``frequensolve.assimilation`` to update a parameter ensemble from scalar
observations. You supply a function that predicts measurements for each
member in the observed units. The smoother works in ensemble space.

Updating a prior
----------------

Each row of the prior describes one member. Columns are unconstrained latent
coordinates. Map these to physical inputs before each forward solve. In this
example the observation measures a bounded response directly::

   import numpy as np
   from frequensolve.assimilation import (
       BoundedParameter, Observation, ObservationBlock, assimilate
   )

   scale = BoundedParameter("scale", 0.5, 1.5)
   prior = np.random.default_rng(17).normal(size=(64, 1))
   reading = Observation("scale-5", 1.1, measured=5, received=6)
   group = ObservationBlock((reading,), error=[0.04])

   def predict(z, blocks):
       for block in blocks:
           yield scale.decode(z)

   steps = assimilate(prior, [group], predict, cutoff=6, inflation=(2, 2))
   posterior = scale.decode(steps[-1].ensemble[:, 0])

The logistic map keeps each parameter inside its prescribed range. It
does not impose spatial, compositional or cross-parameter constraints.
Encode these in the forward model. Inspect ensemble spread as well as the
mean. Parameters need physical interpretation even when a small ensemble
can fit the measurements.

The implementation uses deterministic square-root ES-MDA. Each pass updates
both the mean and centered anomalies. The reciprocals of the error covariance
inflation factors must sum to one. Each forward call receives the updated
ensemble and only the active observation blocks. Yield a real matrix for each
block, with one row per member and columns in ``block.names`` order. Encode
complex responses as separate real and imaginary components with appropriate
noise units and correlations. Each update reports pre-update whitened RMS
innovation and the sum of the information fractions along ensemble directions.

Time and error models
---------------------

* Measurement time, receipt time and cutoff use the same calendar and units.
  A reading enters only once its receipt time is reached. Omit missing data.
  With no eligible readings the update history is empty. Use a unique name
  for each sensor, quantity and vintage. Duplicate names in active data are
  rejected.
* Recompute each new full-history revision from the original prior. Resolve
  corrected readings before passing the new history. Reapplying the entire
  history to the previous posterior counts the same data twice.
* Put correlated observations together. A one-dimensional error array contains
  standard deviations. A square matrix is a positive definite covariance.
  The cutoff selects the corresponding marginal covariance before whitening.
* To model common offsets, pass independent standard deviations ``s`` and
  ``shared=U``, where each column contains signed loadings for one independent
  unit-variance error source. This represents ``diag(s**2) + U @ U.T``.
  For example, one uncertain baseline shared by repeated monitor differences
  contributes one column. Keep its effects together across monitor dates.
* Blocks are independent. The smoother accumulates an ensemble-sized normal
  matrix. For N members and an independent observation block of width B,
  it uses O(N² + NB) workspace in addition to parameters, input data and
  model storage. Full within-block covariances also require O(B²) storage.
  Use diagonal or low-rank errors when justified by the acquisition model.
  The implementation has no automatic localization or model-bias correction.
