Control sensitivities
=====================

A material control maps a vector of real coefficients to properties sampled
on the simulation mesh. A Born job applies the derivative of the modeled
data to one control direction. An adjoint job maps data residuals back to
the control space. The two actions must use the same mesh, reference
model, acquisition, trace units and inner products. See :doc:`imaging` for
the supported job families.

A conductivity direction
------------------------

The :download:`EM survey example <../../../examples/em_survey.py>` binds a
tensor hat control with identifier ``sigma`` to conductivity. Its logarithmic
transform makes each coefficient a dimensionless contrast against the
reference conductivity. A positive increment increases conductivity. Each
direction includes the fixed zero rim of the grid. Use the same flattened
node order as the original control.

.. code-block:: python

   import h5py
   import numpy as np
   from frequensolve import em, imaging

   # The 2D example has five north nodes and four depth nodes.
   direction = np.zeros((5, 4))
   direction[2, 1] = 1
   with h5py.File("direction.h5", "w") as handle:
       handle["controls/sigma"] = direction.ravel(order="F")

   born = imaging.ControlGradientJob(
       "conductivity_column", simulation, [4.0], kind="born",
       direction="direction.h5", gram_derivative="total",
   )

The total derivative includes the material dependence of the DPG test
norm. Hold the exterior MT excitation fixed. To check this column, compare
against a centered difference of two forward runs on the same mesh. Sweep
the perturbation size until the truncation error decreases and the solve
or floating-point error starts to dominate.

From station fields to MT data
------------------------------

For the ``field`` receiver group, read the baseline and Born increment from
their respective frequency shards. See :doc:`physics_materials_boundaries`
for the station conventions.

.. code-block:: python

   fields = em.read_fields(forward_shard, frequency_hz=4.0)
   delta = em.read_fields(born_shard, frequency_hz=4.0, group="field_inc")
   mt = em.MTResponse(fields, frequency_hz=4.0, dimension=2)
   column = mt.jvp(delta)

The last two axes of ``column`` have shape (3, 2). The top two rows are
impedance increments and the last row is the vertical magnetic transfer
increment. Both horizontal magnetic fields contribute to the derivative
of the denominator. Normalize these rows to compatible uncertainties
before computing a misfit.

For a transfer-space covector ``w``, the receiver-space covector is
``mt.vjp(w)``. Check the real inner products before handing it to a native
adjoint. Apply the adjoint of any SI conversion, channel selection and
weighting as well. The receiver covector alone contains no material
gradient.

.. code-block:: python

   np.testing.assert_allclose(
       np.vdot(column, w).real,
       np.vdot(delta, mt.vjp(w)).real,
       rtol=1e-10, atol=1e-12,
   )

The small example builds a real Jacobian from the real and imaginary parts
of six Born columns and solves a damped least-squares problem. This makes
each sensitivity inspectable. For a larger control space, first validate
the complete matrix-free forward and reverse actions on the same small
problem, including the effect of trace normalization and data weights.
