Material fields and joint inversion
===================================

Use a material field for an independent input. Use an ordinary expression for
a property computed from other inputs. A control tells the optimizer how it may
change a field. This distinction lets several experiments share one physical
unknown while keeping separate acquisition, data, boundary conditions and
forward meshes.

Define a reservoir
------------------

.. code-block:: python

    import frequensolve as fs
    from frequensolve import imaging as im
    from frequensolve import rock_physics as rock

    u = fs.ureg
    phi = fs.MaterialField("porosity", 0.20)
    water = fs.MaterialField("water_saturation", 0.55)
    n = fs.MaterialField("saturation_exponent", 2.0)
    brine = 4 * u.S / u.m

    sigma_model = rock.archie(phi, water, brine_conductivity=brine, n=n)
    frame = rock.Frame(dry_bulk=10*u.GPa, shear=5*u.GPa,
                       mineral_bulk=37*u.GPa, mineral_density=2650*u.kg/u.m**3)
    fluids = (rock.Fluid(2.2*u.GPa, 1000*u.kg/u.m**3),
              rock.Fluid(0.8*u.GPa, 800*u.kg/u.m**3))
    elastic = rock.gassmann(phi, water, frame=frame, fluids=fluids)

    seismic_model.add_layer(name="reservoir", properties={
        "vp": elastic.vp, "vs": elastic.vs, "rho": elastic.rho,
    })
    em_model.add_layer(name="reservoir", physics="em:geophysics",
                       properties={"conductivity": sigma_model})

This example assumes each layered model already has a top surface. Add the
bottom surface and the remaining survey definitions as usual. The formulas
describe absolute properties. Wood mixing uses the water saturation as the
first fluid fraction and the remainder as the second. Supply positive moduli
and physically admissible input ranges. Archie requires strictly positive
fractions when differentiating variable exponents. The named laws check units
and available input values. File-backed values and all optimizer trials must
also respect their domains.

Reusing a field in two expressions registers one underlying input per layer.
A direct assignment such as ``vp=vp`` can also supply a dependent property
such as ``rho=rock.gardner(vp)``. The familiar ``fs.prop("vp")`` still
references a property in its own layer. The SDK saves the independent
field's identity with the model. After loading, use
``sim.model.layers["reservoir"].material_field("porosity")`` to recover
the handle. Creating another field with the same label declares a different
unknown. Reuse the handle or its saved copy when sharing an input.

Select independent controls
---------------------------

.. code-block:: python

    controls = im.ControlSpace(
        phi.mesh(frequency=6*u.Hz, epw=2, limits=(0.05, 0.4)),
        water.mesh(frequency=3*u.Hz, epw=1.5, transform="logit"),
        n.scalar(limits=(1.3, 3.0)),
    )

``im.MeshParameters(phi, ...)`` and ``im.ScalarParameter(n, ...)`` are
equivalent to the field methods. A scalar has a constant reference and one
coefficient. The physical limits become bounds on the update. For example,
a reference of 2 and limits of 1.3 and 3 permit additive updates from
−0.7 to 1. The logit transform maps a reference in the open unit interval to
an unconstrained update. Transforms act before evaluating the rock laws.

Start with coarse wavefield roots. Control frequency and EPW determine each
property basis independently of the survey frequencies and solution mesh.
Supply ``artifact=`` for an explicit HDF5 location. In a deferred sum, relative
control artifact names resolve from the first project's directory. Shared
controls must agree on subdomain, basis identity, transform, bounds, units,
reference and state. A successful registry match is required even when the
coefficient counts agree. Use separate handles on different domains and a
soft constraint when the meshes cannot share a basis. A field used on more
than one layer in a survey needs an explicit ``subdomain=`` selection.

Combine surveys
---------------

.. code-block:: python

    wave = im.ImagingProblem(seismic, observed=seismic_data, frequencies=[3, 5],
                             gram_derivative="total", site=site, name="wave")
    mt = im.ImagingProblem(em_sim, observed=field_data, frequencies=[1, 4],
                           site=site, name="mt")
    joint = (wave + 0.5 * mt).with_controls(controls)
    lin = joint.linearize()
    print(lin.value, lin.report, lin.space.sizes)

    run = im.FWI(joint, [
        im.Stage(iterations=3, active=[phi]),
        im.Stage(iterations=5, active=[phi, water, n]),
    ])
    result = run.run()

This illustrates the authoring API. Execution depends on the native derivative
coverage described below. Omitting controls creates an unbound survey. Each survey binds only the inputs
present in its model. An unused input raises an error. A child with no active
inputs is rejected. Use a separate measurement misfit for each acquisition.
For waveform noise use ``im.Misfit.l2(noise_std=...)`` with the existing trace
unit conventions. The multiplier 0.5 scales the MT loss, gradient and normal
operator by 0.5. The normal operator applies each child to the appropriate
blocks and sums their transposes without building a dense joint Jacobian.
An omitted stage frequency list preserves each survey's frequencies.

Exact and uncertain relationships
---------------------------------

To remove density as a free variable, assign a density expression directly or
make a separate unbound view with
``wave.parameterized(subdomain="reservoir", rho=rock.gardner(vp))``.
To keep independent velocity, density and conductivity controls, assign
each of those fields directly to the appropriate model and use, for example,

.. code-block:: python

    coupled = (wave + mt).with_controls(im.ControlSpace(
        vp.mesh(frequency=5*u.Hz, epw=2),
        rho.mesh(frequency=4*u.Hz, epw=2),
        sigma.mesh(frequency=3*u.Hz, epw=2, transform="log"),
    )).with_penalties(
        im.Match(rho, rock.gardner(vp), std=100*u.kg/u.m**3),
        im.CrossGradient(vp, sigma, std=1.e-5*(u.m/u.s)*(u.S/u.m)/u.m**2),
    )

The two examples describe different model choices. Each penalty contributes
once per model. Match computes half the volume mean of the squared difference
divided by the variance. CrossGradient uses the squared norm of the spatial
cross product in physical coordinates, with lengths in metres. A bare
standard deviation uses the left operand's units for Match or the product
of field units per square metre for CrossGradient. Both sides are differentiated.
``weight=`` scales the complete penalty. A fixed calibration can be a quantity.
Every field in a penalty currently needs a bound control, even if frozen in a stage.

Numerical considerations
------------------------

* Charge-corrected MT requires direct conductivity. An arbitrary Archie
  expression cannot use this path.
* The default geological operators run locally with SciPy and PyVista.
  They use constant reference values and cached sparse maps on the linear
  geometry saved in property artifacts. On distinct meshes they interpolate
  to the vertices of the finer subdivision and require coverage there.
  Match uses lumped nodal volume. CrossGradient uses piecewise linear
  gradients on a simplex subdivision. Curved geometry and nonmatching
  meshes can introduce quadrature error. Check prior sensitivity to resolution.
  Mesh stencils for the MT solver require host staging.
