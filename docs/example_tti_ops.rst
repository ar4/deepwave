Tilted transverse isotropy (TTI) with ``deepwave.ops``
======================================================

This example shows how to build a research-grade 2-D acoustic tilted
transversely isotropic (TTI) propagator — a PDE that is not one of Deepwave's
ten built-in propagators — directly in Python using :mod:`deepwave.ops`, fuse
the rotated stiffness step with ``torch.compile(fullgraph=True)``, bound
backward memory with :func:`deepwave.ops.revolve_time_loop`, and invert for a
spatially varying dip angle :math:`\theta(y, x)`.

The staggered TTI wave equation uses a symmetric positive definite rotated
velocity-squared tensor :math:`\mathbf{M}(\theta) = \mathbf{R}(\theta)\,\mathrm{diag}(v_\perp^2, v_\parallel^2)\,\mathbf{R}(\theta)^\top`:

.. math::

   \frac{\partial^2 u}{\partial t^2}
   = \nabla \cdot \bigl(\mathbf{M}(\theta)\,\nabla u\bigr) + f,

where :math:`v_\perp = v_{p0}` is the velocity along the symmetry axis and
:math:`v_\parallel = v_{p0}\sqrt{1 + 2\varepsilon}` is the velocity parallel
to the bedding plane. To keep the staggered operator provably symmetric
positive definite and free of checkerboard null modes for heterogeneous
:math:`\theta(y, x)`, the diagonal entries act directly on the native staggered
faces while only the off-diagonal cross-term is cell-centred and mapped back by
its transpose:

.. code-block:: python

    from deepwave import ops

    def _rotate_stiffness(gy, gx, m_yy_f, m_xx_f, m_yx_c):
        gy_c = 0.5 * (gy + torch.roll(gy, -1, dims=-1))
        gx_c = 0.5 * (gx + torch.roll(gx, -1, dims=-2))
        cross_y = m_yx_c * gx_c
        cross_x = m_yx_c * gy_c
        wy = m_yy_f * gy + 0.5 * (cross_y + torch.roll(cross_y, 1, dims=-1))
        wx = m_xx_f * gx + 0.5 * (cross_x + torch.roll(cross_x, 1, dims=-2))
        return wy, wx

    @torch.compile(fullgraph=True)
    def _tti_step_core(
        u, u_prev, psi_y, psi_x, phi_y, phi_x,
        m_yy_f, m_xx_f, m_yx_c, src_t, src_loc, rec_loc,
    ):
        (gy, gx), (psi_y_n, psi_x_n) = ops.staggered_grad_cpml(
            u, (dx, dx), accuracy=4,
            pml_profiles=pml_half, pml_width=pml_width, psi=(psi_y, psi_x),
        )
        wy, wx = _rotate_stiffness(gy, gx, m_yy_f, m_xx_f, m_yx_c)
        div, (phi_y_n, phi_x_n) = ops.staggered_div_cpml(
            (wy, wx), (dx, dx), accuracy=4,
            pml_profiles=pml_int, pml_width=pml_width, phi=(phi_y, phi_x),
        )
        u_next = 2.0 * u - u_prev + (dt**2) * div
        u_next = ops.scatter_add(u_next, src_t, src_loc, scale=1.0)
        rec_t = ops.gather(u_next, rec_loc)
        return u_next, u, psi_y_n, psi_x_n, phi_y_n, phi_x_n, rec_t

    def step_fn(t, state, inputs):
        m_yy_f, m_xx_f, m_yx_c, src_amp = inputs
        u_next, u_cur, py, px, fy, fx, rec_t = _tti_step_core(
            *state, m_yy_f, m_xx_f, m_yx_c, src_amp[:, t, :], src_loc, rec_loc
        )
        return (u_next, u_cur, py, px, fy, fx), rec_t

    _, rec_list = ops.revolve_time_loop(
        step_fn, init_state, (m_yy_f, m_xx_f, m_yx_c, src_amp), nt, n_checkpoints=16
    )

Slicing ``src_amp[:, t, :]`` outside the compiled ``_tti_step_core`` avoids
TorchDynamo recompiling on the Python integer ``t``, while passing the
compiled core into :func:`deepwave.ops.revolve_time_loop` keeps both
``torch.compile(fullgraph=True)`` fusion and logarithmic checkpoint memory.

After 60 Adam iterations starting from a flat (VTI, :math:`\theta = 0`) model,
the tilted elliptical wavefront and the localised :math:`35^\circ` dip-angle
anomaly are recovered cleanly (data misfit reduced by more than 700x):

.. image:: example_tti_ops.jpg

`Full example code <https://github.com/ar4/deepwave/blob/master/docs/example_tti_ops.py>`_
