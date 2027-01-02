Custom PDE with ``deepwave.ops``
================================

When your research needs a wave equation that Deepwave does not ship out of the
box, :mod:`deepwave.ops` lets you assemble it in pure Python while keeping
native C/CUDA finite-difference speed, C-PML absorption, sparse source/receiver
operations, and Revolve binomial checkpointing.

This example implements a spatially varying damped scalar wave equation,
:math:`u_{tt} + \gamma(y, x)\, u_t = c^2 \nabla^2 u + f`, in one short step
function and inverts for the unknown damping anomaly :math:`\gamma(y, x)` using
PyTorch's Adam optimiser:

.. code-block:: python

    from deepwave import ops

    pml_profiles = ops.cpml_profiles(
        (ny, nx), (dx, dx), dt, max_vel=1500.0,
        pml_width=pml_width, accuracy=4, pml_freq=freq, device=device,
    )

    def step_fn(t, state, inputs):
        c_t, g_t, s_t = inputs
        u, u_prev, psi_y, psi_x, zeta_y, zeta_x = state
        lap, (psi_y, psi_x), (zeta_y, zeta_x) = ops.laplacian_cpml(
            u,
            (dx, dx),
            accuracy=4,
            pml_profiles=pml_profiles,
            pml_width=pml_width,
            psi=(psi_y, psi_x),
            zeta=(zeta_y, zeta_x),
        )
        u_next = (
            2.0 * u - u_prev + (c_t * dt) ** 2 * lap + g_t * dt * u_prev
        ) / (1.0 + g_t * dt)
        u_next = ops.scatter_add(u_next, s_t[:, t, :], src_loc, scale=1.0)
        rec_t = ops.gather(u_next, rec_loc)
        return (u_next, u, psi_y, psi_x, zeta_y, zeta_x), rec_t

    final_state, rec_list = ops.revolve_time_loop(
        step_fn, init, (c, gamma, wavelet), nt, n_checkpoints=16
    )

After 35 Adam iterations starting from :math:`\gamma = 0`, the localised
damping anomaly is recovered cleanly:

.. image:: example_custom_pde.jpg

`Full example code <https://github.com/ar4/deepwave/blob/master/docs/example_custom_pde.py>`_
