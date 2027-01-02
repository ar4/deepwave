# Deferred propagator research

These files preserve unreleased elastic TTI work. They are not part of the Deepwave package, distribution, supported API, or release test suite. They are historical research snapshots; imports and shared interfaces may require adaptation before use.

Elastic TTI needs an established heterogeneous discretization with independently checked interface physics and differentiable vacuum handling. The previous cross-stiffness limiter produced NaN model gradients at a supported vacuum free surface.

*(The viscoelastic propagator previously parked here graduated into Deepwave 0.2.0 as `deepwave.viscoelastic` with an exact 3-D plane-strain 2-D formulation, explicit `(q_k, q_s)` quality factors, differentiable `qpqs_to_qkqs` / `qkqs_to_qpqs` conversion with passivity checking, and compiled CPU/CUDA C-PML and M-PML kernels.)*
