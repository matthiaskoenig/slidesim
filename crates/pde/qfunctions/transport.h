/// @file
/// Transport: the Galerkin weak form of shift m u + vel . grad u - div(D grad u), in 2D and 3D,
/// with the coefficients given at the quadrature points. The reaction is not here: it is lumped (a
/// diagonal, see crates/pde/src/operators.rs), as are the low-order terms of algebraic flux
/// correction.
#pragma once

#include <ceed/types.h>

#include "geometry.h"

/// The components of the point data per point in 2D: m (the factor of u_t, for example the
/// porosity), the symmetric diffusion tensor D as D00, D01, D11, and the velocity vel0, vel1.
#define TRANSPORT_DATA_2D_SIZE 6

/// The components of the point data per point in 3D: m, D as D00, D01, D02, D11, D12, D22, and
/// the velocity vel0, vel1, vel2.
#define TRANSPORT_DATA_3D_SIZE 10

/// The terms the operator applies (TransportContext.terms): the steady terms
/// vel . grad u - div(D grad u); the mass term m u; or the Jacobian of an implicit step,
/// shift m u plus the steady terms.
#define TRANSPORT_STEADY 0
#define TRANSPORT_MASS 1
#define TRANSPORT_JACOBIAN 2

/// The context: the shift of an implicit time step (for TRANSPORT_JACOBIAN), and the terms
/// (TRANSPORT_STEADY, TRANSPORT_MASS or TRANSPORT_JACOBIAN, as a scalar).
struct TransportContext {
  CeedScalar shift;
  CeedScalar terms;
};

/// The weak form against the test function v:
///
/// int a m u v + b (vel . grad u) v + b (D grad u) . grad v,
///
/// with a = 0, b = 1 for the steady terms; a = 1, b = 0 for the mass term; and a = shift, b = 1
/// for the Jacobian.
///
/// Inputs: u, du (reference gradient, [j]), q_data (geometry.h, GEOMETRY_2D_SIZE), p_data
/// (TRANSPORT_DATA_2D_SIZE).
/// Outputs: v (against the test functions), dv (against their reference gradients, [j]).
CEED_QFUNCTION(Transport2D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const struct TransportContext *c      = (const struct TransportContext *)ctx;
  const CeedScalar              *u      = in[0];
  const CeedScalar(*du)[CEED_Q_VLA]     = (const CeedScalar(*)[CEED_Q_VLA])in[1];
  const CeedScalar(*q_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[2];
  const CeedScalar(*p_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[3];
  CeedScalar       *v                   = out[0];
  CeedScalar(*dv)[CEED_Q_VLA]           = (CeedScalar(*)[CEED_Q_VLA])out[1];
  const CeedScalar a = c->terms == TRANSPORT_MASS ? 1.0 : (c->terms == TRANSPORT_JACOBIAN ? c->shift : 0.0);
  const CeedScalar b = c->terms == TRANSPORT_MASS ? 0.0 : 1.0;

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    const CeedScalar wdetJ = q_data[0][i];
    // b_jc = dX_j/dx_c
    const CeedScalar b00 = q_data[1][i], b01 = q_data[2][i], b10 = q_data[3][i], b11 = q_data[4][i];
    const CeedScalar m   = p_data[0][i];
    const CeedScalar D00 = p_data[1][i], D01 = p_data[2][i], D11 = p_data[3][i];
    const CeedScalar vel0 = p_data[4][i], vel1 = p_data[5][i];
    // The physical gradient: du/dx_c = sum_j du/dX_j b_jc.
    const CeedScalar g0 = du[0][i] * b00 + du[1][i] * b10;
    const CeedScalar g1 = du[0][i] * b01 + du[1][i] * b11;
    // The terms against v, and the diffusive flux D grad u against grad v.
    const CeedScalar value = a * m * u[i] + b * (vel0 * g0 + vel1 * g1);
    const CeedScalar f0    = b * (D00 * g0 + D01 * g1);
    const CeedScalar f1    = b * (D01 * g0 + D11 * g1);

    v[i]     = wdetJ * value;
    dv[0][i] = wdetJ * (b00 * f0 + b01 * f1);
    dv[1][i] = wdetJ * (b10 * f0 + b11 * f1);
  }
  return 0;
}

/// The weak form of Transport2D in 3D.
///
/// Inputs: u, du (reference gradient, [j]), q_data (geometry.h, GEOMETRY_3D_SIZE), p_data
/// (TRANSPORT_DATA_3D_SIZE). Outputs: v (against the test functions), dv (against their
/// reference gradients, [j]).
CEED_QFUNCTION(Transport3D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const struct TransportContext *c      = (const struct TransportContext *)ctx;
  const CeedScalar              *u      = in[0];
  const CeedScalar(*du)[CEED_Q_VLA]     = (const CeedScalar(*)[CEED_Q_VLA])in[1];
  const CeedScalar(*q_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[2];
  const CeedScalar(*p_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[3];
  CeedScalar       *v                   = out[0];
  CeedScalar(*dv)[CEED_Q_VLA]           = (CeedScalar(*)[CEED_Q_VLA])out[1];
  const CeedScalar a = c->terms == TRANSPORT_MASS ? 1.0 : (c->terms == TRANSPORT_JACOBIAN ? c->shift : 0.0);
  const CeedScalar b = c->terms == TRANSPORT_MASS ? 0.0 : 1.0;

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    const CeedScalar wdetJ = q_data[0][i];
    // b_jc = dX_j/dx_c
    const CeedScalar b00 = q_data[1][i], b01 = q_data[2][i], b02 = q_data[3][i];
    const CeedScalar b10 = q_data[4][i], b11 = q_data[5][i], b12 = q_data[6][i];
    const CeedScalar b20 = q_data[7][i], b21 = q_data[8][i], b22 = q_data[9][i];
    const CeedScalar m   = p_data[0][i];
    const CeedScalar D00 = p_data[1][i], D01 = p_data[2][i], D02 = p_data[3][i];
    const CeedScalar D11 = p_data[4][i], D12 = p_data[5][i], D22 = p_data[6][i];
    const CeedScalar vel0 = p_data[7][i], vel1 = p_data[8][i], vel2 = p_data[9][i];
    // The physical gradient: du/dx_c = sum_j du/dX_j b_jc.
    const CeedScalar g0 = du[0][i] * b00 + du[1][i] * b10 + du[2][i] * b20;
    const CeedScalar g1 = du[0][i] * b01 + du[1][i] * b11 + du[2][i] * b21;
    const CeedScalar g2 = du[0][i] * b02 + du[1][i] * b12 + du[2][i] * b22;
    // The terms against v, and the diffusive flux D grad u against grad v.
    const CeedScalar value = a * m * u[i] + b * (vel0 * g0 + vel1 * g1 + vel2 * g2);
    const CeedScalar f0    = b * (D00 * g0 + D01 * g1 + D02 * g2);
    const CeedScalar f1    = b * (D01 * g0 + D11 * g1 + D12 * g2);
    const CeedScalar f2    = b * (D02 * g0 + D12 * g1 + D22 * g2);

    v[i]     = wdetJ * value;
    dv[0][i] = wdetJ * (b00 * f0 + b01 * f1 + b02 * f2);
    dv[1][i] = wdetJ * (b10 * f0 + b11 * f1 + b12 * f2);
    dv[2][i] = wdetJ * (b20 * f0 + b21 * f1 + b22 * f2);
  }
  return 0;
}
