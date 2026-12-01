/// @file
/// Darcy velocity: u = -D grad p at the quadrature points, in 2D and 3D, with D (the permeability
/// over the viscosity, K / mu) from the point data of transport.h.
#pragma once

#include <ceed/types.h>

#include "geometry.h"
#include "transport.h"

/// u = -D grad p, with D00, D01, D11 at components 1, 2, 3 of the point data
/// (TRANSPORT_DATA_2D_SIZE components; the others are not read).
///
/// Inputs: dp (reference gradient of the pressure, [j]), q_data (geometry.h), p_data
/// (transport.h). Output: u (the velocity per point, [c]).
CEED_QFUNCTION(Velocity2D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*dp)[CEED_Q_VLA]     = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  const CeedScalar(*q_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[1];
  const CeedScalar(*p_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[2];
  CeedScalar(*u)[CEED_Q_VLA]            = (CeedScalar(*)[CEED_Q_VLA])out[0];

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    // b_jc = dX_j/dx_c
    const CeedScalar b00 = q_data[1][i], b01 = q_data[2][i], b10 = q_data[3][i], b11 = q_data[4][i];
    const CeedScalar D00 = p_data[1][i], D01 = p_data[2][i], D11 = p_data[3][i];
    // The physical gradient: dp/dx_c = sum_j dp/dX_j b_jc.
    const CeedScalar p0 = dp[0][i] * b00 + dp[1][i] * b10;
    const CeedScalar p1 = dp[0][i] * b01 + dp[1][i] * b11;

    u[0][i] = -(D00 * p0 + D01 * p1);
    u[1][i] = -(D01 * p0 + D11 * p1);
  }
  return 0;
}

/// Velocity2D in 3D: D00, D01, D02, D11, D12, D22 at components 1 to 6 of the point data
/// (TRANSPORT_DATA_3D_SIZE components; the others are not read).
///
/// Inputs: dp (reference gradient of the pressure, [j]), q_data (geometry.h, GEOMETRY_3D_SIZE),
/// p_data (transport.h). Output: u (the velocity per point, [c]).
CEED_QFUNCTION(Velocity3D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*dp)[CEED_Q_VLA]     = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  const CeedScalar(*q_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[1];
  const CeedScalar(*p_data)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[2];
  CeedScalar(*u)[CEED_Q_VLA]            = (CeedScalar(*)[CEED_Q_VLA])out[0];

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    // b_jc = dX_j/dx_c
    const CeedScalar b00 = q_data[1][i], b01 = q_data[2][i], b02 = q_data[3][i];
    const CeedScalar b10 = q_data[4][i], b11 = q_data[5][i], b12 = q_data[6][i];
    const CeedScalar b20 = q_data[7][i], b21 = q_data[8][i], b22 = q_data[9][i];
    const CeedScalar D00 = p_data[1][i], D01 = p_data[2][i], D02 = p_data[3][i];
    const CeedScalar D11 = p_data[4][i], D12 = p_data[5][i], D22 = p_data[6][i];
    // The physical gradient: dp/dx_c = sum_j dp/dX_j b_jc.
    const CeedScalar p0 = dp[0][i] * b00 + dp[1][i] * b10 + dp[2][i] * b20;
    const CeedScalar p1 = dp[0][i] * b01 + dp[1][i] * b11 + dp[2][i] * b21;
    const CeedScalar p2 = dp[0][i] * b02 + dp[1][i] * b12 + dp[2][i] * b22;

    u[0][i] = -(D00 * p0 + D01 * p1 + D02 * p2);
    u[1][i] = -(D01 * p0 + D11 * p1 + D12 * p2);
    u[2][i] = -(D02 * p0 + D12 * p1 + D22 * p2);
  }
  return 0;
}
