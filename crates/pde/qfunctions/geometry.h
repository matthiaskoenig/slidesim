/// @file
/// Geometry of P1 simplices at quadrature points (triangles in 2D, tetrahedra in 3D), for the
/// operators of mass.h and transport.h.
#pragma once

#include <ceed/types.h>

/// The components of the quadrature data per point: w det(J), then the inverse Jacobian
/// dX_j/dx_c (reference coordinates X, physical coordinates x) at 1 + 2 j + c.
#define GEOMETRY_2D_SIZE 5

/// The components of the quadrature data per point in 3D: w det(J), then the inverse Jacobian
/// dX_j/dx_c at 1 + 3 j + c (row by row, as in 2D).
#define GEOMETRY_3D_SIZE 10

/// The quadrature data of the points (see GEOMETRY_2D_SIZE).
///
/// Inputs: dx (the Jacobian of the coordinates, dx_c/dX_j at [j][c]), w (quadrature weights).
/// Output: q_data.
///
/// A non-positive det(J) (an inverted or degenerate element) is stored as it is, for the caller
/// to find.
CEED_QFUNCTION(SetupGeometry2D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*J)[2][CEED_Q_VLA] = (const CeedScalar(*)[2][CEED_Q_VLA])in[0];
  const CeedScalar *w                 = in[1];
  CeedScalar(*q_data)[CEED_Q_VLA]     = (CeedScalar(*)[CEED_Q_VLA])out[0];

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    // a_cj = dx_c/dX_j
    const CeedScalar a00 = J[0][0][i], a01 = J[1][0][i], a10 = J[0][1][i], a11 = J[1][1][i];
    const CeedScalar det = a00 * a11 - a01 * a10;

    q_data[0][i] = w[i] * det;
    q_data[1][i] = a11 / det;
    q_data[2][i] = -a01 / det;
    q_data[3][i] = -a10 / det;
    q_data[4][i] = a00 / det;
  }
  return 0;
}

/// The physical coordinates of the quadrature points.
///
/// Input: x (the coordinates interpolated to the points, [c]). Output: the same, stored per point.
CEED_QFUNCTION(QuadraturePoints2D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*x)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  CeedScalar(*x_q)[CEED_Q_VLA]     = (CeedScalar(*)[CEED_Q_VLA])out[0];

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    x_q[0][i] = x[0][i];
    x_q[1][i] = x[1][i];
  }
  return 0;
}

/// The quadrature data of the points in 3D (see GEOMETRY_3D_SIZE), as SetupGeometry2D.
///
/// Inputs: dx (the Jacobian of the coordinates, dx_c/dX_j at [j][c]), w (quadrature weights).
/// Output: q_data.
CEED_QFUNCTION(SetupGeometry3D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*J)[3][CEED_Q_VLA] = (const CeedScalar(*)[3][CEED_Q_VLA])in[0];
  const CeedScalar *w                 = in[1];
  CeedScalar(*q_data)[CEED_Q_VLA]     = (CeedScalar(*)[CEED_Q_VLA])out[0];

  // Without CeedPragmaSIMD: its 20 arrays need more runtime alias checks than clang's
  // vectorizer takes (wasm32 warns that the requested vectorization failed); the geometry is set
  // up once per discretization.
  for (CeedInt i = 0; i < Q; i++) {
    // a_cj = dx_c/dX_j
    const CeedScalar a00 = J[0][0][i], a01 = J[1][0][i], a02 = J[2][0][i];
    const CeedScalar a10 = J[0][1][i], a11 = J[1][1][i], a12 = J[2][1][i];
    const CeedScalar a20 = J[0][2][i], a21 = J[1][2][i], a22 = J[2][2][i];
    // The cofactors of the first column, then the determinant.
    const CeedScalar c00 = a11 * a22 - a12 * a21, c10 = a02 * a21 - a01 * a22, c20 = a01 * a12 - a02 * a11;
    const CeedScalar det = a00 * c00 + a10 * c10 + a20 * c20;

    q_data[0][i] = w[i] * det;
    // b_jc = dX_j/dx_c, the inverse: the adjugate over the determinant.
    q_data[1][i] = c00 / det;
    q_data[2][i] = c10 / det;
    q_data[3][i] = c20 / det;
    q_data[4][i] = (a12 * a20 - a10 * a22) / det;
    q_data[5][i] = (a00 * a22 - a02 * a20) / det;
    q_data[6][i] = (a02 * a10 - a00 * a12) / det;
    q_data[7][i] = (a10 * a21 - a11 * a20) / det;
    q_data[8][i] = (a01 * a20 - a00 * a21) / det;
    q_data[9][i] = (a00 * a11 - a01 * a10) / det;
  }
  return 0;
}

/// The physical coordinates of the quadrature points in 3D, as QuadraturePoints2D.
CEED_QFUNCTION(QuadraturePoints3D)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar(*x)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  CeedScalar(*x_q)[CEED_Q_VLA]     = (CeedScalar(*)[CEED_Q_VLA])out[0];

  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    x_q[0][i] = x[0][i];
    x_q[1][i] = x[1][i];
    x_q[2][i] = x[2][i];
  }
  return 0;
}
