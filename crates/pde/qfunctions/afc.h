/// Convex algebraic flux correction on owned P1 graph edges.
#pragma once

#include <ceed/types.h>
#ifndef CEED_RUNNING_JIT_PASS
#include <math.h>
#endif

/// Inputs are endpoint states, rates, bounds [max,min], and edge [m,d,l_ij,l_ji,lambda].
/// The two signed outputs are summed into the corresponding nodes. The branch is retained for
/// a Jacobian at any shift, including when a flux equals its bound at a plateau.
CEED_QFUNCTION(ConvexFlux)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar (*bi)[CEED_Q_VLA] = (const CeedScalar (*)[CEED_Q_VLA])in[4];
  const CeedScalar (*bj)[CEED_Q_VLA] = (const CeedScalar (*)[CEED_Q_VLA])in[5];
  const CeedScalar (*e)[CEED_Q_VLA] = (const CeedScalar (*)[CEED_Q_VLA])in[6];
  CeedScalar (*flux)[CEED_Q_VLA] = (CeedScalar (*)[CEED_Q_VLA])out[0];
  CeedPragmaSIMD for (CeedInt k = 0; k < Q; k++) {
    const CeedScalar u = in[0][k], v = in[1][k], lambda = e[4][k];
    const CeedScalar f = e[0][k] * (in[2][k] - in[3][k]) + e[1][k] * (u - v);
    CeedScalar hi = 0, lo = 0, hj = 0, lj = 0;
    if (lambda > 0) {
      const CeedScalar ui = u + (e[2][k] / lambda) * (v - u);
      const CeedScalar uj = v + (e[3][k] / lambda) * (u - v);
      hi = fmax(0., lambda * (bi[0][k] - ui));
      lo = fmin(0., lambda * (bi[1][k] - ui));
      hj = fmax(0., lambda * (bj[0][k] - uj));
      lj = fmin(0., lambda * (bj[1][k] - uj));
    }
    const CeedScalar bound = f > 0 ? fmin(hi, -lj) : fmax(lo, -hj);
    const CeedScalar limited = f > 0 ? fmin(f, bound) : fmax(f, bound);
    flux[0][k] = limited;
    flux[1][k] = -limited;
    out[1][k] = limited == f && f != bound ? 0 : limited == 0 ? 1 : limited == hi || limited == lo ? 2 : 3;
  }
  return 0;
}

/// Edge blocks in PETSc COO order ii, ij, ji, jj, using the branch chosen by ConvexFlux.
CEED_QFUNCTION(ConvexJacobian)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar shift = *(const CeedScalar *)ctx;
  const CeedScalar (*e)[CEED_Q_VLA] = (const CeedScalar (*)[CEED_Q_VLA])in[0];
  CeedScalar (*block)[CEED_Q_VLA] = (CeedScalar (*)[CEED_Q_VLA])out[0];
  CeedPragmaSIMD for (CeedInt k = 0; k < Q; k++) {
    const CeedScalar w = e[1][k] + shift * e[0][k], branch = in[1][k];
    CeedScalar g = 0, h = 0;
    if (branch == 0) { g = w; h = -w; }
    else if (branch == 2) { g = e[2][k] - e[4][k]; h = -e[2][k]; }
    else if (branch == 3) { g = e[3][k]; h = e[4][k] - e[3][k]; }
    block[0][k] = w - g;
    block[1][k] = -w - h;
    block[2][k] = -w + g;
    block[3][k] = w + h;
  }
  return 0;
}

CEED_QFUNCTION(AffineJacobian)(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) {
  const CeedScalar shift = *(const CeedScalar *)ctx;
  CeedPragmaSIMD for (CeedInt k = 0; k < Q; k++) out[0][k] = in[0][k] + shift * in[1][k];
  return 0;
}
