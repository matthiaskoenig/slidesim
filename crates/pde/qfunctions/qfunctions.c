/* The QFunctions of the headers here, exported for Rust: a CEED_QFUNCTION is static. Each
   wrapper also refers to the location string CEED_QFUNCTION defines, which is otherwise unused. */
#include "afc.h"
#include "geometry.h"
#include "mass.h"
#include "transport.h"
#include "velocity.h"

#define EXPORT(name)                                                                                      \
  int voxstrata_pde_##name(void *ctx, CeedInt Q, const CeedScalar *const *in, CeedScalar *const *out) { \
    (void)name##_loc;                                                                                     \
    return name(ctx, Q, in, out);                                                                         \
  }

EXPORT(SetupGeometry2D)
EXPORT(SetupGeometry3D)
EXPORT(QuadraturePoints2D)
EXPORT(QuadraturePoints3D)
EXPORT(Mass)
EXPORT(Values)
EXPORT(Transport2D)
EXPORT(Transport3D)
EXPORT(Velocity2D)
EXPORT(Velocity3D)

EXPORT(ConvexFlux)
EXPORT(ConvexJacobian)
EXPORT(AffineJacobian)
