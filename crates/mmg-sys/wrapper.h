/* Headers for bindgen: Mmg's 3D library, plus the shim (shim.c). */
#include "mmg/mmg3d/libmmg3d.h"

/* MMG5_int, Mmg's integer of indices and counts, is a macro, which bindgen does not translate. */
typedef MMG5_int mmg_sys_int;

/* MMG3D_Init_mesh and MMG3D_Free_all (variadic) of a mesh, its metric and its level set:
   MMG5_ARG_start, MMG5_ARG_ppMesh, mesh, MMG5_ARG_ppMet, met, MMG5_ARG_ppLs, ls, MMG5_ARG_end.
   Each returns what the call of Mmg returns (1 on success). */
int mmg_sys_init(MMG5_pMesh *mesh, MMG5_pSol *met, MMG5_pSol *ls);
int mmg_sys_free(MMG5_pMesh *mesh, MMG5_pSol *met, MMG5_pSol *ls);
