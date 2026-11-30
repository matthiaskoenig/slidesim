/* The variadic calls of Mmg's 3D library with a fixed argument list (see wrapper.h). */
#include "mmg/mmg3d/libmmg3d.h"

int mmg_sys_init(MMG5_pMesh *mesh, MMG5_pSol *met, MMG5_pSol *ls) {
  return MMG3D_Init_mesh(MMG5_ARG_start, MMG5_ARG_ppMesh, mesh, MMG5_ARG_ppMet, met,
                         MMG5_ARG_ppLs, ls, MMG5_ARG_end);
}

int mmg_sys_free(MMG5_pMesh *mesh, MMG5_pSol *met, MMG5_pSol *ls) {
  return MMG3D_Free_all(MMG5_ARG_start, MMG5_ARG_ppMesh, mesh, MMG5_ARG_ppMet, met,
                        MMG5_ARG_ppLs, ls, MMG5_ARG_end);
}
