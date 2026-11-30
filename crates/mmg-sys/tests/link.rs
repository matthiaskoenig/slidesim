//! The bindings link and call Mmg: a mesh of one tetrahedron is set, checked and freed.

use mmg_sys::*;
use std::ptr;

#[test]
fn init_check_and_free_a_tetrahedron() {
    let mut mesh: MMG5_pMesh = ptr::null_mut();
    let mut met: MMG5_pSol = ptr::null_mut();
    let mut ls: MMG5_pSol = ptr::null_mut();
    // SAFETY: the pointers are Mmg's to allocate; the arrays have the sizes set by
    // MMG3D_Set_meshSize (4 vertices, 1 tetrahedron); the mesh is freed once.
    unsafe {
        assert_eq!(mmg_sys_init(&mut mesh, &mut met, &mut ls), 1);
        assert!(!mesh.is_null() && !met.is_null() && !ls.is_null());
        assert_eq!(MMG3D_Set_meshSize(mesh, 4, 1, 0, 0, 0, 0), 1);
        let mut vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(
            MMG3D_Set_vertices(mesh, vertices.as_mut_ptr(), ptr::null_mut()),
            1
        );
        let mut tetrahedron: [mmg_sys_int; 4] = [1, 2, 3, 4];
        assert_eq!(
            MMG3D_Set_tetrahedra(mesh, tetrahedron.as_mut_ptr(), ptr::null_mut()),
            1
        );
        assert_eq!(MMG3D_Chk_meshData(mesh, met), 1);
        assert_eq!(mmg_sys_free(&mut mesh, &mut met, &mut ls), 1);
    }
}
