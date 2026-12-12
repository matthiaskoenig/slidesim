# Licenses

voxstrata is MIT licensed ([`LICENSE`](https://github.com/matthiaskoenig/voxstrata/blob/main/LICENSE)).

## Third-party licenses

The native dependencies are linked into voxstrata (`deps/versions.env` pins their versions):

| Dependency | License |
| --- | --- |
| PETSc | BSD-2-Clause |
| libCEED | BSD-2-Clause |
| PT-Scotch (Scotch) | CeCILL-C |
| Mmg | LGPL-3.0-or-later |
| f2cblaslapack (PETSc's C translation of the reference BLAS and LAPACK) | LAPACK's modified BSD license |

Mmg, the remesher of the generated meshes, is linked statically into PETSc (natively into
`libpetsc.so`, in WebAssembly into the module), with the patches of
[`scripts/deps/patches`](https://github.com/matthiaskoenig/voxstrata/tree/main/scripts/deps/patches).
The bindings of Mmg's 3D library (`crates/mmg-sys`) bind the same Mmg, linked through PETSc.
The LGPL lets a user relink voxstrata with another or a modified Mmg; since voxstrata is built from
source (`scripts/deps/build-native.sh`, `scripts/deps/build-wasi.sh`), its build is the way to do
so. voxstrata itself stays MIT.

The mesher builds on three Rust crates (`Cargo.lock` pins their versions):

| Dependency | License |
| --- | --- |
| spade (constrained Delaunay triangulation) | MIT OR Apache-2.0 |
| rstar (R-tree) | MIT OR Apache-2.0 |
| robust (exact geometric predicates) | MIT OR Apache-2.0 |

bison and flex are build tools of PT-Scotch only and are not linked. MPI, and the compression
libraries Scotch uses, come from the system.

The cell models run on [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (MIT),
whose engine links SUNDIALS (BSD-3-Clause) and parts of SuiteSparse (KLU and BTF:
LGPL-2.1-or-later; AMD and COLAMD: BSD-3-Clause); its
[licenses page](https://matthiaskoenig.github.io/sbmlsim-core/licenses/) has the details.

No dependency is under the GPL. Every build of voxstrata (native and in the browser, 2D and 3D)
is MIT, with its dependencies under the licenses above. The 3D meshes are cut by the same Mmg.
