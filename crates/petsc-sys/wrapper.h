/* Headers for bindgen: the whole PETSc API, plus the shim (shim.c). */
#include <petsc.h>

/* PETSC_COMM_SELF (MPI_COMM_SELF is a macro whose value depends on the MPI implementation). */
MPI_Comm petsc_sys_comm_self(void);
/* MPI_COMM_WORLD (a macro too), for MPI_Abort. */
MPI_Comm petsc_sys_comm_world(void);

/* MPI_Allreduce arguments: MPIU_INT, MPIU_REAL, MPI_SUM, MPI_MAX; MPIU_SCALAR, the type of
   PetscScalar (the same as MPIU_REAL in a real build), for PetscSF. */
MPI_Datatype petsc_sys_mpiu_int(void);
MPI_Datatype petsc_sys_mpiu_real(void);
MPI_Datatype petsc_sys_mpiu_scalar(void);
/* MPI_BYTE, for MPI_Bcast of bytes. */
MPI_Datatype petsc_sys_mpi_byte(void);
MPI_Op petsc_sys_mpi_sum(void);
MPI_Op petsc_sys_mpi_max(void);
/* MPI_REPLACE, for PetscSFBcast. */
MPI_Op petsc_sys_mpi_replace(void);

/* MPI_Comm_rank, MPI_Comm_size, MPI_Allreduce, MPI_Bcast, MPI_Barrier and MPI_Abort as functions
   (MPIUNI, PETSc's MPI of one process in the wasm build, defines them as macros). */
int petsc_sys_mpi_comm_rank(MPI_Comm comm, int *rank);
int petsc_sys_mpi_comm_size(MPI_Comm comm, int *size);
int petsc_sys_mpi_allreduce(const void *send, void *receive, int count, MPI_Datatype datatype,
                            MPI_Op op, MPI_Comm comm);
/* MPI_Allreduce with MPI_IN_PLACE: `values` are the input and the output. */
int petsc_sys_mpi_allreduce_in_place(void *values, int count, MPI_Datatype datatype, MPI_Op op,
                                     MPI_Comm comm);
int petsc_sys_mpi_bcast(void *buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm);
int petsc_sys_mpi_barrier(MPI_Comm comm);
int petsc_sys_mpi_abort(MPI_Comm comm, int code);
/* OMPI_MAJOR_VERSION of mpi.h, 0 for another MPI. */
int petsc_sys_open_mpi_major_version(void);

/* MPI_Gather of one int per process, MPI_Gatherv of bytes (MPIUNI defines both as macros). */
int petsc_sys_mpi_gather_int(int value, int *values, int root, MPI_Comm comm);
int petsc_sys_mpi_gatherv_bytes(const void *data, int count, void *gathered, const int *counts,
                                const int *offsets, int root, MPI_Comm comm);

/* MPI_Alltoall of one int per process pair, MPI_Alltoallv of bytes (macros in MPIUNI too). */
int petsc_sys_mpi_alltoall_int(const int *sends, int *receives, MPI_Comm comm);
int petsc_sys_mpi_alltoallv_bytes(const void *sends, const int *send_counts,
                                  const int *send_offsets, void *receives,
                                  const int *receive_counts, const int *receive_offsets,
                                  MPI_Comm comm);

/* MPI_Comm_split_type(MPI_COMM_TYPE_SHARED), the processes of a communicator on this node, and
   MPI_Comm_free of the communicator it makes; MPI_Allgather of bytes (macros in MPIUNI too). */
int petsc_sys_mpi_comm_split_shared(MPI_Comm comm, MPI_Comm *node);
int petsc_sys_mpi_comm_free(MPI_Comm *comm);
int petsc_sys_mpi_allgather_bytes(const void *data, int count, void *gathered, MPI_Comm comm);

/* PetscFree of an array PETSc allocated for the caller. */
PetscErrorCode petsc_sys_free(void *p);

/* SCOTCH_randomReset if PETSc has PT-Scotch, else nothing. */
void petsc_sys_ptscotch_random_reset(void);

/* The operations of a vector which petsc's vector operations replace (`Vector::set_operations`),
   and their VecOperation for VecSetOperation: the index of the operation in PETSc's table of
   them (`struct _VecOps`), of which VecOperation names only a few. */
typedef enum {
  PETSC_SYS_VECOP_DOT,
  PETSC_SYS_VECOP_MDOT,
  PETSC_SYS_VECOP_NORM,
  PETSC_SYS_VECOP_DOT_LOCAL,
  PETSC_SYS_VECOP_MDOT_LOCAL,
  PETSC_SYS_VECOP_NORM_LOCAL,
  PETSC_SYS_VECOP_AXPY,
  PETSC_SYS_VECOP_AYPX,
  PETSC_SYS_VECOP_WAXPY,
  PETSC_SYS_VECOP_MAXPY,
  PETSC_SYS_VECOP_POINTWISEMULT,
  PETSC_SYS_VECOP_SCALE,
  PETSC_SYS_VECOP_SET,
  PETSC_SYS_VECOP_COPY
} petsc_sys_vecop;
VecOperation petsc_sys_vec_operation(petsc_sys_vecop op);

/* The arrays by which MatSetValuesCOO() (INSERT_VALUES) of a MATSEQAIJ or MATMPIAIJ matrix after
   MatSetPreallocationCOO() sets its values v[] (of the n COO entries), in PETSc's order, for
   `Matrix::set_values_coo_on`: each nonzero i of the matrix (of its diagonal block A on several
   processes) becomes 0.0 + the sum of v[aperm1[k]] for k from ajmap1[i] to ajmap1[i + 1], added
   from the left; so does each nonzero of the off-diagonal block B, with bjmap1 and bperm1. On
   several processes the entries of rows of other processes are sent to them: sendbuf[i] =
   v[cperm1[i]] for i < sendlen, PetscSFReduceBegin()/End() of sf from sendbuf into recvbuf
   (MPI_REPLACE), and then each nonzero aimap2[i] of A, i < annz2, adds recvbuf[aperm2[k]] for k
   from ajmap2[i] to ajmap2[i + 1], one after the other (B likewise with bimap2, bjmap2, bperm2).
   The arrays belong to the matrix (valid while its COO preallocation is); sf is NULL, and the
   counts of B and of the remote entries 0, for a MATSEQAIJ matrix. */
typedef struct {
  PetscCount        n;
  PetscCount        annz, bnnz;
  const PetscCount *ajmap1, *aperm1, *bjmap1, *bperm1;
  PetscCount        annz2, bnnz2;
  const PetscCount *aimap2, *ajmap2, *aperm2, *bimap2, *bjmap2, *bperm2;
  const PetscCount *cperm1;
  PetscInt          sendlen, recvlen;
  PetscScalar      *sendbuf, *recvbuf;
  PetscSF           sf;
} petsc_sys_coo;
/* Fills `coo` from the COO preallocation of `A`, a MATSEQAIJ or MATMPIAIJ matrix; an error for
   another type or without a COO preallocation. */
PetscErrorCode petsc_sys_mat_coo(Mat A, petsc_sys_coo *coo);
/* PetscLogEventBegin()/End() of PETSc's event MatSetValuesCOO (MAT_SetVCOO) for A. */
PetscErrorCode petsc_sys_log_set_values_coo_begin(Mat A);
PetscErrorCode petsc_sys_log_set_values_coo_end(Mat A);

/* Visible CUDA runtime devices, zero in a PETSc build without CUDA. */
PetscErrorCode petsc_sys_cuda_device_count(size_t *count);

/* Fence CUDA work on the current device. A nonempty array must reside on that device. */
PetscErrorCode petsc_sys_cuda_fence(const void *array, size_t count);
