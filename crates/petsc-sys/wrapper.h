/* Headers for bindgen: the whole PETSc API, plus the shim (shim.c). */
#include <petsc.h>

/* PETSC_COMM_SELF (MPI_COMM_SELF is a macro whose value depends on the MPI implementation). */
MPI_Comm petsc_sys_comm_self(void);
/* MPI_COMM_WORLD (a macro too), for MPI_Abort. */
MPI_Comm petsc_sys_comm_world(void);

/* MPI_Allreduce arguments: MPIU_INT, MPIU_REAL, MPI_SUM, MPI_MAX. */
MPI_Datatype petsc_sys_mpiu_int(void);
MPI_Datatype petsc_sys_mpiu_real(void);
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
