/* Values PETSc defines as macros which bindgen cannot translate, and calls into PETSc's external
   packages. Declared in wrapper.h. */
#include <petsc.h>
#include <petsc/private/vecimpl.h>
#include <petsc/private/matimpl.h>
#include "wrapper.h"
#include <stddef.h>
#include <string.h>
#if defined(PETSC_HAVE_PTSCOTCH)
  #include <scotch.h>
#endif

MPI_Comm petsc_sys_comm_self(void) { return PETSC_COMM_SELF; }
MPI_Comm petsc_sys_comm_world(void) { return MPI_COMM_WORLD; }

/* Data types and reduction operations of MPI_Allreduce (Open MPI defines them as addresses of
   its globals, MPICH as casted integers). */
MPI_Datatype petsc_sys_mpiu_int(void) { return MPIU_INT; }
MPI_Datatype petsc_sys_mpiu_real(void) { return MPIU_REAL; }
MPI_Datatype petsc_sys_mpiu_scalar(void) { return MPIU_SCALAR; }
/* The data type of MPI_Bcast of bytes. */
MPI_Datatype petsc_sys_mpi_byte(void) { return MPI_BYTE; }
MPI_Op petsc_sys_mpi_sum(void) { return MPI_SUM; }
MPI_Op petsc_sys_mpi_max(void) { return MPI_MAX; }
MPI_Op petsc_sys_mpi_replace(void) { return MPI_REPLACE; }

/* The MPI calls of the Rust code, as functions: MPIUNI (PETSc without MPI, as in the wasm build:
   one process) defines them as macros, which bindgen cannot translate. */
int petsc_sys_mpi_comm_rank(MPI_Comm comm, int *rank) { return MPI_Comm_rank(comm, rank); }
int petsc_sys_mpi_comm_size(MPI_Comm comm, int *size) { return MPI_Comm_size(comm, size); }
int petsc_sys_mpi_allreduce(const void *send, void *receive, int count, MPI_Datatype datatype,
                            MPI_Op op, MPI_Comm comm)
{
  return MPI_Allreduce(send, receive, count, datatype, op, comm);
}
int petsc_sys_mpi_allreduce_in_place(void *values, int count, MPI_Datatype datatype, MPI_Op op,
                                     MPI_Comm comm)
{
  return MPI_Allreduce(MPI_IN_PLACE, values, count, datatype, op, comm);
}
int petsc_sys_mpi_bcast(void *buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm)
{
  return MPI_Bcast(buffer, count, datatype, root, comm);
}
int petsc_sys_mpi_barrier(MPI_Comm comm) { return MPI_Barrier(comm); }
int petsc_sys_mpi_abort(MPI_Comm comm, int code) { return MPI_Abort(comm, code); }

/* The major version of Open MPI if PETSc is built with it, else 0 (MPICH, MPIUNI): from mpi.h. */
int petsc_sys_open_mpi_major_version(void)
{
#if defined(OMPI_MAJOR_VERSION)
  return OMPI_MAJOR_VERSION;
#else
  return 0;
#endif
}

/* MPI_Gather of one int per process and MPI_Gatherv of bytes to `root`, as the calls above. */
int petsc_sys_mpi_gather_int(int value, int *values, int root, MPI_Comm comm)
{
  return MPI_Gather(&value, 1, MPI_INT, values, 1, MPI_INT, root, comm);
}
int petsc_sys_mpi_gatherv_bytes(const void *data, int count, void *gathered, const int *counts,
                                const int *offsets, int root, MPI_Comm comm)
{
  return MPI_Gatherv(data, count, MPI_BYTE, gathered, counts, offsets, MPI_BYTE, root, comm);
}

/* MPI_Alltoall of one int per process pair and MPI_Alltoallv of bytes, as the Gather wrappers
   above. MPIUNI's MPI_Alltoallv aborts: with one process it is the copy of the bytes to the
   process itself. */
int petsc_sys_mpi_alltoall_int(const int *sends, int *receives, MPI_Comm comm)
{
  return MPI_Alltoall(sends, 1, MPI_INT, receives, 1, MPI_INT, comm);
}
int petsc_sys_mpi_alltoallv_bytes(const void *sends, const int *send_counts,
                                  const int *send_offsets, void *receives,
                                  const int *receive_counts, const int *receive_offsets,
                                  MPI_Comm comm)
{
#if defined(PETSC_HAVE_MPIUNI)
  (void)comm;
  (void)receive_counts;
  if (send_counts[0] > 0)
    memcpy((char *)receives + receive_offsets[0], (const char *)sends + send_offsets[0],
           (size_t)send_counts[0]);
  return MPI_SUCCESS;
#else
  return MPI_Alltoallv(sends, send_counts, send_offsets, MPI_BYTE, receives, receive_counts,
                       receive_offsets, MPI_BYTE, comm);
#endif
}

/* The processes of `comm` on this node, a communicator for the caller to free; MPI_Allgather of
   `count` bytes of every process (the same count on all), as the calls above. */
int petsc_sys_mpi_comm_split_shared(MPI_Comm comm, MPI_Comm *node)
{
  return MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, node);
}
int petsc_sys_mpi_comm_free(MPI_Comm *comm) { return MPI_Comm_free(comm); }
int petsc_sys_mpi_allgather_bytes(const void *data, int count, void *gathered, MPI_Comm comm)
{
  return MPI_Allgather(data, count, MPI_BYTE, gathered, count, MPI_BYTE, comm);
}

/* PetscFree of an array PETSc allocated for the caller (PetscFree is a macro). */
PetscErrorCode petsc_sys_free(void *p) { return PetscFree(p); }

/* Resets the random generator of PT-Scotch to its initial (fixed) seed (SCOTCH_randomReset), if
   PETSc has PT-Scotch. Scotch's generator is global and continues from one partitioning to the
   next: without a reset, partitioning the same graph again can give another partition. */
void petsc_sys_ptscotch_random_reset(void)
{
#if defined(PETSC_HAVE_PTSCOTCH)
  SCOTCH_randomReset();
#endif
}

/* The index of the operation `op` in PETSc's table of the operations of a vector. */
VecOperation petsc_sys_vec_operation(petsc_sys_vecop op)
{
#define PETSC_SYS_SLOT(name) ((VecOperation)(offsetof(struct _VecOps, name) / sizeof(PetscErrorCodeFn *)))
  switch (op) {
  case PETSC_SYS_VECOP_DOT:
    return PETSC_SYS_SLOT(dot);
  case PETSC_SYS_VECOP_MDOT:
    return PETSC_SYS_SLOT(mdot);
  case PETSC_SYS_VECOP_NORM:
    return PETSC_SYS_SLOT(norm);
  case PETSC_SYS_VECOP_DOT_LOCAL:
    return PETSC_SYS_SLOT(dot_local);
  case PETSC_SYS_VECOP_MDOT_LOCAL:
    return PETSC_SYS_SLOT(mdot_local);
  case PETSC_SYS_VECOP_NORM_LOCAL:
    return PETSC_SYS_SLOT(norm_local);
  case PETSC_SYS_VECOP_AXPY:
    return PETSC_SYS_SLOT(axpy);
  case PETSC_SYS_VECOP_AYPX:
    return PETSC_SYS_SLOT(aypx);
  case PETSC_SYS_VECOP_WAXPY:
    return PETSC_SYS_SLOT(waxpy);
  case PETSC_SYS_VECOP_MAXPY:
    return PETSC_SYS_SLOT(maxpy);
  case PETSC_SYS_VECOP_POINTWISEMULT:
    return PETSC_SYS_SLOT(pointwisemult);
  case PETSC_SYS_VECOP_SCALE:
    return PETSC_SYS_SLOT(scale);
  case PETSC_SYS_VECOP_SET:
    return PETSC_SYS_SLOT(set);
  case PETSC_SYS_VECOP_COPY:
    return PETSC_SYS_SLOT(copy);
  }
#undef PETSC_SYS_SLOT
  return (VecOperation)-1;
}

/* The COO structures of MATSEQAIJ and MATMPIAIJ, MatCOOStruct_SeqAIJ (src/mat/impls/aij/seq/aij.h)
   and MatCOOStruct_MPIAIJ (src/mat/impls/aij/mpi/mpiaij.h), which PETSc does not install: copied
   from PETSc 3.26.1. Another version of PETSc does not build until they are checked against its
   own (and the test `direct_rows_bitwise_equal_coo` passes), and petsc_sys_mat_coo() refuses a
   library of another version loaded at run time. */
#if !PETSC_VERSION_EQ(3, 26, 1)
  #error "petsc_sys_mat_coo() mirrors the COO structures of PETSc 3.26.1: check them for this version"
#endif
typedef struct {
  PetscInt    nz;
  PetscCount  n;
  PetscCount  Atot;
  PetscCount *jmap;
  PetscCount *perm;
} petsc_sys_coo_seqaij;
typedef struct {
  PetscCount   n;
  PetscSF      sf;
  PetscCount   Annz, Bnnz;
  PetscCount   Annz2, Bnnz2;
  PetscCount   Atot1, Atot2, Btot1, Btot2;
  PetscCount  *Ajmap1, *Aperm1;
  PetscCount  *Bjmap1, *Bperm1;
  PetscCount  *Aimap2, *Ajmap2, *Aperm2;
  PetscCount  *Bimap2, *Bjmap2, *Bperm2;
  PetscCount  *Cperm1;
  PetscScalar *sendbuf, *recvbuf;
  PetscInt     sendlen, recvlen;
} petsc_sys_coo_mpiaij;

PetscErrorCode petsc_sys_mat_coo(Mat A, petsc_sys_coo *coo)
{
  PetscContainer container;
  PetscBool      seq, mpi;
  void          *data;
  PetscInt       major, minor, subminor;

  PetscFunctionBegin;
  PetscCall(PetscMemzero(coo, sizeof(*coo)));
  /* The library loaded at run time, which the headers of the build need not be. */
  PetscCall(PetscGetVersionNumber(&major, &minor, &subminor, NULL));
  PetscCheck(major == 3 && minor == 26 && subminor == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "petsc_sys_mat_coo() mirrors the COO structures of PETSc 3.26.1, not of the loaded PETSc %" PetscInt_FMT ".%" PetscInt_FMT ".%" PetscInt_FMT, major, minor, subminor);
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJ, &seq));
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATMPIAIJ, &mpi));
  PetscCheck(seq || mpi, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "the COO arrays of a MATSEQAIJ or MATMPIAIJ matrix only");
  PetscCall(PetscObjectQuery((PetscObject)A, "__PETSc_MatCOOStruct_Host", (PetscObject *)&container));
  PetscCheck(container, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "a matrix without a COO preallocation");
  PetscCall(PetscContainerGetPointer(container, &data));
  if (seq) {
    const petsc_sys_coo_seqaij *s = (const petsc_sys_coo_seqaij *)data;

    coo->n      = s->n;
    coo->annz   = s->nz;
    coo->ajmap1 = s->jmap;
    coo->aperm1 = s->perm;
  } else {
    const petsc_sys_coo_mpiaij *m = (const petsc_sys_coo_mpiaij *)data;

    coo->n       = m->n;
    coo->annz    = m->Annz;
    coo->bnnz    = m->Bnnz;
    coo->ajmap1  = m->Ajmap1;
    coo->aperm1  = m->Aperm1;
    coo->bjmap1  = m->Bjmap1;
    coo->bperm1  = m->Bperm1;
    coo->annz2   = m->Annz2;
    coo->bnnz2   = m->Bnnz2;
    coo->aimap2  = m->Aimap2;
    coo->ajmap2  = m->Ajmap2;
    coo->aperm2  = m->Aperm2;
    coo->bimap2  = m->Bimap2;
    coo->bjmap2  = m->Bjmap2;
    coo->bperm2  = m->Bperm2;
    coo->cperm1  = m->Cperm1;
    coo->sendlen = m->sendlen;
    coo->recvlen = m->recvlen;
    coo->sendbuf = m->sendbuf;
    coo->recvbuf = m->recvbuf;
    coo->sf      = m->sf;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode petsc_sys_log_set_values_coo_begin(Mat A)
{
  PetscFunctionBegin;
  PetscCall(PetscLogEventBegin(MAT_SetVCOO, A, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode petsc_sys_log_set_values_coo_end(Mat A)
{
  PetscFunctionBegin;
  PetscCall(PetscLogEventEnd(MAT_SetVCOO, A, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if defined(PETSC_HAVE_CUDA)
  #include <cuda_runtime_api.h>
  #include <petscdevice_cuda.h>
#endif

PetscErrorCode petsc_sys_cuda_device_count(size_t *count)
{
  PetscFunctionBegin;
#if defined(PETSC_HAVE_CUDA)
  int devices;
  PetscCallCUDA(cudaGetDeviceCount(&devices));
  *count = (size_t)devices;
#else
  *count = 0;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode petsc_sys_cuda_fence(const void *array, size_t count)
{
  PetscFunctionBegin;
#if defined(PETSC_HAVE_CUDA)
  if (count) {
    struct cudaPointerAttributes attributes;
    int device;
    PetscCallCUDA(cudaGetDevice(&device));
    PetscCallCUDA(cudaPointerGetAttributes(&attributes, array));
    PetscCheck((attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged)
               && attributes.device == device, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
               "CUDA array does not belong to current device %d", device);
  }
  /* Pinned libCEED CUDA backends do not expose CeedSetStream. PETSc and CEED may use
     independent streams; borrowed arrays must outlive work from both libraries. */
  PetscCallCUDA(cudaDeviceSynchronize());
#else
  (void)array;
  (void)count;
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "PETSc was built without CUDA");
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}
