//! Native PETSc / libCEED array handoffs. Set VOXSTRATA_TEST_CUDA_INTEROP=1 with CUDA
//! builds of both libraries to exercise the same borrows on the GPU. With an MPI that is not
//! GPU-aware, also set `PETSC_OPTIONS="-use_gpu_aware_mpi 0"`, or PETSc aborts at its start.
use ceed::{CVector, Ceed, MemType};
use petsc::{AsVec, AsVecMut, Matrix, MemoryType, Petsc, Vector};

// The same compiled function and JIT source used by the PDE mass operator.
unsafe extern "C" {
    fn voxstrata_pde_Mass(
        ctx: *mut std::ffi::c_void,
        q: ceed::sys::CeedInt,
        input: *const *const f64,
        output: *const *mut f64,
    ) -> std::ffi::c_int;
}

fn diagonal_operator(ceed: &Ceed) -> ceed::Operator {
    use ceed::{ElemRestriction, EvalMode, FieldVector, Operator, QFunction};
    let source = format!("{}/mass.h:Mass", pde::QFUNCTION_DIR);
    // SAFETY: mass.h reads its two scalar inputs and writes the product to its scalar output.
    let mut qf =
        unsafe { QFunction::interior(ceed, 1, Some(voxstrata_pde_Mass), &source) }.unwrap();
    qf.add_input("q_data", 1, EvalMode::None).unwrap();
    qf.add_input("u", 1, EvalMode::None).unwrap();
    qf.add_output("v", 1, EvalMode::None).unwrap();
    let r = ElemRestriction::new(ceed, 2, 1, 1, 1, 2, &[0, 1]).unwrap();
    let data = CVector::from_slice(ceed, &[4.0, -2.0]).unwrap();
    let mut op = Operator::new(ceed, &qf).unwrap();
    op.set_field("q_data", Some(&r), None, FieldVector::Passive(&data))
        .unwrap();
    op.set_field("u", Some(&r), None, FieldVector::Active)
        .unwrap();
    op.set_field("v", Some(&r), None, FieldVector::Active)
        .unwrap();
    op
}

#[test]
fn native_arrays_cross_libraries() {
    let cuda = std::env::var_os("VOXSTRATA_TEST_CUDA_INTEROP").is_some();
    let options = if cuda {
        &["-mat_type", "aijcusparse"][..]
    } else {
        &[]
    };
    let petsc = Petsc::init(options).unwrap();
    let resource = if cuda {
        "/gpu/cuda/gen"
    } else {
        ceed::DEFAULT_RESOURCE
    };
    let ceed = Ceed::new(resource).unwrap();
    let memory = if cuda { MemType::Device } else { MemType::Host };
    let petsc_memory = if cuda {
        MemoryType::Cuda
    } else {
        MemoryType::Host
    };
    let mut x = Vector::create_seq(&petsc, 2).unwrap();
    if cuda {
        // SAFETY: this live sequential vector has no outstanding borrows.
        assert_eq!(
            unsafe { petsc::sys::VecSetType(x.as_raw(), c"seqcuda".as_ptr()) },
            0
        );
    }
    x.with_array_mut(|v| v.copy_from_slice(&[2.0, -3.0]))
        .unwrap();
    let mut y = x.duplicate().unwrap();
    let mut input = CVector::new(&ceed, 2).unwrap();
    let mut output = CVector::new(&ceed, 2).unwrap();
    let (a, b) = (input.as_raw(), output.as_raw());
    // Each PETSc pointer is used only while borrowed. The CEED operation initializes
    // the whole output and the PETSc guards fence before either pointer is returned.
    x.with_raw_read(|src, n, location| {
        assert_eq!(location, petsc_memory);
        unsafe {
            y.with_raw_write(|dst, m, location| {
                assert_eq!(location, petsc_memory);
                input
                    .with_borrowed_raw_read(src, n, memory, || {
                        output
                            .with_borrowed_raw_write(dst, m, memory, || {
                                assert_eq!(ceed::sys::CeedVectorCopy(a, b), 0);
                                assert_eq!(ceed::sys::CeedVectorScale(b, 2.0), 0);
                            })
                            .unwrap();
                    })
                    .unwrap();
            })
            .unwrap()
        }
    })
    .unwrap();
    assert_eq!(y.with_array(<[f64]>::to_vec).unwrap(), [4.0, -6.0]);

    let op = diagonal_operator(&ceed);
    x.with_raw_read(|src, n, _| unsafe {
        // SAFETY: the PETSc inputs and outputs are disjoint, live and fenced.
        y.with_raw_write(|dst, m, _| {
            op.apply_raw_arrays((src, n, memory), (dst, m, memory))
                .unwrap();
        })
        .unwrap();
    })
    .unwrap();
    assert_eq!(y.with_array(<[f64]>::to_vec).unwrap(), [8.0, 6.0]);

    let (rows, cols, entries) = op.assemble_coo().unwrap();
    let mut mat = Matrix::aij_coo(&petsc.comm(), 2, 2, &rows, &cols).unwrap();
    assert_eq!(mat.supports_cuda_coo().unwrap(), cuda);
    entries
        .with_raw_read(memory, |ptr, n| {
            // SAFETY: CEED retains the correctly sized, initialized array throughout
            // PETSc assembly.
            unsafe { mat.set_values_coo_raw(ptr, n, petsc_memory) }.unwrap();
        })
        .unwrap();
    mat.mult(&x, &mut y).unwrap();
    assert_eq!(y.with_array(<[f64]>::to_vec).unwrap(), [8.0, 6.0]);
}
