//! The operations of the transport's vectors on the threads of the process
//! ([`install_vec_ops`]): the element-wise ones in blocks of entries, the reductions summed in
//! fixed blocks ([`REDUCTION_BLOCK`]) whose sums are added in block order, so that every result
//! is the same on any number of threads.

use std::cell::Cell;
use std::ops::Range;

use parallel::Parallel;
use petsc::{Matrix, Operand, VecKernels, Vector};
use rayon::prelude::*;

use crate::Result;

/// The entries of a block of the reductions (dot products and norms): each block is summed by
/// one thread, in 8 lanes of its entries (entry `i` of a block into lane `i mod 8`, in
/// order) added at its end in a fixed tree, and the sums of the blocks are added in their order.
/// The results depend on this constant, the same for every vector, and on nothing else: not on
/// the threads. The element-wise operations run in blocks of the same size (their results depend
/// on no block). 1024 entries, 8 KiB of a vector: about a microsecond of a dot product, small
/// enough for the threads to share the vectors which run on them (those of more than 16 blocks: 40
/// blocks of the 41,000 entries per process of the 7 lobules on 2 processes, 80 on one).
pub const REDUCTION_BLOCK: usize = 1024;

/// The lanes of the sum of a block of [`REDUCTION_BLOCK`] entries: independent sums, which the
/// processor adds side by side (one serial sum waits for each addition before the next).
const LANES: usize = 8;

/// The entries of an operation up to which it runs on the calling thread (the owner, a thread of
/// the pool), without handing its blocks to the others: 16 blocks, 128 KiB of a vector, which
/// the owner's caches hold, so that other cores would first fetch the entries from them. On the
/// lobule (12,000 entries a field) the operations took the same time on 1 to 4 threads; on the
/// 7 lobules on one process (82,000 entries), 10 min, 1.6 s on 4 threads against 2.4 s on the
/// owner alone, and 2.0 s with 4 blocks in place of 16 (single runs on a shared machine). The
/// results do not depend on it (the blocks are the same).
const INLINE_ENTRIES: usize = 16 * REDUCTION_BLOCK;

/// Makes the operations of the vector `v` (and of the vectors PETSc duplicates from it: those of
/// the solvers) run on the threads of `parallel` (see [`Vector::set_operations`]): dot, mdot,
/// norm, axpy, aypx, waxpy, maxpy, pointwise mult, scale, set and copy. The element-wise
/// operations compute each entry as PETSc's own (`VecMAXPY` adds its vectors in PETSc's groups of
/// up to 4), so their results are PETSc's bit for bit; the reductions sum in fixed blocks of
/// [`REDUCTION_BLOCK`] entries, and on several processes the sums of the processes are added by
/// `MPI_Allreduce`, as PETSc's. Not collective.
///
/// Errors: the vector is not a standard one (`VECSEQ`, `VECMPI`).
pub fn install_vec_ops(v: &mut Vector, parallel: &Parallel) -> Result<()> {
    v.set_operations(Threaded::new(parallel))?;
    Ok(())
}

/// Makes the vectors PETSc creates from the matrix `m` (`MatCreateVecs`) vectors with the
/// operations of [`install_vec_ops`] ([`Matrix::set_vector_operations`]): those a solver or
/// preconditioner makes from its operator before it has a solution, the residual of the finest
/// level of `PCMG` and the work vectors of its smoother among them. Not collective.
pub fn install_matrix_vec_ops(m: &mut Matrix, parallel: &Parallel) -> Result<()> {
    m.set_vector_operations(Threaded::new(parallel))?;
    Ok(())
}

/// The operations of [`install_vec_ops`].
struct Threaded {
    parallel: Parallel,
    /// The sums of the blocks of a reduction, kept from one call to the next (PETSc calls the
    /// operations on its thread only, one at a time).
    sums: Cell<Vec<f64>>,
}

/// The block `b` of `n` entries.
fn block(b: usize, n: usize) -> Range<usize> {
    b * REDUCTION_BLOCK..((b + 1) * REDUCTION_BLOCK).min(n)
}

/// The sum of the products of `x` and `y`, one block: in [`LANES`] lanes added in a fixed tree.
fn block_dot(x: &[f64], y: &[f64]) -> f64 {
    let (x, x_rest) = x.as_chunks::<LANES>();
    let (y, y_rest) = y.as_chunks::<LANES>();
    let mut lanes = [0.0; LANES];
    for (x, y) in x.iter().zip(y) {
        for k in 0..LANES {
            lanes[k] += x[k] * y[k];
        }
    }
    for (k, (x, y)) in x_rest.iter().zip(y_rest).enumerate() {
        lanes[k] += x * y;
    }
    tree(lanes)
}

/// The sum of the absolute values of `x`, one block, as [`block_dot`].
fn block_sum_abs(x: &[f64]) -> f64 {
    let (x, rest) = x.as_chunks::<LANES>();
    let mut lanes = [0.0; LANES];
    for x in x {
        for k in 0..LANES {
            lanes[k] += x[k].abs();
        }
    }
    for (k, x) in rest.iter().enumerate() {
        lanes[k] += x.abs();
    }
    tree(lanes)
}

/// The sum of the lanes: `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))`.
fn tree(l: [f64; LANES]) -> f64 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// The larger of the maximum `max` so far and `|x|` by the rule of `VecNorm_Seq`: the first NaN
/// stays.
fn max_abs_rule(max: f64, x: f64) -> f64 {
    if max.is_nan() {
        max
    } else {
        let x = x.abs();
        if x > max || x.is_nan() { x } else { max }
    }
}

impl Threaded {
    fn new(parallel: &Parallel) -> Threaded {
        Threaded {
            parallel: parallel.clone(),
            sums: Cell::default(),
        }
    }

    /// The `width` sums of `n` entries (`width` the length of `out`): `block_sums(range, sums)`
    /// writes the `width` sums of the entries `range` of a block (one thread each), and the sums
    /// of the blocks are combined with `combine` in block order, from `start`, into `out`.
    fn reduce(
        &self,
        n: usize,
        out: &mut [f64],
        start: f64,
        block_sums: impl Fn(Range<usize>, &mut [f64]) + Sync,
        combine: impl Fn(f64, f64) -> f64,
    ) {
        let width = out.len();
        if width == 0 {
            return;
        }
        let blocks = n.div_ceil(REDUCTION_BLOCK);
        let mut sums = self.sums.take();
        sums.clear();
        sums.resize(blocks * width, 0.0);
        let each = |(b, sums): (usize, &mut [f64])| block_sums(block(b, n), sums);
        if n <= INLINE_ENTRIES {
            sums.chunks_mut(width).enumerate().for_each(each);
        } else {
            self.parallel
                .run(|| sums.par_chunks_mut(width).enumerate().for_each(each));
        }
        out.fill(start);
        for sums in sums.chunks(width) {
            for (out, &s) in out.iter_mut().zip(sums) {
                *out = combine(*out, s);
            }
        }
        self.sums.set(sums);
    }

    /// Runs `f(first, block)` for each block of `out` (the entries from `first`), on the threads
    /// above [`INLINE_ENTRIES`].
    fn each_block(&self, out: &mut [f64], f: impl Fn(usize, &mut [f64]) + Sync) {
        if out.len() <= INLINE_ENTRIES {
            out.chunks_mut(REDUCTION_BLOCK)
                .enumerate()
                .for_each(|(b, out)| f(b * REDUCTION_BLOCK, out));
        } else {
            self.parallel.run(|| {
                out.par_chunks_mut(REDUCTION_BLOCK)
                    .enumerate()
                    .for_each(|(b, out)| f(b * REDUCTION_BLOCK, out));
            });
        }
    }
}

/// The `len` entries of `x` beside a block of an output which starts at `first`.
fn beside(x: &[f64], first: usize, len: usize) -> &[f64] {
    &x[first..first + len]
}

impl VecKernels for Threaded {
    fn dot(&self, x: &[f64], y: &[f64]) -> f64 {
        assert_eq!(x.len(), y.len(), "vectors of one length");
        let mut dot = [0.0];
        self.reduce(
            x.len(),
            &mut dot,
            0.0,
            |r, s| s[0] = block_dot(&x[r.clone()], &y[r]),
            |a, b| a + b,
        );
        dot[0]
    }

    fn mdot(&self, x: &[f64], y: &[&[f64]], out: &mut [f64]) {
        assert!(
            y.iter().all(|y| y.len() == x.len()),
            "vectors of one length"
        );
        assert_eq!(y.len(), out.len(), "a product per vector");
        self.reduce(
            x.len(),
            out,
            0.0,
            |r, s| {
                for (s, y) in s.iter_mut().zip(y) {
                    *s = block_dot(&x[r.clone()], &y[r.clone()]);
                }
            },
            |a, b| a + b,
        );
    }

    fn sum_abs(&self, x: &[f64]) -> f64 {
        let mut sum = [0.0];
        self.reduce(
            x.len(),
            &mut sum,
            0.0,
            |r, s| s[0] = block_sum_abs(&x[r]),
            |a, b| a + b,
        );
        sum[0]
    }

    fn max_abs(&self, x: &[f64]) -> f64 {
        let mut max = [0.0];
        self.reduce(
            x.len(),
            &mut max,
            0.0,
            |r, s| s[0] = x[r].iter().fold(0.0, |m, &x| max_abs_rule(m, x)),
            max_abs_rule,
        );
        max[0]
    }

    fn axpy(&self, y: &mut [f64], alpha: f64, x: &[f64]) {
        assert_eq!(x.len(), y.len(), "vectors of one length");
        self.each_block(y, |first, y| {
            let x = beside(x, first, y.len());
            for (y, x) in y.iter_mut().zip(x) {
                *y += alpha * x;
            }
        });
    }

    fn aypx(&self, y: &mut [f64], beta: f64, x: &[f64]) {
        assert_eq!(x.len(), y.len(), "vectors of one length");
        self.each_block(y, |first, y| {
            let x = beside(x, first, y.len());
            for (y, x) in y.iter_mut().zip(x) {
                *y = x + beta * *y;
            }
        });
    }

    fn waxpy(&self, w: &mut [f64], alpha: f64, x: &[f64], y: &[f64]) {
        assert!(
            x.len() == w.len() && y.len() == w.len(),
            "vectors of one length"
        );
        self.each_block(w, |first, w| {
            let (x, y) = (beside(x, first, w.len()), beside(y, first, w.len()));
            for ((w, x), y) in w.iter_mut().zip(x).zip(y) {
                *w = y + alpha * x;
            }
        });
    }

    fn maxpy(&self, y: &mut [f64], alpha: &[f64], x: &[&[f64]]) {
        assert!(
            x.iter().all(|x| x.len() == y.len()),
            "vectors of one length"
        );
        assert_eq!(alpha.len(), x.len(), "a factor per vector");
        // PETSc's groups (VecMAXPY_Seq): the first `len % 4` vectors together, then 4 at a time;
        // each group's products added from the left, then to `y`.
        let first = x.len() % 4;
        let groups: Vec<Range<usize>> = (first > 0)
            .then_some(0..first)
            .into_iter()
            .chain((first..x.len()).step_by(4).map(|j| j..j + 4))
            .collect();
        self.each_block(y, |start, y| {
            for g in &groups {
                let a = &alpha[g.clone()];
                let mut group: [&[f64]; 4] = [&[]; 4];
                for (part, x) in group.iter_mut().zip(&x[g.clone()]) {
                    *part = beside(x, start, y.len());
                }
                match group[..g.len()] {
                    [x0] => {
                        for (i, y) in y.iter_mut().enumerate() {
                            *y += a[0] * x0[i];
                        }
                    }
                    [x0, x1] => {
                        for (i, y) in y.iter_mut().enumerate() {
                            *y += a[0] * x0[i] + a[1] * x1[i];
                        }
                    }
                    [x0, x1, x2] => {
                        for (i, y) in y.iter_mut().enumerate() {
                            *y += a[0] * x0[i] + a[1] * x1[i] + a[2] * x2[i];
                        }
                    }
                    [x0, x1, x2, x3] => {
                        for (i, y) in y.iter_mut().enumerate() {
                            *y += a[0] * x0[i] + a[1] * x1[i] + a[2] * x2[i] + a[3] * x3[i];
                        }
                    }
                    _ => unreachable!("groups of 1 to 4 vectors"),
                }
            }
        });
    }

    fn pointwise_mult(&self, w: &mut [f64], x: Operand<'_>, y: Operand<'_>) {
        for v in [x, y] {
            if let Operand::Of(v) = v {
                assert_eq!(v.len(), w.len(), "vectors of one length");
            }
        }
        self.each_block(w, |first, w| {
            let n = w.len();
            match (x, y) {
                (Operand::Output, Operand::Output) => w.iter_mut().for_each(|w| *w *= *w),
                (Operand::Output, Operand::Of(v)) | (Operand::Of(v), Operand::Output) => {
                    for (w, v) in w.iter_mut().zip(beside(v, first, n)) {
                        *w *= v;
                    }
                }
                (Operand::Of(x), Operand::Of(y)) => {
                    let (x, y) = (beside(x, first, n), beside(y, first, n));
                    for ((w, x), y) in w.iter_mut().zip(x).zip(y) {
                        *w = x * y;
                    }
                }
            }
        });
    }

    fn scale(&self, x: &mut [f64], alpha: f64) {
        self.each_block(x, |_, x| x.iter_mut().for_each(|x| *x *= alpha));
    }

    fn set(&self, x: &mut [f64], alpha: f64) {
        self.each_block(x, |_, x| x.fill(alpha));
    }

    fn copy(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), y.len(), "vectors of one length");
        self.each_block(y, |first, y| y.copy_from_slice(beside(x, first, y.len())));
    }
}

#[cfg(test)]
mod tests {
    use petsc::{AsVec, Petsc, sys};

    use super::*;

    /// A random number in `[0, 1)` from the state `x` (xorshift), the same on every platform.
    fn random(x: &mut u64) -> f64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        (*x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A vector of `n` entries on this process (`VECSEQ` on one process, `VECMPI` on several) at
    /// random from `state`, of either sign and of magnitudes over 8 decades, with the operations
    /// of `parallel` or PETSc's own.
    fn vector(p: &Petsc, n: usize, state: &mut u64, parallel: Option<&Parallel>) -> Vector {
        let mut v = if p.comm().size() == 1 {
            Vector::create_seq(p, n).unwrap()
        } else {
            Vector::create_mpi(&p.comm(), n).unwrap()
        };
        if let Some(parallel) = parallel {
            install_vec_ops(&mut v, parallel).unwrap();
        }
        v.with_array_mut(|v| {
            for v in v {
                *v = (random(state) - 0.5) * 10f64.powf(8.0 * random(state) - 4.0);
            }
        })
        .unwrap();
        v
    }

    fn ok(ierr: sys::PetscErrorCode) {
        assert_eq!(ierr, 0, "a PETSc error");
    }

    fn entries(v: &Vector) -> Vec<f64> {
        v.with_array(<[f64]>::to_vec).unwrap()
    }

    /// The results of every operation of [`install_vec_ops`] on vectors of `n` entries per
    /// process from `seed`, with the operations of `parallel` (or PETSc's): the reductions (dot,
    /// mdot, the four norms, and the split reductions of `VecDotBegin`, `VecMDotBegin` and
    /// `VecNormBegin`), and the entries of this process after each element-wise operation,
    /// their special cases included (aypx with 1, -1 and 0, waxpy with 1 and -1, maxpy of 1 to
    /// 7 vectors, pointwise mult into either input or both, scale by 0).
    fn exercise(p: &Petsc, n: usize, seed: u64, parallel: Option<&Parallel>) -> [Vec<f64>; 2] {
        let mut state = seed + 7919 * p.comm().rank() as u64;
        let x = vector(p, n, &mut state, parallel);
        let ys: Vec<Vector> = (0..7).map(|_| vector(p, n, &mut state, parallel)).collect();
        let raw: Vec<sys::Vec> = ys.iter().map(AsVec::as_raw).collect();
        let (y, z) = (&ys[0], &ys[1]);
        let w = x.duplicate().unwrap();
        let mut reductions = Vec::new();
        let mut after = Vec::new();
        unsafe {
            let mut d = [0.0; 7];
            ok(sys::VecDot(x.as_raw(), y.as_raw(), &mut d[0]));
            ok(sys::VecDot(x.as_raw(), x.as_raw(), &mut d[1]));
            reductions.extend(&d[..2]);
            ok(sys::VecMDot(x.as_raw(), 7, raw.as_ptr(), d.as_mut_ptr()));
            reductions.extend(d);
            for kind in [
                sys::NORM_1,
                sys::NORM_2,
                sys::NORM_INFINITY,
                sys::NORM_1_AND_2,
            ] {
                let mut norm = [0.0; 2];
                // A copy of x: no norm cached.
                let fresh = x.duplicate().unwrap();
                ok(sys::VecNorm(fresh.as_raw(), kind, norm.as_mut_ptr()));
                reductions.extend(norm);
            }
            let (mut norm, mut dot, mut mdot) = (0.0, 0.0, [0.0; 3]);
            let fresh = y.duplicate().unwrap();
            ok(sys::VecNormBegin(fresh.as_raw(), sys::NORM_2, &mut norm));
            ok(sys::VecDotBegin(x.as_raw(), z.as_raw(), &mut dot));
            ok(sys::VecMDotBegin(
                x.as_raw(),
                3,
                raw.as_ptr(),
                mdot.as_mut_ptr(),
            ));
            ok(sys::VecNormEnd(fresh.as_raw(), sys::NORM_2, &mut norm));
            ok(sys::VecDotEnd(x.as_raw(), z.as_raw(), &mut dot));
            ok(sys::VecMDotEnd(
                x.as_raw(),
                3,
                raw.as_ptr(),
                mdot.as_mut_ptr(),
            ));
            reductions.extend([norm, dot]);
            reductions.extend(mdot);

            let w_ = w.as_raw();
            let mut step = |f: &dyn Fn()| {
                f();
                after.extend(entries(&w));
            };
            step(&|| ok(sys::VecAXPY(w_, 0.7, y.as_raw())));
            for beta in [-0.3, 1.0, -1.0, 0.0] {
                step(&|| ok(sys::VecAYPX(w_, beta, z.as_raw())));
            }
            for alpha in [1.3, 1.0, -1.0, 0.0] {
                step(&|| ok(sys::VecWAXPY(w_, alpha, x.as_raw(), y.as_raw())));
            }
            let alphas = [0.5, -1.25, 2.0, 0.0, 3.5, -0.75, 1.5];
            for nv in 1..=7 {
                step(&|| {
                    ok(sys::VecMAXPY(
                        w_,
                        nv,
                        alphas.as_ptr(),
                        raw.as_ptr().cast_mut(),
                    ))
                });
            }
            step(&|| ok(sys::VecPointwiseMult(w_, x.as_raw(), y.as_raw())));
            step(&|| ok(sys::VecPointwiseMult(w_, w_, y.as_raw())));
            step(&|| ok(sys::VecPointwiseMult(w_, x.as_raw(), w_)));
            step(&|| ok(sys::VecPointwiseMult(w_, w_, w_)));
            step(&|| ok(sys::VecScale(w_, 2.5)));
            step(&|| ok(sys::VecScale(w_, 0.0)));
            step(&|| ok(sys::VecSet(w_, 3.25)));
            step(&|| ok(sys::VecCopy(z.as_raw(), w_)));
        }
        [reductions, after]
    }

    /// The bytes of `values`.
    fn bytes(values: &[f64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Every operation of [`install_vec_ops`] ([`exercise`], on 20,037 entries per process: 20
    /// blocks, the last one short) gives the same bytes on 1, 2, 3 and 4 threads of 1 process,
    /// and on 1 and 2 threads of each of 2 processes (`VECMPI`, the reductions summed over the
    /// processes: the same bytes on both, and the entries of both compared); PETSc calls them
    /// (counted), also for the vectors it duplicates.
    #[test]
    fn vec_ops_bitwise_across_threads() {
        const NAME: &str = "vecops::tests::vec_ops_bitwise_across_threads";
        for (ranks, threads) in [(1, &[1, 2, 3, 4][..]), (2, &[1, 2][..])] {
            let Some(runs) = test_support::on_threads(ranks, threads, NAME, || {
                let p = Petsc::init(&[]).unwrap();
                let parallel = Parallel::new(test_support::threads()).unwrap();
                let before = petsc::threaded_vec_ops();
                let [reductions, after] =
                    exercise(&p, 20_037, 0x9e37_79b9_7f4a_7c15, Some(&parallel));
                // The operations of the vectors (each of the 30 or so above, and the norms of
                // their duplicates).
                assert!(petsc::threaded_vec_ops() - before >= 30);
                let mine = [bytes(&reductions), bytes(&after)].concat();
                let all = p.comm().gather_bytes(0, &mine).unwrap()?;
                let reductions = reductions.len() * size_of::<f64>();
                for (rank, theirs) in all.iter().enumerate() {
                    assert!(
                        theirs[..reductions] == all[0][..reductions],
                        "the reductions of process {rank} against those of process 0"
                    );
                }
                Some(all.concat())
            }) else {
                return;
            };
            for (run, threads) in runs.iter().zip(threads).skip(1) {
                assert!(
                    *run == runs[0],
                    "{ranks} processes, {threads} threads against 1"
                );
            }
        }
    }

    /// The element-wise operations of [`install_vec_ops`] equal PETSc's own bit for bit, on
    /// vectors of one block or less (on the calling thread) and of several (on the threads),
    /// with every special case of [`exercise`].
    #[test]
    fn element_wise_ops_equal_petsc() {
        let p = Petsc::init(&[]).unwrap();
        let parallel = Parallel::new(1).unwrap();
        for n in [0, 5, 1000, 20_037] {
            let [_, ours] = exercise(&p, n, 17 + n as u64, Some(&parallel));
            let [_, petsc] = exercise(&p, n, 17 + n as u64, None);
            assert!(bytes(&ours) == bytes(&petsc), "{n} entries");
        }
    }

    /// A reduction with no vectors (`VecMDot` of none: a width of zero) returns without a
    /// block, also on vectors long enough for the threads.
    #[test]
    fn mdot_of_no_vectors() {
        let threaded = Threaded::new(&Parallel::new(2).unwrap());
        for n in [0, 5, 20 * REDUCTION_BLOCK] {
            threaded.mdot(&vec![1.0; n], &[], &mut []);
        }
    }

    /// NaN and infinity reach the reductions as in PETSc's own, on the calling thread and on
    /// the threads (5 and 20,037 entries), on 1 and 2 processes: a dot product, the 1- and
    /// 2-norm with a NaN are NaN, with an infinity (and no NaN) infinite; the maximum norm keeps
    /// the first NaN (`VecNorm_Seq`), and on 2 processes takes `MPI_MAX`'s, as PETSc's.
    #[test]
    fn reductions_carry_nan_and_infinity() {
        const NAME: &str = "vecops::tests::reductions_carry_nan_and_infinity";
        for ranks in [1, 2] {
            let Some(_) = test_support::on_threads(ranks, &[2], NAME, || {
                let p = Petsc::init(&[]).unwrap();
                let parallel = Parallel::new(test_support::threads()).unwrap();
                let rank = p.comm().rank();
                for n in [5, 20_037] {
                    // On process 0 (or the only one), entries of the second block if it has
                    // one: NaN, infinity, both, or neither.
                    for special in [
                        &[f64::NAN][..],
                        &[f64::INFINITY],
                        &[f64::INFINITY, f64::NAN],
                        &[f64::NEG_INFINITY, f64::NAN],
                        &[],
                    ] {
                        let norms = |parallel: Option<&Parallel>| {
                            let mut state = 31 + n as u64;
                            let mut x = vector(&p, n, &mut state, parallel);
                            let y = vector(&p, n, &mut state, parallel);
                            if rank == 0 {
                                x.with_array_mut(|x| {
                                    for (k, s) in special.iter().enumerate() {
                                        x[(REDUCTION_BLOCK + 3 * k).min(n - 1 - k)] = *s;
                                    }
                                })
                                .unwrap();
                            }
                            let mut out = Vec::new();
                            unsafe {
                                let mut d = 0.0;
                                ok(sys::VecDot(x.as_raw(), y.as_raw(), &mut d));
                                out.push(d);
                                for kind in [sys::NORM_1, sys::NORM_2, sys::NORM_INFINITY] {
                                    let fresh = x.duplicate().unwrap();
                                    ok(sys::VecCopy(x.as_raw(), fresh.as_raw()));
                                    let mut norm = 0.0;
                                    ok(sys::VecNorm(fresh.as_raw(), kind, &mut norm));
                                    out.push(norm);
                                }
                            }
                            out
                        };
                        let (ours, petsc) = (norms(Some(&parallel)), norms(None));
                        let what = format!("{n} entries, {special:?}: {ours:?}, PETSc's {petsc:?}");
                        let nan = special.iter().any(|s| s.is_nan());
                        let inf = !special.is_empty() && !nan;
                        for (k, (o, q)) in ours.iter().zip(&petsc).enumerate() {
                            if k < 3 {
                                assert_eq!(o.is_nan(), nan, "{what}");
                                assert_eq!(o.is_infinite(), inf, "{what}");
                            }
                            assert!(
                                o.is_nan() && q.is_nan() || o == q || k < 3 && !nan && !inf,
                                "{what}"
                            );
                        }
                    }
                }
                (rank == 0).then(Vec::new)
            }) else {
                return;
            };
        }
    }

    /// A sum of `terms` correct to rounding (Neumaier's compensated sum), and the sum of their
    /// absolute values.
    fn accurate(terms: impl Iterator<Item = f64>) -> [f64; 2] {
        let (mut sum, mut compensation, mut abs) = (0.0_f64, 0.0_f64, 0.0);
        for t in terms {
            let next = sum + t;
            compensation += if sum.abs() >= t.abs() {
                (sum - next) + t
            } else {
                (t - next) + sum
            };
            sum = next;
            abs += t.abs();
        }
        [sum + compensation, abs]
    }

    /// The reductions of [`install_vec_ops`] (dot, mdot, the norms and the split reductions)
    /// match PETSc's own to rounding: within 1e-14 of the sum of the absolute values of their
    /// terms (relative to the norm for the 2-norm), and the maximum norm equal. For long
    /// vectors PETSc's serial sums themselves err by more than that (a serial sum of n terms
    /// by up to about `n eps`): there ours are compared with the sums correct to rounding only
    /// (within 1e-14).
    #[test]
    fn reduction_matches_petsc_to_rounding() {
        let p = Petsc::init(&[]).unwrap();
        let parallel = Parallel::new(1).unwrap();
        for n in [0, 5, 1000, 5000, 20_037, 100_000] {
            let seed = 23 + n as u64;
            let [ours, _] = exercise(&p, n, seed, Some(&parallel));
            let [petsc, _] = exercise(&p, n, seed, None);
            // The vectors of `exercise`.
            let mut state = seed;
            let x = entries(&vector(&p, n, &mut state, None));
            let ys: Vec<Vec<f64>> = (0..7)
                .map(|_| entries(&vector(&p, n, &mut state, None)))
                .collect();
            let dot = |a: &[f64], b: &[f64]| accurate(a.iter().zip(b).map(|(a, b)| a * b));
            let norm = |a: &[f64]| {
                let [squares, _] = dot(a, a);
                [squares.sqrt(), squares.sqrt()]
            };
            let sum_abs = accurate(x.iter().map(|x| x.abs()));
            let max = x.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            // [the sum correct to rounding, the scale of the rounding], in the order of
            // `exercise`; the maximum norm (and the second entry of the others) exactly.
            let mut expected = vec![dot(&x, &ys[0]), dot(&x, &x)];
            expected.extend(ys.iter().map(|y| dot(&x, y)));
            expected.extend([sum_abs, [0.0; 2], norm(&x), [0.0; 2], [max, 0.0], [0.0; 2]]);
            expected.extend([sum_abs, norm(&x), norm(&ys[0]), dot(&x, &ys[1])]);
            expected.extend(ys[..3].iter().map(|y| dot(&x, y)));
            assert_eq!(expected.len(), ours.len());
            for (k, ((ours, petsc), [exact, scale])) in
                ours.iter().zip(&petsc).zip(&expected).enumerate()
            {
                let what = format!("{n} entries, reduction {k}: {ours:e}, PETSc's {petsc:e}");
                if *scale == 0.0 {
                    assert!(ours == petsc && ours == exact, "{what}");
                    continue;
                }
                let (to_exact, to_petsc) = ((ours - exact).abs(), (ours - petsc).abs());
                assert!(to_exact <= 1e-14 * scale, "{what}, exact {exact:e}");
                if n <= 5000 {
                    assert!(to_petsc <= 1e-14 * scale, "{what}");
                }
            }
        }
    }
}
