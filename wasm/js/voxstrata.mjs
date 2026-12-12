// The live browser API of voxstrata (declared in `voxstrata.d.ts`, described in docs/contracts.md,
// "Live API"): `voxstrata.wasm` (crates/voxstrata-wasm, a WASI preview 1 reactor) in a JavaScript
// host, with the batched kernel of the cell model compiled in the page by sbmlsim-core.
//
// Plain ECMAScript without dependencies and without APIs of Node, so it runs in browsers, in
// workers and in Node alike. sbmlsim-core's `compile.mjs` and `kernel.mjs` lie beside it in
// `sbmlsim-core/` (copied there by scripts/wasm/build.sh).
//
// The modules and how they are linked, as in the wasmtime host of `wasm/host`:
//
// - `voxstrata.wasm` imports its memory (`env.memory`), which this file creates for each
//   simulation (at the minimum the module records in its custom section `voxstrata.memory`, with
//   `memory.maximumPages` as its maximum), a few functions of WASI preview 1, which this file
//   implements over nothing (no files, no environment, no arguments; what voxstrata writes to
//   stdout and stderr is kept for the messages of a trap), and `voxstrata_kernel.init`,
//   `voxstrata_kernel.advance` and `voxstrata_kernel.assign`, which are bound late, to the kernel
//   once it is instantiated.
// - The kernel (`compileKernel` of the SBML text with `compiler.wasm`, of the contract `kernel/2`
//   of sbmlsim-core, with the linked species of `cells.species` driven) is instantiated after
//   voxstrata, with the same memory and `mathlib.wasm`.
// - With a kernel pool (`createKernelPool` of `pool.mjs`, the option `pool`), the compiled kernel
//   is attached to the pool's workers as well, and `voxstrata_kernel.advance` runs a call of many
//   points on the pool and the kernel on voxstrata's memory together; `init` and `assign` stay on
//   that kernel. `Simulation.free()` detaches the pool.
//
// Each simulation has its own instance of `voxstrata.wasm`: after a trap (a panic, an allocation
// past the memory cap) the instance is in the middle of a call and is discarded with its
// simulation, which is marked unusable; the next `createSimulation` instantiates afresh. An
// error of voxstrata (a refused input, a failed step) is not a trap: it is thrown as an `Error`
// with voxstrata's message and the simulation stays usable.

import { holdPool } from "./pool.mjs";
import { createCompiler } from "./sbmlsim-core/compile.mjs";
import { instantiateKernel } from "./sbmlsim-core/kernel.mjs";

export { createKernelPool } from "./pool.mjs";

/** The bytes of a wasm page. */
const PAGE = 65536;

/** The most wasm pages of a wasm32 memory (4 GiB). */
const MAX_PAGES = 65536;

/** The most bytes of voxstrata's stdout and stderr each which are kept. */
const STDIO_CAPACITY = 1 << 20;

/**
 * A `scene/1` document of parametric lobules (`mesh.format` `lobules`, docs/contracts.md).
 * Parameters which are not given are left out, so that voxstrata's defaults apply; the tag and
 * map names are the caller's.
 *
 * @param {import("./voxstrata.d.ts").LobuleParams} params
 * @param {import("./voxstrata.d.ts").LobuleTags} tags
 * @returns {object}
 */
export function lobuleScene(params, tags) {
  if (params === null || typeof params !== "object") {
    throw new TypeError("lobuleScene needs the parameters as an object");
  }
  if (tags === null || typeof tags !== "object") {
    throw new TypeError("lobuleScene needs the tags as an object");
  }
  for (const key of ["centre", "corner", "outer", "area", "zonation"]) {
    if (typeof tags[key] !== "string") {
      throw new TypeError(`lobuleScene needs the name tags.${key}`);
    }
  }
  const known = new Set([
    "lobuleRadiusUm",
    "rings",
    "jitter",
    "seed",
    "centreRadiusUm",
    "cornerRadiusUm",
    "wallSizeUm",
    "interiorSizeUm",
  ]);
  for (const key of Object.keys(params)) {
    if (!known.has(key)) throw new TypeError(`lobuleScene has no parameter ${key}`);
  }
  /** `object` without the keys whose value is undefined. */
  const defined = (object) =>
    Object.fromEntries(Object.entries(object).filter(([, value]) => value !== undefined));
  const size = defined({ wall_um: params.wallSizeUm, interior_um: params.interiorSizeUm });
  const mesh = defined({
    format: "lobules",
    lobule_radius_um: params.lobuleRadiusUm,
    rings: params.rings,
    jitter: params.jitter,
    seed: params.seed,
    centre: defined({ radius_um: params.centreRadiusUm, tag: tags.centre }),
    corner: defined({ radius_um: params.cornerRadiusUm, tag: tags.corner }),
    outer_tag: tags.outer,
    area_tag: tags.area,
    size: Object.keys(size).length > 0 ? size : undefined,
    zonation: { map: tags.zonation },
  });
  return { version: "scene/1", dimension: 2, units: { length: "um" }, mesh };
}

/** A module, compiled when it is given as bytes. */
async function toModule(source, what) {
  if (source instanceof WebAssembly.Module) return source;
  try {
    return await WebAssembly.compile(source);
  } catch (error) {
    throw new Error(`${what} does not compile: ${error.message}`);
  }
}

/** The custom section in which scripts/wasm/build.sh records the memory voxstrata imports. */
const MEMORY_SECTION = "voxstrata.memory";

/**
 * The least memory `module` (voxstrata.wasm) imports, in wasm pages: from its custom section
 * `voxstrata.memory`, since the JavaScript API cannot read the limits of an import.
 */
function minimumPages(module) {
  const imports = WebAssembly.Module.imports(module);
  if (!imports.some((i) => i.module === "env" && i.name === "memory" && i.kind === "memory")) {
    throw new Error("voxstrata.wasm does not import env.memory: build it with scripts/wasm/build.sh");
  }
  const [section] = WebAssembly.Module.customSections(module, MEMORY_SECTION);
  const pages = section && JSON.parse(new TextDecoder().decode(section)).minimum_pages;
  if (!Number.isInteger(pages) || pages < 1) {
    throw new Error(
      `voxstrata.wasm has no custom section ${MEMORY_SECTION} with its least memory: build it ` +
        "with scripts/wasm/build.sh",
    );
  }
  return pages;
}

/** A `proc_exit` of voxstrata: it ends the instance like a trap. */
class WasiExit extends Error {
  constructor(code) {
    super(`voxstrata.wasm exited with code ${code}`);
    this.name = "WasiExit";
  }
}

/** WASI preview 1 errno values. */
const ERRNO = { success: 0, badf: 8, inval: 28, nosys: 52 };

/**
 * The functions of WASI preview 1 which voxstrata imports, over nothing: no files (no preopened
 * directories, every descriptor but 0, 1 and 2 is bad), no environment, the clocks of the host,
 * random bytes of `crypto`; stdout and stderr are kept as text (up to `STDIO_CAPACITY` bytes).
 */
class Wasi {
  constructor() {
    this.memory = null;
    this.out = { 1: [], 2: [] };
    this.length = { 1: 0, 2: 0 };
    const view = () => new DataView(this.memory.buffer);
    const bytes = () => new Uint8Array(this.memory.buffer);
    const nosys = () => ERRNO.nosys;
    const badf = () => ERRNO.badf;
    this.imports = {
      args_get: () => ERRNO.success,
      args_sizes_get: (count, size) => {
        view().setUint32(count, 0, true);
        view().setUint32(size, 0, true);
        return ERRNO.success;
      },
      environ_get: () => ERRNO.success,
      environ_sizes_get: (count, size) => {
        view().setUint32(count, 0, true);
        view().setUint32(size, 0, true);
        return ERRNO.success;
      },
      clock_res_get: (id, resolution) => {
        view().setBigUint64(resolution, 1000n, true);
        return ERRNO.success;
      },
      clock_time_get: (id, precision, time) => {
        let ns;
        if (id === 0) ns = BigInt(Date.now()) * 1000000n;
        else if (id === 1 || id === 2 || id === 3) {
          ns = BigInt(Math.round(performance.now() * 1e6));
        } else return ERRNO.inval;
        view().setBigUint64(time, ns, true);
        return ERRNO.success;
      },
      random_get: (buf, len) => {
        const target = bytes().subarray(buf, buf + len);
        for (let k = 0; k < len; k += 65536) {
          crypto.getRandomValues(target.subarray(k, Math.min(len, k + 65536)));
        }
        return ERRNO.success;
      },
      fd_write: (fd, iovs, count, written) => {
        if (fd !== 1 && fd !== 2) return ERRNO.badf;
        const v = view();
        let total = 0;
        for (let k = 0; k < count; k++) {
          const ptr = v.getUint32(iovs + 8 * k, true);
          const len = v.getUint32(iovs + 8 * k + 4, true);
          const keep = Math.min(len, STDIO_CAPACITY - this.length[fd]);
          if (keep > 0) {
            this.out[fd].push(bytes().slice(ptr, ptr + keep));
            this.length[fd] += keep;
          }
          total += len;
        }
        v.setUint32(written, total, true);
        return ERRNO.success;
      },
      fd_fdstat_get: (fd, stat) => {
        if (fd > 2) return ERRNO.badf;
        const v = view();
        // A character device without rights to seek: a terminal, as the descriptors of a
        // process without files.
        v.setUint8(stat, 2);
        v.setUint16(stat + 2, 0, true);
        v.setBigUint64(stat + 8, fd === 0 ? 2n : 64n, true);
        v.setBigUint64(stat + 16, 0n, true);
        return ERRNO.success;
      },
      fd_fdstat_set_flags: badf,
      fd_filestat_get: badf,
      fd_prestat_get: badf,
      fd_prestat_dir_name: badf,
      fd_read: badf,
      fd_readdir: badf,
      fd_seek: badf,
      fd_close: badf,
      path_create_directory: badf,
      path_filestat_get: badf,
      path_open: badf,
      path_remove_directory: badf,
      path_unlink_file: badf,
      poll_oneoff: nosys,
      sched_yield: () => ERRNO.success,
      proc_exit: (code) => {
        throw new WasiExit(code);
      },
    };
  }

  /** What voxstrata wrote to the descriptor `fd` (1 or 2). */
  text(fd) {
    const all = new Uint8Array(this.length[fd]);
    let offset = 0;
    for (const chunk of this.out[fd]) {
      all.set(chunk, offset);
      offset += chunk.length;
    }
    return new TextDecoder().decode(all);
  }
}

/**
 * What a failed allocation before a trap writes to stderr, a line each, as its source words it:
 * Rust's allocation error (`memory allocation of <n> bytes failed`) and libCEED's `CeedMalloc`,
 * `CeedCalloc` and `CeedRealloc` (`<file>:<line> in <function>(): <call> failed to allocate <n>
 * members of size <size>`).
 */
const TRAP_ALLOCATION_FAILED = new RegExp(
  String.raw`^(?:memory allocation of \d+ bytes failed|\S+:\d+ in \w+\(\): ` +
    String.raw`(?:posix_memalign|calloc|realloc) failed to allocate \d+ members of size \d+)$`,
  "m",
);

/**
 * A failed allocation in the message of an error of voxstrata: PETSc's `PETSC_ERR_MEM` (55) as the
 * petsc crate formats it, the whole message or a cause in its chain (after ": ").
 */
const ERROR_ALLOCATION_FAILED = /(?:^|: )PETSc error 55: Out of memory/;

/** `bytes` in MiB, rounded. */
const mebibytes = (bytes) => Math.round(bytes / (1 << 20));

/**
 * When `text` tells of a failed allocation by `pattern` (`TRAP_ALLOCATION_FAILED` for stderr of
 * a trap, `ERROR_ALLOCATION_FAILED` for a message of voxstrata): what the memory of `instance`
 * was, against its cap if it has one; else `null`.
 */
function memoryNote(instance, text, pattern) {
  if (!pattern.test(text)) return null;
  const used = mebibytes(instance.memory.buffer.byteLength);
  const pages = instance.maximumPages;
  return pages !== undefined
    ? `voxstrata.wasm needs more memory than its maximum of ${pages} wasm pages ` +
        `(${mebibytes(pages * PAGE)} MiB, memory.maximumPages): an allocation failed with ` +
        `${used} MiB in use`
    : `voxstrata.wasm ran out of memory: an allocation failed with ${used} MiB in use`;
}

/** The `Error` of a trap of `instance` in the call `what` (`cause` what the engine threw). */
function trapError(instance, what, cause) {
  const stderr = instance.wasi.text(2).trim();
  const parts = [];
  const note = memoryNote(instance, stderr, TRAP_ALLOCATION_FAILED);
  if (note) parts.push(note);
  const message = cause instanceof Error ? cause.message : String(cause);
  parts.push(`voxstrata.wasm trapped in ${what} (${message}) and was discarded`);
  if (stderr) parts.push(`it wrote to stderr: ${stderr}`);
  return new Error(parts.join("; "), { cause });
}

/** An instance of `voxstrata.wasm` with its kernel, and the calls of its C ABI. */
class Instance {
  constructor(exports, memory, wasi, maximumPages) {
    this.exports = exports;
    this.memory = memory;
    this.wasi = wasi;
    this.maximumPages = maximumPages;
    /** The `Error` of the trap which ended this instance, `null` while it lives. */
    this.trap = null;
  }

  /** Calls the export `name`; a trap ends the instance and is thrown as an `Error`. */
  call(name, ...args) {
    if (this.trap) throw this.unusable();
    try {
      return this.exports[name](...args);
    } catch (cause) {
      this.trap = trapError(this, name, cause);
      throw this.trap;
    }
  }

  /** The `Error` of a call after the trap. */
  unusable() {
    return new Error(
      `the simulation is unusable: voxstrata.wasm trapped before and was discarded (${this.trap.message})`,
    );
  }

  /** `bytes` copied into memory voxstrata allocated: its address (free with `release`). */
  write(bytes) {
    const ptr = bytes.length === 0 ? 0 : this.call("voxstrata_alloc", bytes.length) >>> 0;
    if (ptr === 0 && bytes.length > 0) {
      throw new Error(`voxstrata_alloc of ${bytes.length} bytes failed`);
    }
    new Uint8Array(this.memory.buffer).set(bytes, ptr);
    return ptr;
  }

  release(ptr, length) {
    if (length > 0) this.call("voxstrata_free", ptr, length);
  }

  /**
   * voxstrata's message of the last error, after the note on the memory when it tells of a
   * failed allocation.
   */
  error() {
    const ptr = this.call("voxstrata_error_ptr") >>> 0;
    const len = this.call("voxstrata_error_len") >>> 0;
    const message = new TextDecoder().decode(new Uint8Array(this.memory.buffer, ptr, len));
    const note = memoryNote(this, message, ERROR_ALLOCATION_FAILED);
    return note ? `${note}: ${message}` : message;
  }

  /** A copy of the bytes of the array `name` of the simulation `handle`. */
  array(handle, name) {
    const bytes = new TextEncoder().encode(name);
    const namePtr = this.write(bytes);
    let ptr;
    try {
      ptr = this.call("voxstrata_array", handle, namePtr, bytes.length) >>> 0;
    } finally {
      if (!this.trap) this.release(namePtr, bytes.length);
    }
    if (ptr === 0) throw new Error(this.error());
    const len = this.call("voxstrata_array_len") >>> 0;
    return this.memory.buffer.slice(ptr, ptr + len);
  }

  json(handle, name) {
    return JSON.parse(new TextDecoder().decode(this.array(handle, name)));
  }
}

/** A running simulation (see `Simulation` in `voxstrata.d.ts`). */
class Simulation {
  #instance;
  #handle;
  #freed = false;
  #done = false;
  #time;
  #meta;
  #mesh;
  #times;
  #cellIds;
  #flow;
  #vessels;
  #properties;
  #totals;

  /** The held kernel pool, released by `free`, or `null`. */
  #pool;

  constructor(instance, handle, pool) {
    this.#instance = instance;
    this.#handle = handle;
    this.#pool = pool;
    this.#meta = instance.json(handle, "meta");
    this.#times = new Float64Array(instance.array(handle, "time"));
    // The tags of the cells (`dim == dimension`) and of their facets (`dim == dimension - 1`).
    const { dimension } = this.#meta;
    const tags = {};
    const facets = {};
    for (const { name, dim } of this.#meta.tags) {
      if (dim === dimension) {
        tags[name] = new Uint32Array(instance.array(handle, `mesh/tags/${name}`));
      } else if (dim === dimension - 1) {
        facets[name] = new Uint32Array(instance.array(handle, `mesh/facets/${name}`));
      } else {
        const d = dimension;
        const must = `dim must be ${d - 1} or ${d} in a ${d}D result`;
        throw new Error(`tag '${name}': ${must}, got ${dim}`);
      }
    }
    this.#mesh = Object.freeze({
      dimension,
      vertices: new Float64Array(instance.array(handle, "mesh/vertices")),
      cells: new Uint32Array(instance.array(handle, "mesh/cells")),
      element: new BigUint64Array(instance.array(handle, "mesh/element")),
      tags: Object.freeze(tags),
      facets: Object.freeze(facets),
    });
    this.#cellIds = new BigUint64Array(instance.array(handle, "cells/element"));
    // What does not change with time, where the root attributes name it, as a store holds it.
    const f64 = (name) => new Float64Array(instance.array(handle, name));
    this.#flow = this.#meta.flow
      ? Object.freeze({ pressure: f64("flow/pressure"), velocity: f64("flow/velocity") })
      : null;
    this.#vessels = this.#meta.vessels
      ? Object.freeze({
          start: f64("vessels/start"),
          end: f64("vessels/end"),
          radius: f64("vessels/radius"),
          tree: new Uint8Array(instance.array(handle, "vessels/tree")),
          trees: Object.freeze(instance.json(handle, "vessels").trees),
        })
      : null;
    this.#totals = Object.freeze(this.#meta.totals ? instance.json(handle, "totals") : []);
    this.#properties = Object.freeze(
      (this.#meta.properties ? instance.json(handle, "properties") : []).map((p) =>
        Object.freeze({ ...p, values: f64(`properties/${p.name}`) }),
      ),
    );
    this.#advance();
  }

  /** The instance, unless the simulation was freed or its instance trapped. */
  #live() {
    if (this.#freed) throw new Error("the simulation was freed: it is unusable");
    if (this.#instance.trap) throw this.#instance.unusable();
    return this.#instance;
  }

  /** `voxstrata_next_output`: the index reached, `null` at the end. */
  #advance() {
    const instance = this.#instance;
    const index = instance.call("voxstrata_next_output", this.#handle);
    if (index === -2) throw new Error(instance.error());
    if (index === -1) {
      this.#done = true;
      return null;
    }
    if (index < 0) throw new Error(`voxstrata_next_output gave ${index}`);
    this.#time = instance.call("voxstrata_time", this.#handle);
    this.#meta = instance.json(this.#handle, "meta");
    return index;
  }

  /** The mesh: the same arrays on every access (see `SimulationMesh` in the declarations). */
  get mesh() {
    this.#live();
    return this.#mesh;
  }

  get times() {
    this.#live();
    return this.#times.slice();
  }

  get time() {
    this.#live();
    return this.#time;
  }

  get meta() {
    this.#live();
    return structuredClone(this.#meta);
  }

  get cellIds() {
    this.#live();
    return this.#cellIds.slice();
  }

  /** The bytes of the simulation's wasm memory now: its peak so far (a memory never shrinks). */
  get memoryBytes() {
    return this.#live().memory.buffer.byteLength;
  }

  step() {
    this.#live();
    if (this.#done) return null;
    return this.#advance();
  }

  field(id) {
    return new Float64Array(this.#live().array(this.#handle, `fields/${id}`));
  }

  cellValues(name) {
    return new Float64Array(this.#live().array(this.#handle, `cells/${name}`));
  }

  summary() {
    return this.#live().json(this.#handle, "summary");
  }

  meshQuality() {
    return this.#live().json(this.#handle, "quality");
  }

  /** The steady perfusion, the same arrays on every access, `null` without one. */
  get flow() {
    this.#live();
    return this.#flow;
  }

  /** The vessel trees of the scene, the same arrays on every access, `null` without them. */
  get vessels() {
    this.#live();
    return this.#vessels;
  }

  /** The fixed properties per cell or vertex, the same arrays on every access. */
  get properties() {
    this.#live();
    return this.#properties;
  }

  totals() {
    const instance = this.#live();
    if (this.#totals.length === 0) return [];
    // All of them in one call, `[k, T]`: each total a view of the one buffer.
    const all = new Float64Array(instance.array(this.#handle, "totals/values"));
    const T = this.#times.length;
    return this.#totals.map((t, k) => ({ ...t, values: all.subarray(k * T, (k + 1) * T) }));
  }

  runInfo() {
    const instance = this.#live();
    return this.#meta.run ? instance.json(this.#handle, "run") : null;
  }

  log() {
    return new TextDecoder().decode(this.#live().array(this.#handle, "log"));
  }

  free() {
    if (this.#freed) return;
    this.#freed = true;
    try {
      if (!this.#instance.trap) this.#instance.call("voxstrata_destroy", this.#handle);
    } finally {
      this.#instance = null;
      this.#pool?.release();
      this.#pool = null;
    }
  }
}

/**
 * Creates a simulation (see `createSimulation` in `voxstrata.d.ts`).
 *
 * @param {import("./voxstrata.d.ts").CreateOptions} options
 * @returns {Promise<import("./voxstrata.d.ts").Simulation>}
 */
export async function createSimulation(options) {
  if (options === null || typeof options !== "object") {
    throw new TypeError("createSimulation needs its options");
  }
  const { voxstrata, compiler, mathlib, sbml, scene, study, mesh, memory, pool } = options;
  for (const [name, value] of Object.entries({ voxstrata, compiler, mathlib })) {
    if (!value) throw new TypeError(`createSimulation needs ${name}`);
  }
  if (scene === null || typeof scene !== "object") {
    throw new TypeError("createSimulation needs the scene as an object");
  }
  if (study === null || typeof study !== "object") {
    throw new TypeError("createSimulation needs the study as an object");
  }
  const cells = study.cells !== undefined && study.cells !== null;
  if (cells && typeof sbml !== "string") {
    throw new TypeError("createSimulation needs the SBML text of the cell model");
  }
  let maximumPages;
  if (memory !== undefined) {
    maximumPages = memory?.maximumPages;
    if (!Number.isInteger(maximumPages) || maximumPages < 1 || maximumPages > MAX_PAGES) {
      throw new RangeError(
        `memory.maximumPages must be an integer within 1 and ${MAX_PAGES}, got ${maximumPages}`,
      );
    }
  }

  // The pool is held from here on (it throws when it is broken or holds another simulation), and
  // released again when this simulation is freed or cannot be created. `null` is no pool.
  const held = pool === undefined || pool === null ? null : holdPool(pool);
  try {
    return await create(options, maximumPages, cells, held);
  } catch (error) {
    held?.release();
    throw error;
  }
}

/** The rest of `createSimulation`, with the checked options and the held pool `held`. */
async function create(options, maximumPages, cells, held) {
  const { voxstrata, compiler, mathlib, sbml, scene, study, mesh } = options;
  const voxstrataModule = await toModule(voxstrata, "voxstrata.wasm");
  // The memory voxstrata imports and the kernel works in: created here, capped at maximumPages.
  const initial = minimumPages(voxstrataModule);
  if (maximumPages !== undefined && initial > maximumPages) {
    throw new Error(
      `voxstrata.wasm needs at least ${initial} wasm pages of memory, more than ` +
        `memory.maximumPages ${maximumPages}`,
    );
  }
  const wasmMemory = new WebAssembly.Memory(
    maximumPages === undefined ? { initial } : { initial, maximum: maximumPages },
  );
  const mathlibModule = await toModule(mathlib, "mathlib.wasm");
  let kernel = null;
  if (cells) {
    const sbmlCompiler = await createCompiler({ compiler: await toModule(compiler, "compiler.wasm") });
    // The coupling drives the linked species.
    kernel = sbmlCompiler.compileKernel(sbml, {
      driven: study.cells.species.map((link) => link.species),
    });
  }

  const wasi = new Wasi();
  let bound = null;
  /** The advance of the pool once it is attached. */
  let pooled = null;
  const kernelCall = (name) => {
    if (!bound) throw new Error(`voxstrata_kernel.${name} called before the kernel is instantiated`);
    return bound[name];
  };
  const imports = {
    env: { memory: wasmMemory },
    wasi_snapshot_preview1: wasi.imports,
    voxstrata_kernel: {
      init: (n, parameters, state) => kernelCall("init")(n, parameters, state),
      advance: (n, state, parameters, control, counts, context, scratch) =>
        pooled
          ? pooled(n, state, parameters, control, counts, context, scratch)
          : kernelCall("advance")(n, state, parameters, control, counts, context, scratch),
      assign: (n, state, parameters, control) =>
        kernelCall("assign")(n, state, parameters, control),
    },
  };
  let exports;
  try {
    ({ exports } = await WebAssembly.instantiate(voxstrataModule, imports));
  } catch (error) {
    throw new Error(`cannot instantiate voxstrata.wasm: ${error.message}`, { cause: error });
  }
  wasi.memory = wasmMemory;
  const instance = new Instance(exports, wasmMemory, wasi, maximumPages);
  if (typeof exports._initialize === "function") instance.call("_initialize");
  if (kernel) {
    bound = await instantiateKernel({
      wasm: kernel.wasm,
      mathlib: mathlibModule,
      memory: wasmMemory,
    });
    if (held) {
      await held.attach(bound.module, mathlibModule, kernel.description);
      pooled = (...args) => held.advance(bound, wasmMemory, ...args);
    }
  }

  const request = { scene, study };
  if (kernel) request.kernel = kernel.description;
  if (mesh !== undefined) request.mesh = mesh;
  const bytes = new TextEncoder().encode(JSON.stringify(request));
  const ptr = instance.write(bytes);
  const handle = instance.call("voxstrata_create", ptr, bytes.length);
  instance.release(ptr, bytes.length);
  if (handle < 0) throw new Error(instance.error());
  return new Simulation(instance, handle, held);
}
