// Compiles the batched kernel (kernel/2) of an SBML model with compiler.wasm of sbmlsim-core, as
// a page does: `compiler.compileKernel` of sbmlsim-core's js/compile.mjs, which gives the bytes
// of `sbmlsim-core compile --kernel`, with the species of the optional list `driven` (comma
// separated SBML ids) driven, as `compileKernel(sbml, { driven })` and `--driven` drive them.
//
// Usage: node compile_kernel.mjs <compile.mjs> <compiler.wasm> <model.xml> <out dir> [driven]
// Writes <out dir>/kernel.wasm and <out dir>/kernel.json.

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [compileModule, compilerWasm, model, out, drivenList] = process.argv.slice(2);
if (!out) {
  console.error(
    "usage: node compile_kernel.mjs <compile.mjs> <compiler.wasm> <model.xml> <out dir> [driven]",
  );
  process.exit(2);
}
const driven = drivenList ? drivenList.split(",") : [];
const { createCompiler } = await import(pathToFileURL(resolve(compileModule)).href);
const compiler = await createCompiler({ compiler: await readFile(compilerWasm) });
const { wasm, description } = compiler.compileKernel(await readFile(model, "utf8"), { driven });
await mkdir(out, { recursive: true });
await writeFile(join(out, "kernel.wasm"), wasm);
await writeFile(join(out, "kernel.json"), JSON.stringify(description, null, 2) + "\n");
