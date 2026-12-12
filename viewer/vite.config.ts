import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vitest/config'

// Every component is compiled as a custom element's (`features.customElement`): the viewer lives
// in the shadow root of `<voxstrata-viewer>` (src/element.ts), into which Vue puts the styles of
// all of them.
//
// The build (`npm run build`) is the module of the viewer's pages, `src/main.ts`, as
// `dist/voxstrata-viewer.js`, and that of the voxel viewer's, `voxel/main.ts`, as
// `dist/voxstrata-voxel-viewer.js`: a stable name, which the pages of the docs load (the chunks it
// imports carry a hash), with the styles inside; scripts/wasm/bundle.sh places it beside the live
// page. Its URLs are relative to the module (`base: './'`), wherever a page loads it from. The
// largest chunks are the codecs of numcodecs with their WebAssembly (zstd, blosc), which load
// only when a store or slide needs them. The CSS stays as written for the browsers with WebGPU
// (`cssTarget`): for older targets the minifier would rewrite `light-dark()` into variables which
// only a `color-scheme` of the same stylesheet sets, and the shadow root's tokens would be lost.
//
// The benchmark of the 3D renderers (bench/, with vtk.js, a devDependency) is served by the dev
// server only: the build has the one input below and never reaches it (bench/README.md).
//
// The tests run in Node against stores served over HTTP by the test itself (scripts/serve.ts),
// so that the source reads them as the viewer does. At most two workers: the local runs share the
// machine with the simulations (docs/development.md). The test files share their workers
// (`isolate: false`): none of them mocks, stubs or changes the state of a module.
export default defineConfig({
  plugins: [vue({ features: { customElement: true } })],
  base: './',
  // the pages' console stays in the browser: the end-to-end tests read it themselves, and the
  // messages the lost-device tests provoke on purpose are no news in the runner's output
  server: { forwardConsole: false },
  build: {
    target: 'es2022',
    sourcemap: true,
    outDir: 'dist',
    cssTarget: ['chrome123', 'edge123', 'firefox120', 'safari17.5'],
    chunkSizeWarningLimit: 800,
    rolldownOptions: {
      input: { 'voxstrata-viewer': 'src/main.ts', 'voxstrata-voxel-viewer': 'voxel/main.ts' },
      output: {
        entryFileNames: '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
      },
    },
  },
  test: {
    environment: 'node',
    include: ['test/**/*.test.ts'],
    maxWorkers: 2,
    isolate: false,
    // a test's time limit catches a hang, not a slow machine: the timing gates measure speed
    // (e2e/*.perf.ts). On the machine shared with simulations, the CPU-bound tests of 0.3 to
    // 0.6 s (the arrows' and the flow's feet, the resampling's memory, the store's refusals)
    // took 5.4 to 6.9 s with ten busy loops on each of the run's CPUs, past the default 5 s.
    testTimeout: 60_000,
    hookTimeout: 60_000,
  },
})
