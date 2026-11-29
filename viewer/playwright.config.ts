import { defineConfig } from '@playwright/test'

// The end-to-end tests: Chromium with WebGPU, on SwiftShader (the CPU implementation of Vulkan
// that Chromium ships), against the pages of the Vite dev server. `--enable-unsafe-webgpu` turns
// WebGPU on where Chromium does not by default (Linux); `--use-webgpu-adapter=swiftshader` takes
// SwiftShader also on a machine with a GPU, so that the pixels are the same everywhere. Without
// `--use-angle=swiftshader`, `--enable-features=Vulkan` and `--use-vulkan=swiftshader`, a frame
// presented to a canvas ends the GPU instance ("A valid external Instance reference no longer
// exists"), while drawing into a texture works; the last one matters on a machine without a GPU
// (as the CI runners), where the first two alone are not enough. One worker: the local runs share the machine with the simulations
// (docs/development.md).
const PORT = 5181

export default defineConfig({
  testDir: 'e2e',
  // the store of slidesim run, once for all workers (where the native binary exists)
  globalSetup: './e2e/global-setup.ts',
  outputDir: 'test-results',
  workers: 1,
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  reporter: process.env.CI ? 'github' : 'line',
  timeout: 60_000,
  use: {
    baseURL: `http://127.0.0.1:${String(PORT)}`,
    browserName: 'chromium',
    launchOptions: {
      args: [
        '--enable-unsafe-webgpu',
        '--use-webgpu-adapter=swiftshader',
        '--use-angle=swiftshader',
        '--enable-features=Vulkan',
        '--use-vulkan=swiftshader',
      ],
    },
  },
  webServer: {
    command: `node node_modules/vite/bin/vite.js --host 127.0.0.1 --port ${String(PORT)} --strictPort`,
    url: `http://127.0.0.1:${String(PORT)}/e2e/harness/render.html`,
    reuseExistingServer: false,
    stdout: 'ignore',
    stderr: 'pipe',
  },
})
