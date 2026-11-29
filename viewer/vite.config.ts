import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vitest/config'

// The tests run in Node against stores served over HTTP by the test itself (test/http.ts), so
// that the source reads them as the viewer does. At most two workers: the local runs share the
// machine with the simulations (docs/development.md).
export default defineConfig({
  plugins: [vue()],
  build: {
    target: 'es2022',
    sourcemap: true,
  },
  test: {
    environment: 'node',
    include: ['test/**/*.test.ts'],
    maxWorkers: 2,
  },
})
