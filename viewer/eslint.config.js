import js from '@eslint/js'
import prettier from 'eslint-config-prettier/flat'
import vue from 'eslint-plugin-vue'
import globals from 'globals'
import tseslint from 'typescript-eslint'

export default tseslint.config(
  {
    ignores: ['dist/**', 'test-results/**', 'playwright-report/**'],
  },
  js.configs.recommended,
  tseslint.configs.strictTypeChecked,
  tseslint.configs.stylisticTypeChecked,
  vue.configs['flat/recommended'],
  {
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'module',
      globals: { ...globals.browser },
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
        extraFileExtensions: ['.vue'],
      },
    },
  },
  {
    files: ['**/*.vue'],
    languageOptions: { parserOptions: { parser: tseslint.parser } },
  },
  {
    // what runs in Node: the configuration, the scripts which write the test data, the tests (the
    // end-to-end ones drive the browser from Node; their pages, e2e/harness, run in it), and the
    // runner of the benchmark (its page, bench/slice.ts, runs in the browser)
    files: [
      'vite.config.ts',
      'playwright.config.ts',
      'scripts/**/*.ts',
      'test/**/*.ts',
      'e2e/**/*.spec.ts',
      'e2e/**/*.perf.ts',
      'e2e/global-setup.ts',
      'bench/run.ts',
      '**/*.js',
    ],
    languageOptions: { globals: { ...globals.node } },
  },
  {
    files: ['**/*.js'],
    extends: [tseslint.configs.disableTypeChecked],
  },
  prettier,
)
