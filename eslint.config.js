/**
 * Lint the browser app: plain ES modules loaded by index.html, no bundler and no
 * framework, so the linter is the only check they get before the browser does.
 */
import js from "@eslint/js";
import globals from "globals";

export default [
  {
    // not ours to lint: the downloaded ffmpeg.wasm (tools/fetch_wasm.sh) and the local
    // virtualenv, which `eslint .` would otherwise walk into its vendored js
    ignores: ["app/vendor/**", "node_modules/**", ".venv/**"],
  },
  js.configs.recommended,
  {
    files: ["app/**/*.js"],
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      globals: { ...globals.browser, Worker: "readonly" },
    },
    rules: {
      // the app is written by hand and runs with no build step: an unused variable is
      // a rename that did not finish, and a shadowed `event` is how a handler starts
      // reading the wrong thing
      "no-unused-vars": ["error", { args: "none" }],
      "no-shadow": ["error", { builtinGlobals: true }],
      "no-empty": ["error", { allowEmptyCatch: true }],
      eqeqeq: ["error", "smart"],
      "prefer-const": "error",
      curly: ["error", "multi-line"],
    },
  },
  {
    // the node tests import the app modules directly, which is why they get node
    // globals and not the browser's
    files: ["tests/**/*.mjs", "eslint.config.js"],
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      globals: { ...globals.node },
    },
  },
];
