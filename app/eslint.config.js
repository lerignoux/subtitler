/**
 * Lint the browser app: plain ES modules loaded by index.html, no bundler and no
 * framework, so the linter is the only check they get before the browser does.
 */
import js from "@eslint/js";
import globals from "globals";

export default [
  {
    // ffmpeg.wasm is downloaded by tools/fetch_wasm.sh, not our code
    ignores: ["vendor/**", "node_modules/**"],
  },
  js.configs.recommended,
  {
    files: ["*.js"],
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
    // the node tests import the modules above directly, which is why they get node
    // globals and not the browser's
    files: ["tests/**/*.mjs", "eslint.config.js"],
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      globals: { ...globals.node },
    },
  },
];
