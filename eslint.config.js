import js from "@eslint/js";
import globals from "globals";

/**
 * One lint config for the whole repo, run by `npm run lint` and by CI.
 *
 * The browser app (app/) is plain ES modules loaded by index.html — no bundler, no
 * framework — so it gets the browser globals and nothing node. The node test files
 * (tests/) reach those same modules directly, which is why they get node globals.
 *
 * `app/vendor/` is downloaded ffmpeg.wasm (tools/fetch_wasm.sh), not our code.
 */
export default [
  {
    ignores: ["app/vendor/**", "node_modules/**", ".venv/**", "models/**", "jobs/**"],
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
    files: ["tests/**/*.mjs", "eslint.config.js"],
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      globals: { ...globals.node },
    },
  },
];
