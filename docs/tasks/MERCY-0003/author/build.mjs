// Build the existing App in a temporary directory, including its normal persona assets.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "../../../../frontend/node_modules/vite/dist/node/index.js";

const root = fileURLToPath(new URL("../../../../frontend/", import.meta.url));
await build({
  root,
  define: {"import.meta.env.VITE_XIAOXUN_LOCAL": JSON.stringify("1")},
  configFile: path.join(root, "vite.config.ts"),
  configLoader: "runner",
  cacheDir: path.join(process.argv[2], ".vite-cache"),
  plugins: [{
    name: "isolated-companion-origin",
    enforce: "pre",
    transform(source, id) {
      if (id === path.join(root, "src/mediaHelpers.js")) {
        const original = '"http://127.0.0.1:8000"';
        if (!source.includes(original)) throw new Error("Check current API_BASE before building an isolated instance");
        return source.replace(original, "window.location.origin");
      }
    },
    transformIndexHtml(html) {
      return html.replace(/<link\b[^>]*https:\/\/fonts\.(?:googleapis|gstatic)\.com[^>]*>/gs, "");
    },
  }],
  build: {outDir: path.resolve(process.argv[2], "site"), emptyOutDir: false},
});
