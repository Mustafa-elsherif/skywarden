import { defineConfig } from "vite";

// Served from https://<user>.github.io/skywarden/ in production.
export default defineConfig(({ command }) => ({
  base: command === "build" ? "/skywarden/" : "/",
  build: { target: "es2020", outDir: "dist", assetsInlineLimit: 0 },
}));
