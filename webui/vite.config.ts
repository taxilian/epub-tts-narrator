import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The server (audiobook-render web) serves the built page from epub_tts_narrator/web/static.
// With `audiobook-render web --dev`, `npm run dev` serves the page and proxies the API to it.
const server = "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../epub_tts_narrator/web/static", emptyOutDir: true, sourcemap: false },
  server: {
    host: "localhost",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: server }, "/login": { target: server } },
  },
});
