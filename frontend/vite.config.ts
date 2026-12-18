import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  // Path the built app is served under, e.g. VITE_BASE_PATH=/glydentify/ behind a proxy.
  base: process.env.VITE_BASE_PATH || "/",
  plugins: [react()],
  server: {
    port: 5173
  }
});
