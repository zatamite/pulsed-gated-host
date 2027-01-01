import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    assetsInlineLimit: 0,
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        malecns: resolve(__dirname, 'malecns.html'),
        coba: resolve(__dirname, 'coba.html'),
        embodied: resolve(__dirname, 'embodied.html'),
        probe: resolve(__dirname, 'probe.html'),
      },
    },
  },
  server: {
    port: 5173,
  },
});
