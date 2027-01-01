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
        v783: resolve(__dirname, 'v783.html'),
        malecns: resolve(__dirname, 'malecns.html'),
        coba: resolve(__dirname, 'coba.html'),
        embodied: resolve(__dirname, 'embodied.html'),
        probe: resolve(__dirname, 'probe.html'),
        gym: resolve(__dirname, 'gym.html'),
        scholarship: resolve(__dirname, 'scholarship.html'),
        world: resolve(__dirname, 'world.html'),
      },
    },
  },
  server: {
    port: 5173,
  },
});
