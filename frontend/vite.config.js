import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Dev-only proxy forwarding /api and /ws to http://localhost:8000 during Vite dev.
      // Production builds serve dist/ behind an HTTPS/WSS reverse proxy (same origin)
      // or explicit CORS_ALLOWED_ORIGINS + WS_ALLOWED_ORIGINS configured on FastAPI.
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
    },
  },
})
