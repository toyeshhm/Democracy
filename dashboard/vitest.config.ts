import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@': path.resolve(__dirname, './src') } },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    // The documented local defaults, so the tests pass on a fresh clone with no .env.
    env: { VITE_AUTOMATION_URL: 'http://localhost:8000', VITE_PERCEPTION_URL: 'http://localhost:8008' },
  },
})
