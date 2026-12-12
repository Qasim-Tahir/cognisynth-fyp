/** @type {import('next').NextConfig} */
const nextConfig = {
  images: {
    unoptimized: true,
  },
  // The repo root has its own package-lock.json (server.js); pin the workspace root to this app.
  turbopack: {
    root: import.meta.dirname,
  },
}

export default nextConfig
