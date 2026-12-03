import type { NextConfig } from "next";

// The page calls /api/*; in development these go to the Python API (c5/api.py).
const API = process.env.C5_API_URL ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  reactStrictMode: true,
  agentRules: false, // do not generate an AGENTS.md on each dev start
  // a live turn can take minutes (model calls plus checker retries); the proxy default is 30 s
  experimental: { proxyTimeout: 15 * 60 * 1000 },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default config;
