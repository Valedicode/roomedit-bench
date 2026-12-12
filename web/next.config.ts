import type { NextConfig } from "next";

// The page calls /api/*; in development these go to the Python API (c5/api.py).
const API = process.env.C5_API_URL ?? "http://127.0.0.1:8000";
// Static build (GitHub Pages): no server, the replay data comes from public/data
// (python -m c5.export_static), served under NEXT_PUBLIC_BASE_PATH.
const STATIC = process.env.NEXT_PUBLIC_C5_STATIC === "1";
const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const config: NextConfig = {
  reactStrictMode: true,
  agentRules: false, // do not generate an AGENTS.md on each dev start
  ...(STATIC
    ? { output: "export", basePath: BASE || undefined, images: { unoptimized: true }, trailingSlash: true }
    : {
        // a live turn can take minutes (model calls plus checker retries); the proxy default is 30 s
        experimental: { proxyTimeout: 15 * 60 * 1000 },
        async rewrites() {
          return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
        },
      }),
};

export default config;
