import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";

/** @type {import('next').NextConfig} */
const nextConfig = {
  turbopack: {
    root: import.meta.dirname,
  },
};

export default function config(phase) {
  if (phase !== PHASE_DEVELOPMENT_SERVER) return nextConfig;

  return {
    ...nextConfig,
    // Development chunk URLs can be reused when the source changes.
    headers: async () => [{
      source: "/_next/static/chunks/:path*",
      headers: [{key: "Cache-Control", value: "no-store"}],
    }],
  };
}
