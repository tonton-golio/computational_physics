import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import type { NextConfig } from "next";
import { BundleAnalyzerPlugin } from "webpack-bundle-analyzer";

// Next's persistent data cache tracks function arguments, but our course lives on disk.
// Include the inputs in the key so a rebuild immediately serves the edited lessons.
function courseRevision() {
  const root = "content/topics";
  const files = readdirSync(root, { recursive: true, encoding: "utf8" })
    .filter(file => /\.(md|txt)$/.test(file))
    .map(file => join(root, file));
  files.push("src/lib/topic-config.ts", "src/lib/topic-navigation.server.ts");
  const hash = createHash("sha256");
  for (const file of files.sort()) {
    hash.update(file).update("\0").update(readFileSync(file)).update("\0");
  }
  return hash.digest("hex");
}

const nextConfig: NextConfig = {
  env: { KOALA_COURSE_REVISION: courseRevision() },
  images: {
    // No remote images are consumed via next/image (only local /figures/* paths,
    // and the profile/leaderboard avatars use plain <img>). Avoid an open optimizer
    // proxy — add a specific hostname here if a remote next/image source is introduced.
    formats: ["image/webp", "image/avif"],
    deviceSizes: [640, 750, 828, 1080, 1200, 1920, 2048, 3840],
    imageSizes: [16, 32, 48, 64, 96, 128, 256, 384],
  },
  compress: true,
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          {
            key: "X-Content-Type-Options",
            value: "nosniff",
          },
          {
            key: "X-Frame-Options",
            value: "DENY",
          },
          // X-XSS-Protection is deprecated and can introduce vulnerabilities in
          // legacy browsers; modern guidance is to rely on CSP/sniff protection.
          {
            key: "Referrer-Policy",
            value: "strict-origin-when-cross-origin",
          },
          {
            key: "Permissions-Policy",
            value: "camera=(), microphone=(), geolocation=()",
          },
          {
            key: "Strict-Transport-Security",
            value: "max-age=63072000; includeSubDomains; preload",
          },
        ],
      },
      {
        source: "/_next/static/:path*",
        headers: [
          {
            key: "Cache-Control",
            value: "public, max-age=31536000, immutable",
          },
        ],
      },
      {
        source: "/figures/:path*",
        headers: [
          {
            key: "Cache-Control",
            value: "public, max-age=86400, s-maxage=86400, stale-while-revalidate=604800",
          },
        ],
      },
    ];
  },
  experimental: {
    optimizePackageImports: [
      "katex",
      "@react-three/fiber",
      "@react-three/drei",
    ],
    webVitalsAttribution: ["CLS", "LCP", "INP", "TTFB"],
  },
  turbopack: {},
  webpack: (config) => {
    if (process.env.ANALYZE === "true" && process.env.NODE_ENV === "production") {
      config.plugins.push(
        new BundleAnalyzerPlugin({
          analyzerMode: "static",
          reportFilename: "./analyze/client.html",
          openAnalyzer: false,
        })
      );
    }
    return config;
  },
  output: "standalone",
};

export default nextConfig;
