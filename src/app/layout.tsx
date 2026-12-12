import type { Metadata } from "next";

import "katex/dist/katex.min.css";
import "./globals.css";
import { Header } from "@/components/layout/Header";

import { WebVitalsReporter } from "@/components/performance/WebVitalsReporter";
import { Analytics } from "@vercel/analytics/next";
import { SpeedInsights } from "@vercel/speed-insights/next";
import { SuggestionBox } from "@/components/layout/SuggestionBox";

export const metadata: Metadata = {
  metadataBase: new URL("https://koalabrain.org"),
  title: { default: "Computational Physics · Koala Brain", template: "%s · Koala Brain" },
  description: "Anton Golles’s simulations and notes from his master’s in Computational Physics at the Niels Bohr Institute, University of Copenhagen.",
  keywords: ["computational physics", "quantum optics", "continuum mechanics", "interactive visualizations", "physics education"],
  authors: [{ name: "Anton Golles" }],
  openGraph: {
    title: "Koala Brain",
    description: "Explore Anton Golles’s computational physics notes from the University of Copenhagen through interactive simulations.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-[var(--surface-1)] focus:px-4 focus:py-2 focus:text-[var(--text-strong)] focus:shadow"
        >
          Skip to content
        </a>
        <WebVitalsReporter />
        <div className="flex min-h-screen flex-col">
          <Header />
          <main id="main" className="flex-1">
            {children}
          </main>
          <footer className="site-footer">
            <div className="page-shell flex flex-wrap items-center justify-between gap-4 py-6">
              <span>Koala Brain · Anton Golles</span>
              <a className="reading-link" href="https://github.com/tonton-golio/computational_physics">Source on GitHub ↗</a>
              <SuggestionBox />
            </div>
          </footer>
        </div>
        <Analytics />
        <SpeedInsights />
      </body>
    </html>
  );
}
