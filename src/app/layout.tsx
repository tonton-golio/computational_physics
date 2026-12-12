import localFont from 'next/font/local';
import { InteriorOnly } from '@/components/layout/InteriorOnly';
import { Brand } from '@/components/layout/Brand';
import type { Metadata } from 'next';

import 'katex/dist/katex.min.css';
import './globals.css';
import { Header } from '@/components/layout/Header';

import { WebVitalsReporter } from '@/components/performance/WebVitalsReporter';
import { Analytics } from '@vercel/analytics/next';
import { SpeedInsights } from '@vercel/speed-insights/next';
import { SuggestionBox } from '@/components/layout/SuggestionBox';

const serif = localFont({
  src: [
    {
      path: './fonts/source-serif-4-latin-standard-normal.woff2',
      style: 'normal',
      weight: '200 900',
    },
    {
      path: './fonts/source-serif-4-latin-standard-italic.woff2',
      style: 'italic',
      weight: '200 900',
    },
  ],
  variable: '--source-serif',
  adjustFontFallback: 'Times New Roman',
  preload: false,
});

export const metadata: Metadata = {
  metadataBase: new URL('https://koalabrain.org'),
  title: { default: 'Computational Physics · Koala Brain', template: '%s · Koala Brain' },
  description: 'Explore computational physics through interactive simulations and lessons.',
  keywords: [
    'computational physics',
    'quantum optics',
    'continuum mechanics',
    'interactive visualizations',
    'physics education',
  ],
  authors: [{ name: 'Anton Golles' }],
  openGraph: {
    title: 'Koala Brain',
    description: 'Computational physics lessons and interactive simulations by Anton Golles.',
    type: 'website',
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={serif.variable} suppressHydrationWarning>
      <head>
        {/* Match the stored reading theme before the first paint. */}
        <script
          dangerouslySetInnerHTML={{
            __html: `
          try {
            const saved = localStorage.getItem('theme');
            document.documentElement.dataset.theme = saved === 'light' || saved === 'dark'
              ? saved : matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
          } catch {}
        `,
          }}
        />
      </head>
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
          <InteriorOnly>
            <footer className="site-footer">
              <div className="page-shell flex flex-wrap items-center justify-between gap-4 py-6">
                <div>
                  <Brand />
                  <p className="machine">Anton Golles · Copenhagen</p>
                </div>
                <a
                  className="reading-link"
                  href="https://github.com/tonton-golio/computational_physics"
                >
                  Source on GitHub ↗
                </a>
                <SuggestionBox />
              </div>
            </footer>
          </InteriorOnly>
        </div>
        <Analytics />
        <SpeedInsights />
      </body>
    </html>
  );
}
