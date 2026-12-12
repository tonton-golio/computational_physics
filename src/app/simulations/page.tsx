import { Suspense } from 'react';
import { Gallery } from './Gallery';

const description = "Interactive models of quantum optics, fluid flow, nonlinear dynamics and statistical inference.";
export const metadata = {
  title: "Simulations",
  description,
  openGraph: { title: "Simulations · Koala Brain", description, url: "/simulations" },
};

export default function SimulationsPage() {
  return (
    <div className="gallery-page">
      <div className="page-shell catalog-page">
        <p className="catalog-meta">Computational physics · Laboratory</p>
        <h1 className="page-title">Simulations</h1>
        <Suspense fallback={<p>Loading experiments…</p>}>
          <Gallery />
        </Suspense>
      </div>
    </div>
  );
}
