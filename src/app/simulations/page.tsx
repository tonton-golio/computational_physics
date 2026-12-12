import { Suspense } from "react";
import { Gallery } from "./Gallery";

export const metadata = {
  title: "Simulations",
  description: "Run interactive models from Anton Golles’s computational physics notes.",
};

export default function SimulationsPage() {
  return (
    <div className="page-shell catalog-page">
      <h1 className="page-title">Simulations</h1>
      <Suspense fallback={<p>Loading experiments…</p>}>
        <Gallery />
      </Suspense>
    </div>
  );
}
