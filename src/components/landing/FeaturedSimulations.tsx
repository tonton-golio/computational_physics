"use client";

import { useState } from "react";
import Link from "next/link";
import { SimulationHost } from "@/features/simulation/SimulationHost";

const experiments = [
  { id: "percolation", title: "Percolation", lesson: "Percolation", href: "/topics/complex-physics/percolation" },
  { id: "mandelbrot-fractal", title: "Mandelbrot", lesson: "Fractals", href: "/topics/complex-physics/fractals" },
  { id: "wigner-cat-state", title: "Cat state", lesson: "Cavity QED", href: "/topics/quantum-optics/cavity-qed" },
];

export function FeaturedSimulations() {
  const [active, setActive] = useState(experiments[0]);
  return (
    <section className="experiment-section" aria-labelledby="experiments-title">
      <div className="section-bar">
        <h2 id="experiments-title">Featured experiments</h2>
        <div className="switch-group" role="group" aria-label="Choose experiment">
          {experiments.map((item) => (
            <button type="button" key={item.id} aria-pressed={item === active} onClick={() => setActive(item)}>
              {item.title}
            </button>
          ))}
        </div>
      </div>
      <SimulationHost key={active.id} id={active.id} />
      <Link className="reading-link" href={active.href}>
        Read {active.lesson} <span aria-hidden="true">→</span>
      </Link>
    </section>
  );
}
