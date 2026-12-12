"use client";

import { useState } from "react";
import Link from "next/link";
import { SimulationHost } from "@/features/simulation/SimulationHost";

const experiments = [
  { id: "weighted-mean", title: "Weighted mean", lesson: "Introduction and General Concepts", href: "/topics/applied-statistics/introduction-concepts" },
  { id: "mandelbrot-fractal", title: "Mandelbrot set", lesson: "Fractals", href: "/topics/complex-physics/fractals" },
  { id: "sandpile-model", title: "Sandpile", lesson: "Self-Organized Criticality", href: "/topics/complex-physics/selfOrganizedCriticality" },
];

export function FeaturedSimulations() {
  const [active, setActive] = useState(experiments[0]);
  return (
    <section className="experiment-section" aria-labelledby="experiments-title">
      <div className="section-bar">
        <h2 id="experiments-title">Featured experiments</h2>
        <div className="switch-group" role="group" aria-label="Choose experiment">
          {experiments.map(item => (
            <button type="button" key={item.id} aria-pressed={item === active} onClick={() => setActive(item)}>{item.title}</button>
          ))}
        </div>
      </div>
      <SimulationHost key={active.id} id={active.id} />
      <Link className="reading-link" href={active.href}>Read the lesson · {active.lesson} <span aria-hidden="true">→</span></Link>
    </section>
  );
}
