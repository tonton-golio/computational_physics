"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { setupCanvasDpi } from "@/lib/canvas-utils";

type Point = [number, number, number];

// Fixed-step RK4. Project the trajectory onto a plane tilted toward the y axis.
function orbit(rho: number) {
  function slope([x, y, z]: Point): Point {
    return [10 * (y - x), x * (rho - z) - y, x * y - (8 / 3) * z];
  }
  function advance(p: Point, v: Point, dt: number): Point {
    return [p[0] + dt * v[0], p[1] + dt * v[1], p[2] + dt * v[2]];
  }
  const dt = 0.01;
  let p: Point = [1, 1, 1];
  return Array.from({ length: 9500 }, () => {
    const a = slope(p);
    const b = slope(advance(p, a, dt / 2));
    const c = slope(advance(p, b, dt / 2));
    const d = slope(advance(p, c, dt));
    p = p.map((v, i) => v + (dt * (a[i] + 2 * b[i] + 2 * c[i] + d[i])) / 6) as Point;
    const [x, y, z] = p;
    return [0.6 * x + 0.8 * y, 0.8 * z + 0.6 * (0.8 * x - 0.6 * y)];
  }).slice(500);
}

export function LorenzPlate() {
  const ref = useRef<HTMLCanvasElement>(null);
  const elapsed = useRef(0);
  const [resetKey, setResetKey] = useState(0);
  const [rho, setRho] = useState(28);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setPlaying(!window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const points = orbit(rho);
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    const left = Math.min(...xs),
      right = Math.max(...xs);
    const top = Math.max(...ys),
      bottom = Math.min(...ys);
    let frame = 0;
    let visible = false;

    function render() {
      cancelAnimationFrame(frame);
      if (!canvas || !visible) return;
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h) return;
      const ctx = setupCanvasDpi(canvas, w, h);
      if (!ctx) return;
      const scale = 0.93 * Math.min(w / (right - left), h / (top - bottom));
      const path = points.map(([x, y]) => [
        w / 2 + scale * (x - (left + right) / 2),
        h / 2 - scale * (y - (top + bottom) / 2),
      ]);
      // Rasterize the long orbit once. Only the tracer moves between frames.
      const layer = document.createElement("canvas");
      const ink = setupCanvasDpi(layer, w, h);
      if (!ink) return;
      const style = getComputedStyle(canvas);
      // Registration crosses stay on the cached layer with the trajectory.
      ink.strokeStyle = style.getPropertyValue("--ash-dim");
      ink.lineWidth = 1;
      for (const x of [12, w - 12]) {
        for (const y of [12, h - 12]) {
          ink.beginPath();
          ink.moveTo(x - 5, y);
          ink.lineTo(x + 5, y);
          ink.moveTo(x, y - 5);
          ink.lineTo(x, y + 5);
          ink.stroke();
        }
      }
      ink.strokeStyle = style.getPropertyValue("--flare");
      ink.globalAlpha = 0.81;
      ink.lineWidth = w < 420 ? 0.7 : 1.05;
      for (let i = 0; i < path.length - 1; i += 60) {
        ink.beginPath();
        for (let j = i; j <= i + 60 && j < path.length; j++) ink.lineTo(path[j][0], path[j][1]);
        ink.stroke();
      }
      // A frame timestamp can precede setup. Start the clock on the first frame.
      let previous: number | undefined;
      function paint(now: number) {
        if (!ctx) return;
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(layer, 0, 0, w, h);
        if (playing && previous !== undefined) elapsed.current += Math.max(0, now - previous);
        previous = now;
        const index = 40 + (Math.floor(elapsed.current / 12) % (path.length - 40));
        ctx.save();
        ctx.beginPath();
        for (let i = index - 40; i <= index; i++) ctx.lineTo(path[i][0], path[i][1]);
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(path[index][0], path[index][1], 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = "#fff";
        ctx.fill();
        ctx.restore();
        if (playing) frame = requestAnimationFrame(paint);
      }
      frame = requestAnimationFrame(paint);
    }
    const size = new ResizeObserver(render);
    const view = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      render();
    });
    size.observe(canvas);
    view.observe(canvas);
    return () => {
      size.disconnect();
      view.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [rho, playing, resetKey]);

  return (
    <figure className="orbit">
      <figcaption>
        <span className="machine">Fig. 00</span>
        <Link href="/simulations?id=lorenz-attractor">Lorenz attractor ↗</Link>
        <span className="machine live" data-playing={playing}>{playing ? "Live" : "Paused"}</span>
      </figcaption>
      <canvas ref={ref} role="img" aria-label="Projected trajectory of the Lorenz system" />
      <div className="orbit-controls">
        <span className="fixed-params">σ = 10 · β = 8/3</span>
        <button
          type="button"
          onClick={() => setPlaying(!playing)}
          aria-label={playing ? "Pause trajectory" : "Play trajectory"}
        >
          {playing ? "Ⅱ" : "▶"}
        </button>
        <label htmlFor="rho">ρ = {rho}</label>
        <input
          id="rho"
          type="range"
          min="14"
          max="45"
          value={rho}
          onChange={(event) => setRho(Number(event.target.value))}
        />
        <button
          type="button"
          onClick={() => {
            elapsed.current = 0;
            setRho(28);
            setResetKey((key) => key + 1);
          }}
        >
          Reset
        </button>
      </div>
    </figure>
  );
}
