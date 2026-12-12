"use client";

import { useEffect, useRef } from "react";
import { CanvasHeatmap } from "@/components/ui/canvas-heatmap";
import { setupCanvasDpi } from "@/lib/canvas-utils";

type Props = { x: number[]; y: number[]; z: number[][]; surface: boolean };

export function WignerPlot({ x, y, z, surface }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !surface) return;
    const draw = () => {
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h) return;
      const ctx = setupCanvasDpi(canvas, w, h);
      if (!ctx) return;
      // Orthographic projection. Paint strips from high p to low p so
      // foreground peaks obscure the surface behind them.
      // Fit displaced peaks as well as the four corners of the base plane.
      let low = -0.25,
        high = 0.25;
      for (let j = 0; j < y.length; j++) {
        for (let i = 0; i < x.length; i++) {
          const v = (0.09 * x[i]) / x[x.length - 1] - (0.16 * y[j]) / y[y.length - 1] - 0.33 * Math.PI * z[j][i];
          low = Math.min(low, v);
          high = Math.max(high, v);
        }
      }
      const size = Math.min(w * 0.9, (h * 0.9) / (high - low));
      const project = (i: number, j: number): [number, number] => {
        const q = x[i] / x[x.length - 1],
          p = y[j] / y[y.length - 1];
        return [
          w / 2 + size * (0.32 * q + 0.18 * p),
          h / 2 + size * (-(high + low) / 2 + 0.09 * q - 0.16 * p - 0.33 * Math.PI * z[j][i]),
        ];
      };
      for (let j = y.length - 1; j > 0; j--) {
        for (let i = 0; i < x.length - 1; i++) {
          const value = Math.PI * z[j][i];
          ctx.fillStyle = `hsl(${value < 0 ? 14 : 175} 78% ${18 + 52 * Math.sqrt(Math.abs(value))}%)`;
          ctx.beginPath();
          ctx.moveTo(...project(i, j));
          ctx.lineTo(...project(i + 1, j));
          ctx.lineTo(...project(i + 1, j - 1));
          ctx.lineTo(...project(i, j - 1));
          ctx.closePath();
          ctx.fill();
          ctx.lineWidth = 0.75;
          ctx.strokeStyle = ctx.fillStyle;
          ctx.stroke();
          if (j % 5 === 0 || i % 5 === 0) {
            ctx.beginPath();
            ctx.moveTo(...project(i, j));
            ctx.lineTo(...(j % 5 === 0 ? project(i + 1, j) : project(i, j - 1)));
            ctx.strokeStyle = "#eefff94a";
            ctx.stroke();
          }
        }
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [x, y, z, surface]);

  if (surface)
    return (
      <figure className="w-full rounded-lg bg-[#081f24] text-center text-sm text-white">
        <canvas
          ref={ref}
          className="block h-full w-full"
          style={{ height: "min(72cqi, 480px)" }}
          role="img"
          aria-label="Wigner surface over position and momentum"
        />
        <figcaption className="pb-4">W(q, p) · Teal peaks are positive. Orange troughs are negative.</figcaption>
      </figure>
    );

  return (
    <CanvasHeatmap
      data={[{ x, y, z, colorscale: "RdBu", zmin: -1 / Math.PI, zmax: 1 / Math.PI }]}
      layout={{
        title: "W(q, p)",
        xaxis: { title: "q" },
        yaxis: { title: "p", scaleanchor: "x" },
        margin: { t: 34, r: 30, b: 45, l: 54 },
      }}
      style={{ width: "100%", height: 500 }}
    />
  );
}
