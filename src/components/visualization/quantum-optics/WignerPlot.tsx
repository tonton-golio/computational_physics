'use client';

import { useCanvasPlot } from '@/lib/use-canvas-plot';
import {
  SimulationCanvas,
  SimulationLegend,
  CanvasHeatmap,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import { getCanvasTheme, mixInk } from '@/lib/canvas-theme';

type Props = { x: number[]; y: number[]; z: number[][]; surface: boolean };

function WignerSurface({ x, y, z }: Omit<Props, 'surface'>) {
  const { containerRef, canvasRef } = useCanvasPlot((ctx, w, h) => {
    const theme = getCanvasTheme();
    // Both views use a neutral zero and the same signed endpoints.
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, w, h);
    // Orthographic projection. Paint strips from high p to low p so
    // foreground peaks obscure the surface behind them.
    // Fit displaced peaks as well as the four corners of the base plane.
    let low = -0.25,
      high = 0.25;
    for (let j = 0; j < y.length; j++) {
      for (let i = 0; i < x.length; i++) {
        const v =
          (0.09 * x[i]) / x[x.length - 1] -
          (0.16 * y[j]) / y[y.length - 1] -
          0.33 * Math.PI * z[j][i];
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
        ctx.fillStyle = mixInk(
          theme.bg,
          value < 0 ? theme.colors.red : theme.colors.blue,
          Math.sqrt(Math.abs(value))
        );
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
          ctx.strokeStyle = tint(theme.axis, 0.32);
          ctx.stroke();
        }
      }
    }
  });

  return (
    <div className="plot" ref={containerRef} style={{ height: 'min(90cqi, 500px)' }}>
      <SimulationCanvas
        ref={canvasRef}
        className="block h-full w-full"
        aria-label="Wigner surface over position and momentum"
      />
    </div>
  );
}

export function WignerPlot({ x, y, z, surface }: Props) {
  return (
    <div className="chart-stack">
      {surface ? (
        <WignerSurface x={x} y={y} z={z} />
      ) : (
        <CanvasHeatmap
          data={[{ x, y, z, colorscale: 'Signed', zmin: -1 / Math.PI, zmax: 1 / Math.PI }]}
          layout={{
            title: 'W(q, p)',
            xaxis: { title: 'q' },
            yaxis: { title: 'p', scaleanchor: 'x' },
            margin: { t: 34, r: 30, b: 45, l: 54 },
          }}
          style={{ width: '100%', height: 500 }}
        />
      )}
      <SimulationLegend
        items={[
          { color: swatch.blue, label: 'Positive W(q, p)' },
          { color: swatch.red, label: 'Negative W(q, p)' },
        ]}
      />
    </div>
  );
}
