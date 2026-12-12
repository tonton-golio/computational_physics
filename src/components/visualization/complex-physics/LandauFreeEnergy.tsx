"use client";

import { useState, useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationConfig, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function computeLandau(t: number, a4: number) {
  const a2 = 1;
  const a6 = 1;
  const mRange: number[] = [];
  const F: number[] = [];
  const nPts = 400;

  for (let i = 0; i <= nPts; i++) {
    const m = -2 + (4 * i) / nPts;
    mRange.push(m);
    const m2 = m * m;
    const m4 = m2 * m2;
    const m6 = m4 * m2;
    F.push(a2 * t * m2 + a4 * m4 + a6 * m6);
  }

  // Find minima
  const minima: { m: number; f: number }[] = [];
  for (let i = 1; i < nPts; i++) {
    if (F[i] < F[i - 1] && F[i] < F[i + 1]) {
      minima.push({ m: mRange[i], f: F[i] });
    }
  }

  return { mRange, F, minima };
}

export default function LandauFreeEnergy({}: SimulationComponentProps) {
  const [t, setT] = useState(0.0);
  const [a4, setA4] = useState(1.0);

  const data = useMemo(() => computeLandau(t, a4), [t, a4]);

  // For F = t m² + a₄ m⁴ + m⁶, coexistence requires F(m) = F(0) and F′(m) = 0.
  const transition = a4 < 0 ? a4 ** 2 / 4 : 0;
  const atTransition = Math.abs(t - transition) < 1e-10;
  const traces: Array<{
    x: number[];
    y: number[];
    type: 'scatter';
    mode: 'lines' | 'markers';
    line?: { color: string; width: number };
    marker?: { color: string; size: number };
    name: string;
  }> = [
    {
      x: data.mRange,
      y: data.F,
      type: 'scatter',
      mode: 'lines',
      line: { color: '#8b5cf6', width: 2 },
      name: 'F(m)',
    },
  ];

  if (data.minima.length > 0) {
    traces.push({
      x: data.minima.map((p) => p.m),
      y: data.minima.map((p) => p.f),
      type: 'scatter',
      mode: 'markers',
      marker: { color: '#ef4444', size: 8 },
      name: 'Minima',
    });
  }

  return (
    <SimulationPanel title="Landau free energy" caption="F(m) = t m² + a₄ m⁴ + m⁶. The markers show local minima.">
      <SimulationConfig>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <SimulationLabel>
              Reduced temperature t: {t.toFixed(2)}
            </SimulationLabel>
            <Slider
              min={-1}
              max={1}
              step={0.02}
              value={[t]}
              onValueChange={([v]) => setT(v)}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>
              a{'\u2084'} coefficient: {a4.toFixed(2)}
            </SimulationLabel>
            <Slider
              min={-1}
              max={1}
              step={0.02}
              value={[a4]}
              onValueChange={([v]) => setA4(v)}
              className="w-full"
            />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
        data={traces}
        layout={{
          title: { text: 'Landau Free Energy F(m)', font: { size: 14 } },
          xaxis: { title: { text: 'Order parameter m' }, range: [-2, 2] },
          yaxis: { title: { text: 'F(m)' }, range: [-2, 4] },
          showlegend: true,
          margin: { t: 40, r: 20, b: 50, l: 60 },
        }}
        style={{ width: '100%', height: 400 }}
      />

        <p className="text-sm text-[var(--text-soft)]">
          {a4 < 0
            ? <>First-order transition at t = a₄²/4 = {Number(transition.toFixed(4))}. </>
            : a4 === 0 ? 'Tricritical point at t = 0. ' : 'Continuous transition at t = 0. '}
          {atTransition && a4 < 0
            ? 'Three minima have equal free energy.'
            : t < transition && !atTransition
              ? 'Two symmetric minima have the lowest free energy.'
              : 'The global minimum is at m = 0.'}
        </p>
      </SimulationMain>
    </SimulationPanel>
  );
}
