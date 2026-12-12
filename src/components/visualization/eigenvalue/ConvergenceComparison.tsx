"use client";

import { useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { COLORS } from '@/lib/chart-colors';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function ConvergenceComparison({}: SimulationComponentProps) {
  const { data, layout } = useMemo(() => {
    const iterations = 20;
    // Illustrate eₖ₊₁ = c eₖ and eₖ₊₁ = eₖ³ with a common starting error.
    const powerMethod = Array.from({ length: iterations }, (_, i) => 0.8 * Math.exp(-0.3 * i));
    const inverseIter = Array.from({ length: iterations }, (_, i) => 0.8 * Math.exp(-0.5 * i));
    const rayleigh = Array.from({ length: iterations }, (_, i) => 0.8 ** (3 ** i))
      .filter(error => error >= 1e-15);

    const x = Array.from({ length: iterations }, (_, i) => i);

    const data = [
      {
        x,
        y: powerMethod,
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        line: { color: COLORS.primary, width: 2 },
        marker: { size: 6 },
        name: 'Power Method (linear)',
      },
      {
        x,
        y: inverseIter,
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        line: { color: COLORS.secondary, width: 2 },
        marker: { size: 6 },
        name: 'Inverse Iteration (linear)',
      },
      {
        x: x.slice(0, rayleigh.length),
        y: rayleigh,
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        line: { color: COLORS.tertiary, width: 2 },
        marker: { size: 6 },
        name: 'Rayleigh Quotient (cubic)',
      },
    ];

    const layout = {
      xaxis: { title: { text: 'Iteration' } },
      yaxis: { title: { text: 'Error |\u03BB - \u03BB_true|' }, type: 'log' as const },
      title: { text: 'Eigenvalue Algorithm Convergence' },
    };

    return { data, layout };
  }, []);

  return (
    <SimulationPanel title="Eigenvalue Algorithm Convergence" caption="These model error sequences illustrate linear and cubic convergence. For a real symmetric matrix, Rayleigh quotient iteration can converge cubically near a simple eigenpair.">
      <SimulationMain>
        <CanvasChart data={data} layout={layout} style={{ width: '100%', height: 320 }} />
      </SimulationMain>
    </SimulationPanel>
  );
}
