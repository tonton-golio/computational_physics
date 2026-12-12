"use client";

import { useState, useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { COLORS } from '@/lib/chart-colors';
import type { SimulationComponentProps } from '@/shared/types/simulation';
import type { Matrix2x2 } from './eigen-utils';

export default function GershgorinCircles({}: SimulationComponentProps) {
  const [matrix] = useState<Matrix2x2>([[2, 1], [1, 3]]);

  const { data, layout } = useMemo(() => {
    const n = matrix.length;
    const centers: number[] = [];
    const radii: number[] = [];

    for (let i = 0; i < n; i++) {
      centers.push(matrix[i][i]);
      let r = 0;
      for (let j = 0; j < n; j++) {
        if (i !== j) r += Math.abs(matrix[i][j]);
      }
      radii.push(r);
    }

    // Compute the exact eigenvalues of the 2x2 matrix in closed form
    const a = matrix[0][0], b = matrix[0][1], c = matrix[1][0], dd = matrix[1][1];
    const disc = Math.sqrt((a - dd) ** 2 + 4 * b * c);
    const eigenvalues = [(a + dd + disc) / 2, (a + dd - disc) / 2];

    // Create circle traces
    const data: Array<{
      x: number[];
      y: number[];
      type: 'scatter';
      mode: 'lines' | 'markers';
      fill?: string;
      fillcolor?: string;
      line?: { color: string; width: number };
      marker?: { size: number; color: string; symbol: string; line?: { width: number } };
      name: string;
    }> = [];
    const colors = [COLORS.primary, COLORS.secondary, COLORS.tertiary];

    for (let i = 0; i < n; i++) {
      // Draw circle
      const theta = Array.from({ length: 100 }, (_, k) => (2 * Math.PI * k) / 99);
      const circleX = theta.map(t => centers[i] + radii[i] * Math.cos(t));
      const circleY = theta.map(t => radii[i] * Math.sin(t));

      data.push({
        x: circleX,
        y: circleY,
        type: 'scatter' as const,
        mode: 'lines' as const,
        fill: 'toself',
        fillcolor: `${colors[i]}20`,
        line: { color: colors[i], width: 2 },
        name: `Disc ${i + 1}: center=${centers[i].toFixed(1)}, r=${radii[i].toFixed(1)}`,
      });
    }

    // Plot actual eigenvalues
    data.push({
      x: eigenvalues,
      y: eigenvalues.map(() => 0),
      type: 'scatter' as const,
      mode: 'markers' as const,
      marker: { size: 12, color: COLORS.warning, symbol: 'x', line: { width: 3 } },
      name: 'Eigenvalues',
    });

    const layout = {
      xaxis: { title: { text: 'Real axis' }, range: [-2, 8] },
      yaxis: { title: { text: 'Imaginary axis' }, range: [-2, 2], scaleanchor: 'x' },
      title: { text: 'Gershgorin Circles' },
    };

    return { data, layout };
  }, [matrix]);

  return (
    <SimulationPanel title="Gershgorin Circles" caption="Every eigenvalue lies in at least one disc. Each disc is centered on a diagonal entry. Its radius is the sum of the absolute values of the other entries in that row.">
      <SimulationMain>
        <CanvasChart data={data} layout={layout} style={{ width: '100%', height: 320 }} />
      </SimulationMain>
    </SimulationPanel>
  );
}
