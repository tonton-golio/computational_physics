"use client";

import { useMemo } from 'react';
import { CanvasHeatmap } from '@/components/ui/canvas-heatmap';
import { SimulationPanel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export default function GridworldMDP({}: SimulationComponentProps) {
  const n = 6;
  const values = useMemo(() => {
    const goal = [5, 5];
    const grid: number[][] = [];
    for (let r = 0; r < n; r++) {
      const row: number[] = [];
      for (let c = 0; c < n; c++) {
        const d = Math.abs(goal[0] - r) + Math.abs(goal[1] - c);
        row.push(Math.exp(-0.45 * d));
      }
      grid.push(row);
    }
    return grid;
  }, []);

  const pathX = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 5];
  const pathY = [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 5];

  return (
    <SimulationPanel title="Gridworld value function" caption="Each move discounts the terminal payoff of 1 by exp(−0.45). The path takes ten horizontal or vertical moves.">
      <SimulationMain>
      <CanvasHeatmap
        data={[
          { z: values, x: [0,1,2,3,4,5], y: [0,1,2,3,4,5], showscale: true },
        ]}
        layout={{
          title: { text: 'Greedy path to the goal' },
          paths: [{ x: pathX, y: pathY, color: '#22d3ee' }],
          xaxis: { title: { text: 'column' }, range: [-0.5, 5.5] },
          yaxis: { title: { text: 'row' }, autorange: 'reversed', scaleanchor: 'x', range: [-0.5, 5.5] },
          height: 430,
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
