"use client";

import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationLabel, SimulationConfig } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export default function AverageRewardVsDiscounted({}: SimulationComponentProps) {
  const [horizon, setHorizon] = useState(800);
  const x = useMemo(() => Array.from({ length: horizon }, (_, i) => i + 1), [horizon]);
  // The same continuing reward stream, with a delayed improvement.
  const { discounted, averageReward } = useMemo(() => {
    let sum = 0, weighted = 0, weights = 0;
    const discounted: number[] = [];
    const averageReward: number[] = [];
    for (const t of x) {
      const reward = t <= 100 ? 0 : 1;
      const weight = 0.99 ** (t - 1);
      weights += weight;
      weighted += weight * reward;
      sum += reward;
      discounted.push(weighted / weights);
      averageReward.push(sum / t);
    }
    return { discounted, averageReward };
  }, [x]);

  return (
    <SimulationPanel title="Average and discounted rewards" caption="The first 100 steps pay zero. Every later step pays one. Each curve divides the weighted reward sum by the sum of its weights.">
      <SimulationConfig>
        <div>
          <SimulationLabel>Horizon: {horizon}</SimulationLabel>
          <Slider value={[horizon]} onValueChange={([v]) => setHorizon(v)} min={200} max={3000} step={100} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x, y: discounted, type: 'scatter', mode: 'lines', name: 'Discounted mean (γ = 0.99)', line: { color: '#60a5fa', width: 2 } },
          { x, y: averageReward, type: 'scatter', mode: 'lines', name: 'Running mean', line: { color: '#4ade80', width: 2 } },
        ]}
        layout={{
          title: { text: 'Continuing-task metrics emphasize different objectives' },
          xaxis: { title: { text: 'time step' } },
          yaxis: { title: { text: 'Mean reward' } },
          height: 420,
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
