"use client";

import { useMemo, useState } from 'react';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function BanditRegretComparison({}: SimulationComponentProps) {
  const [horizon, setHorizon] = useState(1000);
  const t = useMemo(() => Array.from({ length: horizon }, (_, i) => i + 1), [horizon]);
  const ucb = useMemo(() => t.map((x) => 0.8 * Math.sqrt(x * Math.log(x + 1))), [t]);
  const exp3 = useMemo(() => t.map((x) => 1.2 * Math.sqrt(4 * x * Math.log(4))), [t]);
  const epsGreedy = useMemo(() => t.map((x) => 0.06 * x + 8 * Math.sqrt(x)), [t]);
  const random = useMemo(() => t.map((x) => 0.22 * x), [t]);

  return (
    <SimulationPanel title="Bandit Regret Comparison">
      <SimulationConfig>
        <div>
          <SimulationLabel>Horizon: {horizon}</SimulationLabel>
          <Slider value={[horizon]} onValueChange={([v]) => setHorizon(v)} min={200} max={3000} step={100} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x: t, y: ucb, type: 'scatter', mode: 'lines', name: 'UCB1 (stochastic)', line: { color: swatch.green, width: 3 } },
          { x: t, y: exp3, type: 'scatter', mode: 'lines', name: 'EXP3 (adversarial)', line: { color: swatch.blue, width: 2 } },
          { x: t, y: epsGreedy, type: 'scatter', mode: 'lines', name: 'epsilon-greedy', line: { color: swatch.amber, width: 2 } },
          { x: t, y: random, type: 'scatter', mode: 'lines', name: 'random', line: { color: swatch.red, width: 2, dash: 'dot' } },
        ]}
        layout={{
          title: { text: 'Typical cumulative regret scaling (illustrative)' },
          xaxis: { title: { text: 'round t' } },
          yaxis: { title: { text: 'cumulative regret' } },
          height: 420,
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
