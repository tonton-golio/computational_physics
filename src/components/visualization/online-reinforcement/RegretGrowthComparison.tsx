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

export default function RegretGrowthComparison({}: SimulationComponentProps) {
  const [horizon, setHorizon] = useState(1000);

  const t = useMemo(() => Array.from({ length: horizon }, (_, i) => i + 1), [horizon]);
  const sublinear = useMemo(() => t.map((x) => 2.5 * Math.sqrt(x)), [t]);
  const linear = useMemo(() => t.map((x) => 0.35 * x), [t]);
  const bestExpertGap = useMemo(() => t.map((x) => 0.18 * x + 9 * Math.sin(x / 80)), [t]);

  return (
    <SimulationPanel title="Regret Growth Over Time">
      <SimulationConfig>
        <div>
          <SimulationLabel>Horizon: {horizon}</SimulationLabel>
          <Slider value={[horizon]} onValueChange={([v]) => setHorizon(v)} min={200} max={3000} step={100} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x: t, y: sublinear, type: 'scatter', mode: 'lines', name: 'Sublinear regret O(sqrt(T))', line: { color: swatch.green, width: 3 } },
          { x: t, y: linear, type: 'scatter', mode: 'lines', name: 'Linear regret O(T)', line: { color: swatch.red, width: 2 } },
          { x: t, y: bestExpertGap, type: 'scatter', mode: 'lines', name: 'Learner vs best expert (example)', line: { color: swatch.blue, width: 2, dash: 'dot' } },
        ]}
        layout={{
          title: { text: 'No-regret behavior requires sublinear growth' },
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
