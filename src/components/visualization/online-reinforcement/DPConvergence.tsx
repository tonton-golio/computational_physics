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

export default function DPConvergence({}: SimulationComponentProps) {
  const [iters, setIters] = useState(40);
  const t = useMemo(() => Array.from({ length: iters }, (_, i) => i + 1), [iters]);
  const valueResidual = useMemo(() => t.map((k) => Math.exp(-k / 6)), [t]);
  const policyChanges = useMemo(() => t.map((k) => Math.max(0, 30 - k + (k % 6 === 0 ? 2 : 0))), [t]);

  return (
    <SimulationPanel title="Value Iteration / Policy Iteration Convergence" caption="These example sequences illustrate two stopping criteria for dynamic programming.">
      <SimulationConfig>
        <div>
          <SimulationLabel>Iterations: {iters}</SimulationLabel>
          <Slider value={[iters]} onValueChange={([v]) => setIters(v)} min={10} max={150} step={5} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x: t, y: valueResidual, type: 'scatter', mode: 'lines+markers', name: 'Value iteration Bellman residual', line: { color: swatch.green, width: 2 } },
          { x: t, y: policyChanges.map((v) => Math.log10(v + 1)), type: 'scatter', mode: 'lines+markers', name: 'log10(policy changes + 1)', line: { color: swatch.blue, width: 2 } },
        ]}
        layout={{
          title: { text: 'Contraction and policy stabilization (illustrative)' },
          xaxis: { title: { text: 'iteration' } },
          yaxis: { title: { text: 'residual / log policy updates' }, type: 'log' },
          height: 420,
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
