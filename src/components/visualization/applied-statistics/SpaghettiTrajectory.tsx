"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function SpaghettiTrajectory({}: SimulationComponentProps) {
  const [nTrajectories, setNTrajectories] = useState(20);
  const [drift, setDrift] = useState(0.5);

  const { tVals, trajectories, meanTraj, upperBand, lowerBand } = useMemo(() => {
    const nSteps = 50;
    const dt = 1;
    const ts: number[] = [];
    for (let i = 0; i <= nSteps; i++) ts.push(i * dt);

    const trajs: number[][] = [];
    for (let t = 0; t < nTrajectories; t++) {
      const path: number[] = [0];
      for (let i = 1; i <= nSteps; i++) {
        const noise = Math.sin((t + 1) * 1.37 * i + t * 7.13) * 2;
        path.push(path[i - 1] + drift * dt + noise * Math.sqrt(dt));
      }
      trajs.push(path);
    }

    const mean: number[] = [];
    const upper: number[] = [];
    const lower: number[] = [];
    for (let i = 0; i <= nSteps; i++) {
      const vals = trajs.map((tr) => tr[i]);
      const m = vals.reduce((a, b) => a + b, 0) / vals.length;
      const std = Math.sqrt(vals.reduce((a, v) => a + (v - m) ** 2, 0) / vals.length);
      mean.push(m);
      upper.push(m + 2 * std);
      lower.push(m - 2 * std);
    }

    return { tVals: ts, trajectories: trajs, meanTraj: mean, upperBand: upper, lowerBand: lower };
  }, [nTrajectories, drift]);

  const pathTraces: any[] = trajectories.map((tr, i) => ({
    x: tVals, y: tr, type: 'scatter', mode: 'lines',
    line: { color: swatch.blue, width: 0.8 },
    opacity: 0.3,
    showlegend: i === 0,
    name: i === 0 ? 'Individual paths' : undefined,
  }));

  return (
    <SimulationPanel title="Spaghetti Plot: Random Trajectories">
      <SimulationConfig>
        <div className="grid grid-cols-2 gap-6">
          <div>
            <SimulationLabel>Trajectories: {nTrajectories}</SimulationLabel>
            <Slider value={[nTrajectories]} onValueChange={([v]) => setNTrajectories(v)} min={5} max={50} step={1} />
          </div>
          <div>
            <SimulationLabel>Drift: {drift.toFixed(2)}</SimulationLabel>
            <Slider value={[drift]} onValueChange={([v]) => setDrift(v)} min={-1} max={2} step={0.05} />
          </div>
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x: tVals, y: upperBand, type: 'scatter', mode: 'lines', line: { color: swatch.red, width: 0 }, showlegend: false },
          { x: tVals, y: lowerBand, type: 'scatter', mode: 'lines', line: { color: swatch.red, width: 0 }, fill: 'tonexty', fillcolor: tint(swatch.red, 0.12), name: 'Mean ± 2 SD' },
          ...pathTraces,
          { x: tVals, y: meanTraj, type: 'scatter', mode: 'lines', line: { color: swatch.red, width: 3 }, name: 'Mean trajectory' },
        ]}
        layout={{
          height: 420,
          xaxis: { title: { text: 'Time step' } },
          yaxis: { title: { text: 'Value' } },
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
