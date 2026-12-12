'use client';

import { matVecMul } from '@/domain/simulation/linear-algebra';
import { normalizedRing } from '@/domain/simulation/graph-learning';
import React, { useMemo, useState } from 'react';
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

export default function GraphMessagePassingDemo({}: SimulationComponentProps): React.ReactElement {
  const [n, setN] = useState(12);
  const [steps, setSteps] = useState(2);
  const [source, setSource] = useState(0);
  const series = useMemo(() => {
    const adj = normalizedRing(n, 1);
    let signal: number[] = Array.from({ length: n }, (_, i) => (i === source ? 1 : 0));
    for (let s = 0; s < steps; s++) signal = matVecMul(adj, signal);
    return signal;
  }, [n, steps, source]);

  return (
    <SimulationPanel title="Message Passing on a Ring Graph">
      <SimulationConfig>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <SimulationLabel>Nodes: {n}</SimulationLabel>
            <Slider
              min={6}
              max={24}
              step={1}
              value={[n]}
              onValueChange={([v]) => {
                setN(v);
                setSource((prev) => Math.min(prev, v - 1));
              }}
            />
          </div>
          <div>
            <SimulationLabel>Steps: {steps}</SimulationLabel>
            <Slider min={1} max={8} step={1} value={[steps]} onValueChange={([v]) => setSteps(v)} />
          </div>
          <div>
            <SimulationLabel>Source node: {source}</SimulationLabel>
            <Slider
              min={0}
              max={Math.max(0, n - 1)}
              step={1}
              value={[source]}
              onValueChange={([v]) => setSource(v)}
            />
          </div>
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={[
            {
              x: Array.from({ length: n }, (_, i) => i),
              y: series,
              type: 'bar',
              marker: { color: swatch.blue },
            },
          ]}
          layout={{
            xaxis: { title: { text: 'Node index' } },
            yaxis: { title: { text: 'Signal after aggregation' } },
            margin: { t: 20, r: 20, b: 45, l: 55 },
          }}
          style={{ width: '100%', height: 360 }}
        />
      </SimulationMain>
    </SimulationPanel>
  );
}
