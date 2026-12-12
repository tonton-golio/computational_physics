"use client";

import { useState, useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationConfig, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

// log(tanh(J/T)) loses precision when tanh rounds to one at low T.
function correlationLength(J: number, T: number) {
  const q = Math.exp(-2 * J / T);
  return 1 / (Math.log1p(q) - Math.log1p(-q));
}

export default function TransferMatrixDemo({}: SimulationComponentProps) {
  const [J, setJ] = useState(1.0);
  const [currentT, setCurrentT] = useState(2.0);

  const tRange = useMemo(() => {
    const pts: number[] = [];
    for (let i = 2; i <= 200; i++) {
      pts.push(0.05 * i);
    }
    return pts;
  }, []);

  const lengths = useMemo(() => tRange.map(T => correlationLength(J, T)), [J, tRange]);
  const currentXi = correlationLength(J, currentT);

  return (
    <SimulationPanel title="Transfer Matrix Demo">
      <SimulationConfig>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <SimulationLabel>
              Coupling J: {J.toFixed(2)}
            </SimulationLabel>
            <Slider
              min={0.1}
              max={3}
              step={0.1}
              value={[J]}
              onValueChange={([v]) => setJ(v)}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>
              Temperature T: {currentT.toFixed(2)} ({'\u03BE'} = {currentXi.toPrecision(3)})
            </SimulationLabel>
            <Slider
              min={0.1}
              max={10}
              step={0.1}
              value={[currentT]}
              onValueChange={([v]) => setCurrentT(v)}
              className="w-full"
            />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
        data={[
          {
            x: tRange,
            y: lengths,
            type: 'scatter' as const,
            mode: 'lines' as const,
            line: { color: '#8b5cf6', width: 2 },
            name: '\u03BE(T)',
          },
          {
            x: [currentT, currentT],
            y: [Math.min(...lengths), Math.max(...lengths)],
            type: 'scatter' as const,
            mode: 'lines' as const,
            line: { color: '#ef4444', width: 1.5 },
            name: `T = ${currentT.toFixed(1)}`,
          },
        ]}
        layout={{
          title: { text: 'Correlation Length \u03BE(T) from Transfer Matrix', font: { size: 14 } },
          xaxis: { title: { text: 'Temperature T' } },
          yaxis: { title: { text: 'ξ (sites)' }, type: 'log' },
          showlegend: true,
          margin: { t: 40, r: 20, b: 50, l: 60 },
        }}
        style={{ width: '100%', height: 400 }}
      />

        <p className="text-sm text-[var(--text-soft)]">
          The correlation length {'\u03BE'} = -1/ln({'\u03BB'}{'\u208B'}/{'\u03BB'}{'\u208A'}) grows as T {'\u2192'} 0 but never diverges at finite T — there is no finite-temperature transition in this chain.
        </p>
      </SimulationMain>
    </SimulationPanel>
  );
}
