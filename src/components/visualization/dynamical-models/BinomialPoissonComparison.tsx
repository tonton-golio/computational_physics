"use client";

import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationConfig, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function logFactorial(n: number): number {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
}

export default function BinomialPoissonComparison({}: SimulationComponentProps) {
  const [n, setN] = useState(40);
  const [mean, setMean] = useState(6);

  const { ks, binom, poisson } = useMemo(() => {
    const p = mean / n;
    const maxK = Math.max(20, Math.ceil(mean * 2.8));
    const ks = Array.from({ length: maxK + 1 }, (_, i) => i);
    const binom = ks.map((k) =>
      p === 1 ? Number(k === n) : k > n
        ? 0
        : Math.exp(logFactorial(n) - logFactorial(k) - logFactorial(n - k) + k * Math.log(p) + (n - k) * Math.log(1 - p))
    );
    const poisson = ks.map((k) => Math.exp(k * Math.log(mean) - mean - logFactorial(k)));
    return { ks, binom, poisson };
  }, [n, mean]);

  return (
    <SimulationPanel title="Binomial vs Poisson Limit" caption="Compare exact Binomial(n, p) with Poisson(lambda) where lambda = n p.">
      <SimulationConfig>
        <div>
          <SimulationLabel>n (trials): {n}</SimulationLabel>
          <Slider value={[n]} onValueChange={([v]) => { setN(v); setMean(m => Math.min(m, v)); }} min={10} max={200} step={5} />
        </div>
        <div>
          <SimulationLabel>λ = np: {mean.toFixed(1)}</SimulationLabel>
          <Slider value={[mean]} onValueChange={([v]) => setMean(v)} min={1} max={Math.min(20, n)} step={0.5} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          {
            x: ks,
            y: binom,
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#3b82f6', width: 2 },
            marker: { size: 5 },
            name: 'Binomial',
          },
          {
            x: ks,
            y: poisson,
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#ec4899', width: 2, dash: 'dot' },
            marker: { size: 5 },
            name: 'Poisson approximation',
          },
        ]}
        layout={{
          title: { text: 'Distribution comparison' },
          margin: { t: 40, r: 20, b: 40, l: 50 },
          xaxis: { title: { text: 'k events' } },
          yaxis: { title: { text: 'Probability' } },
          height: 430,
        }}
        style={{ width: '100%', height: 430 }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
