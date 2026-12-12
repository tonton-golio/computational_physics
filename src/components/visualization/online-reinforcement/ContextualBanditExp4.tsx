"use client";

import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationLabel, SimulationConfig } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export default function ContextualBanditExp4({}: SimulationComponentProps) {
  const [rounds, setRounds] = useState(400);
  const contexts = useMemo(() => Array.from({ length: rounds }, (_, t) => (Math.sin(t / 18) > 0 ? 1 : 0)), [rounds]);
  const { cumExp4, cumOracle, regret } = useMemo(() => {
    // Experts always choose 0, always choose 1, match the context or invert it.
    const weights = [1, 1, 1, 1];
    const eta = Math.sqrt(Math.log(weights.length) / (2 * rounds));
    const gamma = Math.min(0.5, 2 * eta);
    let reward = 0;
    const cumExp4 = contexts.map((context, t) => {
      const advice = [0, 1, context, 1 - context];
      const sum = weights.reduce((s, w) => s + w, 0);
      const vote = weights.reduce((s, w, i) => s + w * advice[i], 0) / sum;
      const p1 = (1 - gamma) * vote + gamma / 2;
      const pseudo = Math.sin((t + 1) * 91.177) * 43758.5453;
      const action = pseudo - Math.floor(pseudo) < p1 ? 1 : 0;
      const loss = Number(action !== context);
      const estimate = loss / (action ? p1 : 1 - p1);
      advice.forEach((a, i) => {
        if (a === action) weights[i] *= Math.exp(-eta * estimate);
      });
      reward += 1 - loss;
      return reward;
    });
    const cumOracle = contexts.map((_, i) => i + 1);
    return { cumExp4, cumOracle, regret: cumOracle.map((v, i) => v - cumExp4[i]) };
  }, [contexts, rounds]);
  const x = Array.from({ length: rounds }, (_, i) => i + 1);

  return (
    <SimulationPanel title="Contextual Bandit (EXP4)">
      <SimulationConfig>
        <div>
          <SimulationLabel>Rounds: {rounds}</SimulationLabel>
          <Slider value={[rounds]} onValueChange={([v]) => setRounds(v)} min={100} max={1000} step={25} />
        </div>
      </SimulationConfig>
      <SimulationMain>
      <CanvasChart
        data={[
          { x, y: cumExp4, type: 'scatter', mode: 'lines', name: 'Learner cumulative reward', line: { color: '#60a5fa', width: 2 } },
          { x, y: cumOracle, type: 'scatter', mode: 'lines', name: 'Best contextual policy', line: { color: '#4ade80', width: 2 } },
          { x, y: regret, type: 'scatter', mode: 'lines', name: 'Regret', line: { color: '#f87171', width: 2, dash: 'dot' } },
        ]}
        layout={{
          title: { text: 'Four policies, two actions' },
          xaxis: { title: { text: 'round' } },
          yaxis: { title: { text: 'reward or regret' } },
          height: 420,
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
