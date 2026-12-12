"use client";

import { useMemo, useState } from 'react';
import { chainMagnetization } from '@/domain/simulation/ising-chain';
import { mulberry32 } from '@/lib/math';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  SimulationButton,
  Slider,
  CanvasChart,
  swatch,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function runMonteCarlo1D(size: number, beta: number, nsteps: number, runSeed: number): number[] {
  const rand = mulberry32((size * 1009 + Math.floor(beta * 1000) * 9176 + runSeed * 131) >>> 0);
  const spins = Array.from({ length: size }, () => (rand() > 0.5 ? 1 : -1));
  const magnetization: number[] = [];
  let m = spins.reduce((s, v) => s + v, 0);
  for (let step = 0; step < nsteps; step++) {
    const i = Math.floor(rand() * size);
    const left = spins[(i - 1 + size) % size];
    const right = spins[(i + 1) % size];
    const dE = 2 * spins[i] * (left + right);
    if (dE <= 0 || rand() < Math.exp(-beta * dE)) {
      spins[i] *= -1;
      m += 2 * spins[i];
    }
    magnetization.push(Math.abs(m / size));
  }
  return magnetization;
}

export default function PhaseTransitionIsing1D({}: SimulationComponentProps) {
  const [size, setSize] = useState(60);
  const [beta, setBeta] = useState(1.2);
  const [nsteps, setNsteps] = useState(3000);
  const [rerun, setRerun] = useState(0);

  const mcSeries = useMemo(() => runMonteCarlo1D(size, beta, nsteps, rerun), [size, beta, nsteps, rerun]);

  const betaSweep = useMemo(() => {
    const betas: number[] = [];
    const mExact: number[] = [];
    for (let b = 0.1; b <= 3.0; b += 0.05) {
      betas.push(Number(b.toFixed(2)));
      mExact.push(chainMagnetization(b, 0.1));
    }
    return { betas, mExact };
  }, []);

  return (
    <SimulationPanel title="Domains in the 1D Ising chain">
      <SimulationSettings>
        <SimulationButton variant="primary" onClick={() => setRerun(v => v + 1)}>
          Re-run
        </SimulationButton>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Size: {size}</SimulationLabel>
          <Slider value={[size]} onValueChange={([v]) => setSize(v)} min={20} max={200} step={10} />
        </div>
        <div>
          <SimulationLabel>Beta (1/T): {beta.toFixed(2)}</SimulationLabel>
          <Slider value={[beta]} onValueChange={([v]) => setBeta(v)} min={0.1} max={3} step={0.05} />
        </div>
        <div>
          <SimulationLabel>Steps: {nsteps}</SimulationLabel>
          <Slider value={[nsteps]} onValueChange={([v]) => setNsteps(v)} min={500} max={12000} step={500} />
        </div>
      </SimulationConfig>

      <SimulationMain>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <CanvasChart
          data={[
            { y: mcSeries, type: 'scatter', mode: 'lines', line: { color: swatch.amber, width: 1.5 }, name: '|m| Monte Carlo' },
          ]}
          layout={{
            title: { text: 'Finite chain · h = 0', font: { size: 13 } },
            xaxis: { title: { text: 'Step' } },
            yaxis: { title: { text: '|m|' } },
            showlegend: false,
            margin: { t: 40, r: 20, b: 50, l: 60 },
          }}
          style={{ width: '100%', height: 320 }}
        />
        <CanvasChart
          data={[
            { x: betaSweep.betas, y: betaSweep.mExact, type: 'scatter', mode: 'lines', line: { color: swatch.blue, width: 2 }, name: 'Transfer matrix (h=0.1)' },
          ]}
          layout={{
            title: { text: 'Infinite chain · h = 0.1', font: { size: 13 } },
            xaxis: { title: { text: 'Beta (1/T)' } },
            yaxis: { title: { text: '|m|' } },
            showlegend: false,
            margin: { t: 40, r: 20, b: 50, l: 60 },
          }}
          style={{ width: '100%', height: 320 }}
        />
        </div>
      </SimulationMain>
    </SimulationPanel>
  );
}
