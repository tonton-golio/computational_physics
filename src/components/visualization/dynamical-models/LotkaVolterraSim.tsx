'use client';

import { useState, useMemo } from 'react';
import { orbitBounds, solveLotkaVolterra } from '@/domain/simulation/lotka-volterra';
import { runLotkaVolterraWorker } from '@/features/simulation/simulation-worker.client';
import { useSimulationResult } from '@/features/simulation/use-simulation-result';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  Slider,
  CanvasChart,
  type ChartTrace,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const controls = [
  ['alpha', 'Alpha (prey growth)', 0, 3, 0.01, 2],
  ['beta', 'Beta (predation)', 0, 0.5, 0.001, 3],
  ['gamma', 'Gamma (predator death)', 0, 3, 0.01, 2],
  ['delta', 'Delta (predator efficiency)', 0, 0.2, 0.001, 3],
  ['x0', 'Initial Prey', 1, 50, 0.1, 1],
  ['y0', 'Initial Predator', 1, 50, 0.1, 1],
] as const;

const growth = Array.from({ length: 30 }, (_, i) => (i + 1) / 10);

export default function LotkaVolterraSim({}: SimulationComponentProps) {
  const [params, setParams] = useState({
    alpha: 1,
    beta: 0.1,
    gamma: 1.5,
    delta: 0.075,
    x0: 10,
    y0: 5,
    dt: 0.01,
    steps: 2000,
  });
  const result = useSimulationResult(params, runLotkaVolterraWorker, solveLotkaVolterra);
  const { beta, gamma, delta, x0, y0 } = params;
  const ranges = useMemo(() => {
    if (!beta || !gamma || !delta) return null;
    const bounds = growth.map((alpha) => orbitBounds({ alpha, beta, gamma, delta, x0, y0 })!);
    return [
      { x: growth, y: bounds.map((b) => b.minX), line: { color: swatch.blue, dash: 'dot' } },
      {
        x: growth,
        y: bounds.map((b) => b.maxX),
        name: 'Prey',
        line: { color: swatch.blue },
        fill: 'tonexty',
        fillcolor: tint(swatch.blue, 0.1),
      },
      { x: growth, y: bounds.map((b) => b.minY), line: { color: swatch.red, dash: 'dot' } },
      {
        x: growth,
        y: bounds.map((b) => b.maxY),
        name: 'Predators',
        line: { color: swatch.red },
        fill: 'tonexty',
        fillcolor: tint(swatch.red, 0.1),
      },
    ] satisfies ChartTrace[];
  }, [beta, gamma, delta, x0, y0]);

  return (
    <SimulationPanel
      title="Lotka–Volterra predator–prey model"
      caption="Compare the timing of the population peaks with the path in the phase plane. At equilibrium the path reduces to a single point."
    >
      <SimulationConfig>
        {controls.map(([key, label, min, max, step, digits]) => (
          <div key={key}>
            <SimulationLabel>
              {label}: {params[key].toFixed(digits)}
            </SimulationLabel>
            <Slider
              aria-label={label}
              value={[params[key]]}
              min={min}
              max={max}
              step={step}
              onValueChange={([v]) => setParams((current) => ({ ...current, [key]: v }))}
            />
          </div>
        ))}
      </SimulationConfig>
      <SimulationMain>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4" aria-busy={!result}>
          <CanvasChart
            data={
              result
                ? [
                    {
                      x: result.t,
                      y: result.x,
                      mode: 'lines',
                      name: 'Prey',
                      line: { color: swatch.blue },
                    },
                    {
                      x: result.t,
                      y: result.y,
                      mode: 'lines',
                      name: 'Predators',
                      line: { color: swatch.red },
                    },
                  ]
                : []
            }
            layout={{
              title: 'Populations over time',
              xaxis: { title: 'Time' },
              yaxis: { title: 'Population' },
            }}
          />
          <CanvasChart
            data={
              result
                ? [
                    { x: result.x, y: result.y, mode: 'lines', line: { color: swatch.green } },
                    {
                      x: [x0],
                      y: [y0],
                      mode: 'markers',
                      name: 'Start',
                      marker: { size: 7, color: swatch.orange },
                    },
                  ]
                : []
            }
            layout={{
              title: 'Phase portrait',
              xaxis: { title: 'Prey' },
              yaxis: { title: 'Predators' },
            }}
          />
          {ranges ? (
            <CanvasChart
              data={ranges}
              layout={{
                title: 'Orbit ranges',
                xaxis: { title: 'Prey growth α' },
                yaxis: { title: 'Population' },
              }}
            />
          ) : (
            <p>
              Set β, γ and δ above zero to compare closed orbits at different prey growth rates.
            </p>
          )}
        </div>
      </SimulationMain>
      <SimulationNote>
        {result && result.t.length < params.steps && (
          <p>The trajectory stops where the populations exceed numerical range.</p>
        )}
        {ranges && (
          <p>
            Each band spans the minimum (dotted) to the maximum (solid) over a complete cycle. The
            last plot varies α while keeping the other controls fixed.
          </p>
        )}
      </SimulationNote>
    </SimulationPanel>
  );
}
