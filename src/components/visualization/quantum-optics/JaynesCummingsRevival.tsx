"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationConfig, SimulationResults, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { CanvasChart, type ChartTrace, type ChartLayout } from '@/components/ui/canvas-chart';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Jaynes–Cummings Collapse & Revival
 *
 * Computes ⟨σz(t)⟩ for an atom initially in |e> interacting with
 * a coherent field |alpha> in the Jaynes–Cummings model.
 *
 * At resonance, ⟨σz(t)⟩ = sum_n P(n) cos(Omega_n * t)
 *
 * where P(n) = e^{-|α|²} |alpha|^{2n} / n! (Poisson)
 * and Omega_n = 2g * sqrt(n+1) (at resonance) or sqrt(Delta^2 + 4g^2(n+1)) (detuned)
 */
function factorial(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

export default function JaynesCummingsRevival({}: SimulationComponentProps) {
  const [meanN, setMeanN] = useState(15);
  const [coupling, setCoupling] = useState(1.0);
  const [detuning, setDetuning] = useState(0);

  const { times, sigmaZ, collapseTime, revivalTime } = useMemo(() => {
    const g = coupling;
    const Delta = detuning;
    const nbar = meanN;

    // Truncate Poisson sum at nbar + 5*sqrt(nbar)
    const nMax = Math.min(Math.ceil(nbar + 5 * Math.sqrt(nbar + 1) + 10), 150);

    // Poisson weights
    const P: number[] = [];
    for (let n = 0; n <= nMax; n++) {
      P.push(Math.exp(-nbar) * Math.pow(nbar, n) / factorial(n));
    }

    // Linearize Ωₙ near the mean. Poisson width √n̄ gives the 1/e
    // envelope time, while adjacent components rephase after 2π / Ω′.
    const spacing = 2 * g * g / Math.hypot(Delta, 2 * g * Math.sqrt(nbar + 1));
    const collapseTime = Math.SQRT2 / (spacing * Math.sqrt(nbar));
    const revivalTime = 2 * Math.PI / spacing;
    const tMax = 2.2 * revivalTime;
    const modes = P.map((weight, n) => {
      const omega = Math.hypot(Delta, 2 * g * Math.sqrt(n + 1));
      const dc = (Delta / omega) ** 2;
      return { omega, offset: weight * dc, amplitude: weight * (1 - dc) };
    });
    // Sample the fastest retained oscillation even far from resonance.
    const nPoints = Math.max(1000, Math.ceil(8 * tMax * modes[nMax].omega / (2 * Math.PI)));
    const dt = tMax / nPoints;

    const times: number[] = [];
    const sigmaZ: number[] = [];

    for (let i = 0; i <= nPoints; i++) {
      const t = i * dt;
      times.push(g * t);

      let sz = 0;
      for (let n = 0; n <= nMax; n++) {
        const { omega, offset, amplitude } = modes[n];
        sz += offset + amplitude * Math.cos(omega * t);
      }
      sigmaZ.push(sz);
    }

    return { times, sigmaZ, collapseTime, revivalTime };
  }, [meanN, coupling, detuning]);

  const trace: ChartTrace = {
    x: times,
    y: sigmaZ,
    type: 'scatter',
    mode: 'lines',
    line: { color: 'var(--accent)', width: 1.5 },
    name: '⟨σz(t)⟩',
  };

  const layout: ChartLayout = {
    title: { text: 'Jaynes–Cummings: Collapse & Revival' },
    xaxis: { title: { text: 'gt (dimensionless time)' } },
    yaxis: { title: { text: '⟨σz⟩' }, range: [-1.1, 1.1] },
    height: 400,
    margin: { t: 35, r: 15, b: 45, l: 50 },
    showlegend: false,
  };

  return (
    <SimulationPanel title="Jaynes–Cummings Collapse & Revival" caption="The atom starts excited. The time estimates use the local spacing of Rabi frequencies and are most accurate for large mean photon numbers.">
      <SimulationConfig>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <SimulationLabel>Mean photon number |α|²: {meanN}</SimulationLabel>
            <Slider
              value={[meanN]}
              onValueChange={(v) => setMeanN(Math.round(v[0]))}
              min={1}
              max={50}
              step={1}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>Coupling g (rad/s): {coupling.toFixed(2)}</SimulationLabel>
            <Slider
              value={[coupling]}
              onValueChange={(v) => setCoupling(v[0])}
              min={0.1}
              max={3}
              step={0.05}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>Detuning Δ (rad/s): {detuning.toFixed(1)}</SimulationLabel>
            <Slider
              value={[detuning]}
              onValueChange={(v) => setDetuning(v[0])}
              min={0}
              max={5}
              step={0.1}
              className="w-full"
            />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
          data={[trace]}
          layout={layout}
          style={{ width: '100%', height: '400px' }}
        />
      </SimulationMain>

      <SimulationResults>
        {/* Timescale readout */}
        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)]/50 p-2.5 text-center">
            <div className="text-xs text-[var(--text-muted)]">1/e collapse · gt ≈</div>
            <div className="text-base font-mono font-semibold text-[var(--text-strong)]">
              {isFinite(collapseTime) ? (collapseTime * coupling).toFixed(2) : '-'}
            </div>
          </div>
          <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)]/50 p-2.5 text-center">
            <div className="text-xs text-[var(--text-muted)]">First revival · gt ≈</div>
            <div className="text-base font-mono font-semibold text-[var(--text-strong)]">
              {isFinite(revivalTime) ? (revivalTime * coupling).toFixed(1) : '-'}
            </div>
          </div>
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
