'use client';

import { useState, useMemo } from 'react';
import { populationChange, solveLotkaVolterra } from '@/domain/simulation/lotka-volterra';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationResults,
  SimulationNote,
  SimulationLabel,
  Slider,
  CanvasChart,
  type ChartTrace,
  swatch,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function PhasePlanePortrait({}: SimulationComponentProps) {
  const [alpha, setAlpha] = useState(1.0);
  const [beta, setBeta] = useState(0.1);
  const [gamma, setGamma] = useState(1.5);
  const [delta, setDelta] = useState(0.075);

  // Fixed point
  const fpX = gamma / delta;
  const fpY = alpha / beta;

  // Trajectories from several initial conditions
  const trajectories = useMemo(() => {
    const ics = [
      [fpX * 0.5, fpY * 0.5],
      [fpX * 1.5, fpY * 1.5],
      [fpX * 0.3, fpY * 1.8],
      [fpX * 2.0, fpY * 0.3],
    ];
    const colors = [swatch.blue, swatch.green, swatch.orange, swatch.purple];
    return ics.map(([x0, y0], idx) => {
      const { x, y } = solveLotkaVolterra({
        alpha,
        beta,
        gamma,
        delta,
        x0,
        y0,
        dt: 0.02,
        steps: 3001,
      });
      return { xs: x, ys: y, color: colors[idx] };
    });
  }, [alpha, beta, gamma, delta, fpX, fpY]);

  // Nullclines
  const bounds = useMemo(() => {
    // Leave room for complete orbits beyond the nominal field of view.
    const xMax = Math.max(fpX * 3, 10, ...trajectories.map((t) => 1.05 * Math.max(...t.xs)));
    const yMax = Math.max(fpY * 3, 10, ...trajectories.map((t) => 1.05 * Math.max(...t.ys)));
    return { xMax, yMax };
  }, [fpX, fpY, trajectories]);

  // Vector field as arrows (using short line segments)
  const vectorField = useMemo(() => {
    const { xMax, yMax } = bounds;
    const rates = { alpha, beta, gamma, delta };
    const nx = 16;
    const ny = 16;
    const arrowX: number[] = [];
    const arrowY: number[] = [];

    for (let i = 1; i <= nx; i++) {
      for (let j = 1; j <= ny; j++) {
        const x = (i / (nx + 1)) * xMax;
        const y = (j / (ny + 1)) * yMax;

        const [dx, dy] = populationChange(x, y, rates);
        const mag = Math.hypot(dx / xMax, dy / yMax);
        if (mag < 1e-10) continue;

        const normScale = 1 / (2 * nx * mag);

        const ex = x + dx * normScale;
        const ey = y + dy * normScale;

        arrowX.push(x, ex, NaN);
        arrowY.push(y, ey, NaN);
      }
    }

    return { arrowX, arrowY };
  }, [alpha, beta, gamma, delta, bounds]);

  const chartData = useMemo(() => {
    const traces: ChartTrace[] = [];

    // Vector field
    traces.push({
      x: vectorField.arrowX,
      y: vectorField.arrowY,
      type: 'scatter',
      mode: 'lines',
      line: { color: swatch.gray, width: 1 },
      showlegend: false,
    });

    // x-nullcline
    traces.push({
      x: [0, bounds.xMax],
      y: [fpY, fpY],
      type: 'scatter',
      mode: 'lines',
      line: { color: swatch.red, width: 2, dash: 'dash' },
      name: 'x-nullcline (y = \u03B1/\u03B2)',
    });

    // y-nullcline
    traces.push({
      x: [fpX, fpX],
      y: [0, bounds.yMax],
      type: 'scatter',
      mode: 'lines',
      line: { color: swatch.blue, width: 2, dash: 'dash' },
      name: 'y-nullcline (x = \u03B3/\u03B4)',
    });

    // Trajectories
    for (const traj of trajectories) {
      traces.push({
        x: traj.xs,
        y: traj.ys,
        type: 'scatter',
        mode: 'lines',
        line: { color: traj.color, width: 2 },
        showlegend: false,
      });
      // Start marker
      traces.push({
        x: [traj.xs[0]],
        y: [traj.ys[0]],
        type: 'scatter',
        mode: 'markers',
        marker: { color: traj.color, size: 7 },
        showlegend: false,
      });
    }

    // Fixed point
    traces.push({
      x: [fpX],
      y: [fpY],
      type: 'scatter',
      mode: 'markers',
      marker: { color: swatch.ink, size: 9, line: { width: 2, color: swatch.red } },
      name: 'Fixed point',
    });

    return traces;
  }, [vectorField, bounds, trajectories, fpX, fpY]);

  return (
    <SimulationPanel title="Phase Plane Portrait: Predator-Prey">
      <SimulationConfig>
        <div>
          <SimulationLabel>Prey growth &alpha;: {alpha.toFixed(2)}</SimulationLabel>
          <Slider
            value={[alpha]}
            onValueChange={([v]) => setAlpha(v)}
            min={0.1}
            max={3}
            step={0.05}
          />
        </div>
        <div>
          <SimulationLabel>Predation &beta;: {beta.toFixed(3)}</SimulationLabel>
          <Slider
            value={[beta]}
            onValueChange={([v]) => setBeta(v)}
            min={0.01}
            max={0.5}
            step={0.005}
          />
        </div>
        <div>
          <SimulationLabel>Predator death &gamma;: {gamma.toFixed(2)}</SimulationLabel>
          <Slider
            value={[gamma]}
            onValueChange={([v]) => setGamma(v)}
            min={0.1}
            max={3}
            step={0.05}
          />
        </div>
        <div>
          <SimulationLabel>Pred. efficiency &delta;: {delta.toFixed(3)}</SimulationLabel>
          <Slider
            value={[delta]}
            onValueChange={([v]) => setDelta(v)}
            min={0.01}
            max={0.3}
            step={0.005}
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
          data={chartData}
          layout={{
            height: 480,
            margin: { t: 20, b: 55, l: 55, r: 20 },
            xaxis: {
              title: { text: 'Prey (x)' },
              range: [0, bounds.xMax],
            },
            yaxis: {
              title: { text: 'Predator (y)' },
              range: [0, bounds.yMax],
            },
            showlegend: true,
          }}
          style={{ width: '100%' }}
        />
      </SimulationMain>

      <SimulationResults>
        <div className="text-sm text-[var(--text-muted)] font-mono">
          Fixed point: ({fpX.toFixed(1)}, {fpY.toFixed(1)})
        </div>
      </SimulationResults>

      <SimulationNote>
        <p className="font-medium text-[var(--text-strong)] mb-1">What to notice</p>
        <p>
          The horizontal dashed line marks zero prey growth and the vertical one marks zero predator
          growth. In the positive quadrant, nonstationary trajectories form closed orbits around
          their intersection.
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
