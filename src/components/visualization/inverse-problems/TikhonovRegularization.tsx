"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationNote,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  Slider,
  CanvasChart,
  CanvasHeatmap,
  swatch,
} from '@/components/ui/simulation-standard';
import { matVecMul } from '@/domain/simulation/linear-algebra';
import { prepareTikhonov } from '@/domain/simulation/regularization';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const G_CONST = 6.674e-11;

/**
 * Compute the G matrix for gravity gradient inversion.
 * G_{j,i} = G_const * log( (z_base_i^2 + x_j^2) / (z_top_i^2 + x_j^2) )
 */
function buildGMatrix(xs: number[], zs: number[]): number[][] {
  const nX = xs.length;
  const nZ = zs.length;
  const G: number[][] = [];
  for (let j = 0; j < nX; j++) {
    const row: number[] = [];
    for (let i = 0; i < nZ; i++) {
      const zTop = i === 0 ? 0 : zs[i - 1];
      const zBase = zs[i];
      const xj2 = xs[j] * xs[j];
      const val = G_CONST * Math.log((zBase * zBase + xj2) / (zTop * zTop + xj2 + 1e-30));
      row.push(val);
    }
    G.push(row);
  }
  return G;
}

export default function TikhonovRegularization({}: SimulationComponentProps) {
  const [nDepthCells, setNDepthCells] = useState(20);
  const [epsExpMin, setEpsExpMin] = useState(-13);
  const [epsExpMax, setEpsExpMax] = useState(-9);
  const [nEps, setNEps] = useState(16);

  const result = useMemo(() => {
    // Measurement positions (similar to the old gravdata)
    const nMeasurements = 18;
    const xs: number[] = [];
    for (let i = 0; i < nMeasurements; i++) {
      xs.push(-500 + i * 200);
    }

    // Depth cells
    const zs: number[] = [];
    for (let i = 0; i < nDepthCells; i++) {
      zs.push((i + 1) * 100);
    }

    const G = buildGMatrix(xs, zs);

    // Synthetic observed data: a density anomaly in the middle
    const mTrue: number[] = new Array(nDepthCells).fill(0);
    const anomalyStart = Math.floor(nDepthCells * 0.3);
    const anomalyEnd = Math.floor(nDepthCells * 0.6);
    for (let i = anomalyStart; i < anomalyEnd; i++) {
      mTrue[i] = 500; // density anomaly in kg/m^3
    }

    const dObs = matVecMul(G, mTrue);
    // Add small noise
    const dObsNoisy = dObs.map((d, i) => d + d * 0.02 * Math.sin(i * 3.14));

    // Sweep epsilon
    const epsValues: number[] = [];
    for (let i = 0; i < nEps; i++) {
      const logE = epsExpMin + (epsExpMax - epsExpMin) * i / (nEps - 1);
      epsValues.push(Math.pow(10, logE));
    }

    const solutions: number[][] = [];
    const residuals: number[] = [];
    const modelNorms: number[] = [];

    const solve = prepareTikhonov(G, dObsNoisy);
    for (const eps of epsValues) {
      const mSol = solve(eps);
      solutions.push(mSol);
      const dPred = matVecMul(G, mSol);
      const resid = dObsNoisy.map((d, i) => d - dPred[i]);
      residuals.push(Math.hypot(...resid));
      modelNorms.push(Math.hypot(...mSol));
    }

    // Build a 2D array for the heatmap: rows = epsilon, cols = depth
    const solutionGrid: number[][] = solutions;

    return {
      xs,
      zs,
      dObs: dObsNoisy,
      mTrue,
      epsValues,
      solutionGrid,
      residuals,
      modelNorms,
      nDepthCells,
    };
  }, [nDepthCells, epsExpMin, epsExpMax, nEps]);

  return (
    <SimulationPanel title="Tikhonov Regularization: Epsilon Sweep" caption="Small ε can amplify measurement noise. Large ε shrinks the recovered density contrasts toward zero.">
      <SimulationConfig>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <SimulationLabel>Depth cells: {nDepthCells}</SimulationLabel>
            <Slider min={8} max={40} step={1} value={[nDepthCells]} onValueChange={([v]) => setNDepthCells(v)} />
          </div>
          <div>
            <SimulationLabel>log10(eps_min): {epsExpMin}</SimulationLabel>
            <Slider min={-15} max={Math.min(-5, epsExpMax - 1)} step={1} value={[epsExpMin]} onValueChange={([v]) => setEpsExpMin(v)} />
          </div>
          <div>
            <SimulationLabel>log10(eps_max): {epsExpMax}</SimulationLabel>
            <Slider min={Math.max(-10, epsExpMin + 1)} max={0} step={1} value={[epsExpMax]} onValueChange={([v]) => setEpsExpMax(v)} />
          </div>
          <div>
            <SimulationLabel>Epsilon steps: {nEps}</SimulationLabel>
            <Slider min={5} max={30} step={1} value={[nEps]} onValueChange={([v]) => setNEps(v)} />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <CanvasHeatmap
          data={[{
            z: result.solutionGrid,
            x: Array.from({ length: result.nDepthCells }, (_, i) => i),
            y: result.epsValues.map(e => e.toExponential(1)),
            type: 'heatmap',
            colorscale: 'Inferno',
            colorbar: { title: { text: 'density' } },
          }]}
          layout={{
            title: { text: 'Solutions m(depth) for each epsilon' },
            xaxis: { title: { text: 'Depth index' } },
            yaxis: { title: { text: 'epsilon' } },
            height: 380,
            margin: { t: 40, b: 50, l: 80, r: 20 },
          }}
          style={{ width: '100%' }}
        />
        <CanvasChart
          data={[
            {
              x: result.residuals,
              y: result.modelNorms,
              text: result.epsValues.map(e => `ε=${e.toExponential(1)}`),
              type: 'scatter' as const,
              mode: 'text+lines+markers' as const,
              textposition: 'bottom left',
              marker: { color: result.epsValues.map((_, i) => i), colorscale: 'Viridis', size: 8 },
              line: { color: swatch.gray },
              name: 'L-curve',
            },
          ]}
          layout={{
            title: { text: 'L-Curve (Residual vs Model Norm)' },
            xaxis: { title: { text: '||d_obs - Gm||' }, type: 'log' },
            yaxis: { title: { text: '||m||' }, type: 'log' },
            height: 380,
            margin: { t: 40, b: 50, l: 60, r: 20 },
          }}
          style={{ width: '100%' }}
        />
      </div>

      <CanvasChart
        data={[
          {
            x: Array.from({ length: result.nDepthCells }, (_, i) => i),
            y: result.mTrue,
            type: 'scatter' as const,
            mode: 'lines' as const,
            line: { color: swatch.cyan, width: 3, dash: 'dash' },
            name: 'True model',
          },
          ...result.solutionGrid.filter((_, i) => i % Math.max(1, Math.floor(result.solutionGrid.length / 5)) === 0).map((sol, idx) => ({
            x: Array.from({ length: result.nDepthCells }, (_, i) => i),
            y: sol,
            type: 'scatter' as const,
            mode: 'lines' as const,
            line: { width: 1.5 },
            name: `eps=${result.epsValues[idx * Math.max(1, Math.floor(result.solutionGrid.length / 5))].toExponential(1)}`,
            opacity: 0.7,
          })),
        ]}
        layout={{
          title: { text: 'Selected Solutions vs True Model' },
          xaxis: { title: { text: 'Depth index' } },
          yaxis: { title: { text: 'Density anomaly' } },
          height: 350,
          legend: { x: 0.7, y: 0.98 },
          margin: { t: 40, b: 50, l: 60, r: 20 },
        }}
        style={{ width: '100%' }}
      />
      </SimulationMain>
      <SimulationNote>
        The bend in the L-curve suggests a trade-off between data misfit and model norm.
        Compare the recovered profiles with the true density.
      </SimulationNote>
    </SimulationPanel>
  );
}
