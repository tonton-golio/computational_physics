"use client";

import { useState, useMemo } from 'react';
import { gaussianPair, parkMiller } from '@/lib/math';
import {
  SimulationPanel,
  SimulationNote,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
} from '@/components/ui/simulation-standard';
import { matVecMul } from '@/domain/simulation/linear-algebra';
import { prepareTikhonov } from '@/domain/simulation/regularization';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function LCurveConstruction({}: SimulationComponentProps) {
  const [noiseLevel, setNoiseLevel] = useState(0.05);
  const [nParams, setNParams] = useState(20);

  const result = useMemo(() => {
    const rng = parkMiller(42), nData = 30, n = nParams;
    const G: number[][] = [];
    for (let i = 0; i < nData; i++) {
      const row: number[] = [], ti = (i + 1) / nData;
      for (let j = 0; j < n; j++) { const sj = (j + 0.5) / n; row.push(Math.exp(-3 * (ti - sj) ** 2)); }
      G.push(row);
    }
    const mTrue = Array.from({ length: n }, (_, j) => {
      const s = (j + 0.5) / n;
      return Math.sin(2 * Math.PI * s) * Math.exp(-2 * (s - 0.5) ** 2);
    });
    const dObs = matVecMul(G, mTrue).map((value) => value + noiseLevel * gaussianPair(rng)[0]);
    const solve = prepareTikhonov(G, dObs);
    const nEps = 40, epsVals: number[] = [], residNorms: number[] = [], solNorms: number[] = [];
    for (let i = 0; i < nEps; i++) epsVals.push(Math.pow(10, -4 + 4 * i / (nEps - 1)));
    for (const eps of epsVals) {
      const mSol = solve(eps);
      const predicted = matVecMul(G, mSol);
      residNorms.push(Math.hypot(...dObs.map((d, i) => d - predicted[i])));
      solNorms.push(Math.hypot(...mSol));
    }
    const logR = residNorms.map(r => Math.log10(Math.max(r, 1e-20)));
    const logM = solNorms.map(m => Math.log10(Math.max(m, 1e-20)));
    let maxCurv = -Infinity, cornerIdx = 1;
    for (let i = 2; i < nEps - 2; i++) {
      const dr1 = logR[i] - logR[i - 1], dm1 = logM[i] - logM[i - 1];
      const dr2 = logR[i + 1] - logR[i], dm2 = logM[i + 1] - logM[i];
      const curv = Math.abs(dr1 * dm2 - dr2 * dm1) / Math.pow(dr1 ** 2 + dm1 ** 2, 1.5 + 1e-12);
      if (curv > maxCurv) { maxCurv = curv; cornerIdx = i; }
    }
    const xModel = Array.from({ length: n }, (_, j) => (j + 0.5) / n);
    return {
      residNorms, solNorms, epsVals, cornerIdx, mTrue, xModel,
      mCorner: solve(epsVals[cornerIdx]),
      mUnder: solve(epsVals[1]),
      mOver: solve(epsVals[nEps - 2]),
    };
  }, [noiseLevel, nParams]);

  return (
    <SimulationPanel title="L-Curve Method">
      <SimulationConfig>
        <div className="grid grid-cols-2 gap-6">
          <div>
            <SimulationLabel>Noise level: {noiseLevel.toFixed(3)}</SimulationLabel>
            <Slider value={[noiseLevel]} onValueChange={([v]) => setNoiseLevel(v)} min={0.001} max={0.3} step={0.001} />
          </div>
          <div>
            <SimulationLabel>Parameters: {nParams}</SimulationLabel>
            <Slider value={[nParams]} onValueChange={([v]) => setNParams(v)} min={8} max={40} step={1} />
          </div>
        </div>
      </SimulationConfig>
      <SimulationMain>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <CanvasChart
          data={[
            { x: result.residNorms, y: result.solNorms, type: 'scatter', mode: 'lines+markers',
              line: { color: swatch.blue, width: 2 }, marker: { size: 3, color: swatch.blue }, name: 'L-curve' },
            { x: [result.residNorms[result.cornerIdx]], y: [result.solNorms[result.cornerIdx]],
              type: 'scatter', mode: 'markers', marker: { size: 12, color: swatch.amber },
              name: `Corner (eps=${result.epsVals[result.cornerIdx].toExponential(1)})` },
          ]}
          layout={{
            title: { text: 'L-Curve: ||residual|| vs ||model||' },
            xaxis: { title: { text: '||d - Gm||' }, type: 'log' },
            yaxis: { title: { text: '||m||' }, type: 'log' },
            height: 380, margin: { t: 40, b: 50, l: 60, r: 20 },
          }}
          style={{ width: '100%' }}
        />
        <CanvasChart
          data={[
            { x: result.xModel, y: result.mTrue, type: 'scatter', mode: 'lines',
              line: { color: swatch.cyan, width: 2, dash: 'dash' }, name: 'True model' },
            { x: result.xModel, y: result.mUnder, type: 'scatter', mode: 'lines',
              line: { color: swatch.red, width: 1.5 }, name: 'Under-regularized' },
            { x: result.xModel, y: result.mCorner, type: 'scatter', mode: 'lines',
              line: { color: swatch.amber, width: 2.5 }, name: 'L-curve corner' },
            { x: result.xModel, y: result.mOver, type: 'scatter', mode: 'lines',
              line: { color: swatch.purple, width: 1.5 }, name: 'Over-regularized' },
          ]}
          layout={{
            title: { text: 'Recovered Models' }, xaxis: { title: { text: 's' } },
            yaxis: { title: { text: 'm(s)' } }, height: 380, margin: { t: 40, b: 50, l: 60, r: 20 },
          }}
          style={{ width: '100%' }}
        />
      </div>
      </SimulationMain>
      <SimulationNote>
        <p className="font-medium text-[var(--text-strong)] mb-1">What to notice</p>
        <p>
          The corner estimates a compromise between a small residual and a small model norm.
          Compare its reconstruction with the true model as you vary the noise.
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
