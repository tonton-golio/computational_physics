"use client";

import { useState, useMemo } from 'react';
import { gaussianPair, linspace, mulberry32 } from '@/lib/math';
import { fitLineOnGrid } from '@/domain/simulation/chi-square';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationResults,
  SimulationLabel,
  Slider,
  CanvasChart,
  CanvasHeatmap,
  swatch,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Chi-squared distribution demo.
 * Generates noisy linear data y = a*x + b, computes chi2 over a grid of (a,b),
 * then shows the data + fit alongside a chi2 surface heatmap.
 */
export default function AppliedStatsSim5({}: SimulationComponentProps) {
  const [resolution, setResolution] = useState(40);
  const [nSamples, setNSamples] = useState(15);
  const [seed, setSeed] = useState(42);

  const noiseStd = 0.3;
  const { x, y } = useMemo(() => {
    const rng = mulberry32(seed);
    const x = linspace(-1, 1, nSamples);
    const y = x.map((xi) => 2 * xi + 4 + noiseStd * gaussianPair(rng)[0]);
    return { x, y };
  }, [nSamples, seed]);

  const result = useMemo(() => {
    const slopes = linspace(-2, 5, resolution);
    const intercepts = linspace(2, 6, resolution);
    return fitLineOnGrid(x, y, noiseStd, slopes, intercepts);
  }, [resolution, x, y]);

  return (
    <SimulationPanel
      title="Chi-squared grid search"
      caption="Fit y = ax + b to observations with independent Gaussian errors (σ = 0.3)."
    >
      <SimulationConfig>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <SimulationLabel>Resolution: {resolution}</SimulationLabel>
            <Slider min={10} max={80} step={5} value={[resolution]}
              onValueChange={([v]) => setResolution(v)} />
          </div>
          <div>
            <SimulationLabel>Data Points: {nSamples}</SimulationLabel>
            <Slider min={5} max={40} step={1} value={[nSamples]}
              onValueChange={([v]) => setNSamples(v)} />
          </div>
          <div>
            <SimulationLabel>Seed: {seed}</SimulationLabel>
            <Slider min={1} max={200} step={1} value={[seed]}
              onValueChange={([v]) => setSeed(v)} />
          </div>
        </div>
      </SimulationConfig>
      <SimulationMain>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <CanvasChart
            data={[
              {
                x,
                y,
                type: 'scatter',
                mode: 'markers',
                marker: { color: swatch.cyan, size: 8, symbol: 'x' },
                name: 'Data',
              },
              {
                x: [-1, 1],
                y: [result.intercept - result.slope, result.intercept + result.slope],
                type: 'scatter',
                mode: 'lines',
                line: { color: swatch.red, width: 2 },
                name: 'Best fit',
              },
            ]}
            layout={{
              title: { text: 'Data and Best Fit' },
              margin: { t: 40, r: 20, b: 50, l: 50 },
              xaxis: { title: { text: 'x' } },
              yaxis: { title: { text: 'y' } },
              legend: {},
            }}
            style={{ width: '100%', height: 400 }}
          />
          <CanvasHeatmap
            data={[
              {
                z: result.chiSquare,
                x: result.intercepts,
                y: result.slopes,
                type: 'heatmap',
                colorscale: 'Hot',
                reversescale: true,
                colorbar: { title: { text: '\u03C7\u00B2', side: 'right' } },
              },
            ]}
            layout={{
              title: { text: '\u03C7\u00B2 Surface' },
              margin: { t: 40, r: 80, b: 50, l: 50 },
              xaxis: { title: { text: 'b' } },
              yaxis: { title: { text: 'a' } },
            }}
            style={{ width: '100%', height: 400 }}
          />
        </div>
      </SimulationMain>
      <SimulationResults>
        <div className="text-sm text-[var(--text-muted)]">
          Best fit · a = {result.slope.toFixed(3)}, b = {result.intercept.toFixed(3)} · χ² ={' '}
          {result.minimum.toFixed(3)} · RMSE = {result.rmse.toFixed(4)}
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
