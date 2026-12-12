"use client";

import React, { useEffect, useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationConfig, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';
import { generateSwissRoll, pca2d } from './ml-utils';

type Projection = number[][] | 'error' | null;

// Each projection has an independent lifetime. Moving one slider cancels only
// the obsolete computation, including when a long t-SNE iteration is in flight.
function useProjection(data: number[][], neighbors: number, iterations?: number) {
  const [result, setResult] = useState<Projection>(null);
  useEffect(() => {
    setResult(null);
    let worker: Worker | undefined;
    const timer = setTimeout(() => {
      try {
        worker = new Worker(new URL('../../../workers/simulation/swiss-roll.worker.ts', import.meta.url));
        worker.onmessage = ({ data }: MessageEvent<Projection>) => {
          worker?.terminate();
          setResult(data);
        };
        worker.onerror = () => {
          worker?.terminate();
          setResult('error');
        };
        worker.postMessage({ data, neighbors, iterations });
      } catch {
        worker?.terminate();
        setResult('error');
      }
    }, 120);
    return () => {
      clearTimeout(timer);
      worker?.terminate();
    };
  }, [data, neighbors, iterations]);
  return result;
}

export default function SwissRollExplorer({}: SimulationComponentProps): React.ReactElement {
  const [nPoints, setNPoints] = useState(800);
  const [perplexity, setPerplexity] = useState(30);
  const [tsneIter, setTsneIter] = useState(300);

  // Generate Swiss Roll data
  const { data, labels } = useMemo(() => generateSwissRoll(nPoints, 42), [nPoints]);

  // PCA projection (instant)
  const pcaResult = useMemo(() => pca2d(data), [data]);

  const [nNeighbors, setNNeighbors] = useState(15);
  const tsneResult = useProjection(data, perplexity, tsneIter);
  const umapResult = useProjection(data, nNeighbors);

  const commonLayout = {
    margin: { t: 20, r: 20, b: 40, l: 40 },
    showlegend: false,
  };

  const makeTrace = (coords: number[][]) => ({
    x: coords.map((p) => p[0]),
    y: coords.map((p) => p[1]),
    type: 'scatter' as const,
    mode: 'markers' as const,
    marker: { size: 4, color: labels, opacity: 0.8 },
    name: '',
  });

  const projections = [
    { name: 'PCA', result: pcaResult },
    { name: 't-SNE', result: tsneResult },
    { name: 'UMAP', result: umapResult },
  ];

  return (
    <SimulationPanel title="Swiss roll projections">
      <SimulationConfig>
        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <div>
            <SimulationLabel>Points: {nPoints}</SimulationLabel>
            <Slider min={200} max={2000} step={100} value={[nPoints]} onValueChange={([v]) => setNPoints(v)} />
          </div>
          <div>
            <SimulationLabel>Perplexity (t-SNE): {perplexity}</SimulationLabel>
            <Slider min={5} max={100} step={5} value={[perplexity]} onValueChange={([v]) => setPerplexity(v)} />
          </div>
          <div>
            <SimulationLabel>Neighbors (UMAP): {nNeighbors}</SimulationLabel>
            <Slider min={5} max={50} step={5} value={[nNeighbors]} onValueChange={([v]) => setNNeighbors(v)} />
          </div>
          <div>
            <SimulationLabel>t-SNE iterations: {tsneIter}</SimulationLabel>
            <Slider min={100} max={800} step={50} value={[tsneIter]} onValueChange={([v]) => setTsneIter(v)} />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {projections.map(({ name, result }) => (
            <div key={name}>
              {Array.isArray(result) ? (
                <CanvasChart
                  data={[makeTrace(result)]}
                  layout={{
                    ...commonLayout,
                    title: name,
                    xaxis: { title: 'Coordinate 1' },
                    yaxis: { title: 'Coordinate 2', scaleanchor: 'x' },
                  }}
                  style={{ width: '100%', height: 280 }}
                />
              ) : (
                <p role="status" className="flex h-[280px] items-center justify-center text-sm text-[var(--text-muted)]">
                  {result === 'error' ? name + ' could not run. Change a parameter to retry.' : 'Computing ' + name + '…'}
                </p>
              )}
            </div>
          ))}
        </div>
        <p className="mt-3 text-sm text-[var(--text-muted)]">
          Color marks position along the roll. PCA projects the surface linearly.
          Compare how well t-SNE and UMAP keep nearby points together as the neighborhood size changes.
        </p>
      </SimulationMain>
    </SimulationPanel>
  );
}
