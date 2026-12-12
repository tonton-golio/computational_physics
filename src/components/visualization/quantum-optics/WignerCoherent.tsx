"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationResults, SimulationLabel, SimulationToggle } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { WignerPlot } from './WignerPlot';
import type { SimulationComponentProps } from '@/shared/types/simulation';


/**
 * Wigner function for a coherent state |alpha>
 *
 * W(x, p) = (1/pi) * exp(-(x - x0)^2 - (p - p0)^2)
 *
 * where alpha = (x0 + i*p0) / sqrt(2), so x0 = sqrt(2)*Re(α), p0 = sqrt(2)*Im(α)
 */
export default function WignerCoherent({}: SimulationComponentProps) {
  const [realAlpha, setRealAlpha] = useState(2.0);
  const [imagAlpha, setImagAlpha] = useState(0.0);
  const [show3D, setShow3D] = useState(false);

  const { xvec, pvec, W } = useMemo(() => {
    const plotRange = Math.max(6, Math.SQRT2 * Math.max(Math.abs(realAlpha), Math.abs(imagAlpha)) + 2.5);
    const N = 120;
    const xvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));
    const pvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));

    // For coherent state: alpha = (x0 + i*p0)/sqrt(2)
    // So x0 = sqrt(2) * Re(α), p0 = sqrt(2) * Im(α)
    const x0 = Math.sqrt(2) * realAlpha;
    const p0 = Math.sqrt(2) * imagAlpha;

    const W: number[][] = [];
    for (let j = 0; j < N; j++) {
      const row: number[] = [];
      for (let i = 0; i < N; i++) {
        const x = xvec[i];
        const p = pvec[j];
        const val = (1 / Math.PI) * Math.exp(-Math.pow(x - x0, 2) - Math.pow(p - p0, 2));
        row.push(val);
      }
      W.push(row);
    }
    return { xvec, pvec, W };
  }, [realAlpha, imagAlpha]);

  const meanPhotonNumber = realAlpha ** 2 + imagAlpha ** 2;

  return (
    <SimulationPanel title="Coherent state" caption="Displacement shifts the vacuum Gaussian while preserving both quadrature variances.">
      <SimulationSettings>
        <SimulationToggle
          options={[
            { label: 'Heatmap', value: '2d' },
            { label: '3D surface', value: '3d' },
          ]}
          value={show3D ? '3d' : '2d'}
          onChange={(v) => setShow3D(v === '3d')}
        />
      </SimulationSettings>

      <SimulationConfig>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <SimulationLabel>
              Re(α): {realAlpha.toFixed(2)}
            </SimulationLabel>
            <Slider
              aria-label="Real part of alpha"
              value={[realAlpha]}
              onValueChange={(val) => setRealAlpha(val[0])}
              min={-4}
              max={4}
              step={0.1}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>
              Im(α): {imagAlpha.toFixed(2)}
            </SimulationLabel>
            <Slider
              aria-label="Imaginary part of alpha"
              value={[imagAlpha]}
              onValueChange={(val) => setImagAlpha(val[0])}
              min={-4}
              max={4}
              step={0.1}
              className="w-full"
            />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <WignerPlot x={xvec} y={pvec} z={W} surface={show3D} />
      </SimulationMain>

      <SimulationResults>
        <div className="text-sm text-[var(--text-muted)]">
          |alpha|^2 = n_bar = {meanPhotonNumber.toFixed(2)}
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
