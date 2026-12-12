"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationLabel, SimulationToggle } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { WignerPlot } from './WignerPlot';
import type { SimulationComponentProps } from '@/shared/types/simulation';


/**
 * Wigner function for a Schrödinger cat state:
 *   |psi> = N * (|alpha> + e^{iPhi} |-alpha>)
 *
 * where N = 1/sqrt(2 + 2*cos(Phi)*exp(-2|alpha|^2))
 *
 * The Wigner function is the sum of two coherent-state Gaussians plus
 * an interference term with oscillatory fringes:
 *
 *   W(x,p) = N^2 / pi * [
 *     exp(-(x-x0)^2 - (p-p0)^2)
 *     + exp(-(x+x0)^2 - (p+p0)^2)
 *     + 2 * exp(-x^2 - p^2) * cos(2*(p*x0 - x*p0) + Phi)
 *   ]
 *
 * where alpha = (x0 + i*p0)/sqrt(2)
 */
export default function WignerCatState({}: SimulationComponentProps) {
  const [realAlpha, setRealAlpha] = useState(2.5);
  const [imagAlpha, setImagAlpha] = useState(0.0);
  const [degrees, setDegrees] = useState(0);
  const phi = degrees * Math.PI / 180;
  const [show3D, setShow3D] = useState(false);

  const { xvec, pvec, W } = useMemo(() => {
    const plotRange = Math.max(7, 2.4 + Math.SQRT2 * Math.max(Math.abs(realAlpha), Math.abs(imagAlpha)));
    const N = 160;
    const xvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));
    const pvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));

    const x0 = Math.sqrt(2) * realAlpha;
    const p0 = Math.sqrt(2) * imagAlpha;
    const alphaSq = realAlpha * realAlpha + imagAlpha * imagAlpha;

    // Normalization: N^2 = 1 / (2 + 2*cos(phi)*exp(-2*|alpha|^2))
    // At α = 0 the odd superposition vanishes. Its normalized limit is |1⟩.
    const oddLimit = alphaSq === 0 && phi === Math.PI;
    const normSq = oddLimit ? 0 : 1 / (2 + 2 * Math.cos(phi) * Math.exp(-2 * alphaSq));

    const W: number[][] = [];
    for (let j = 0; j < N; j++) {
      const row: number[] = [];
      for (let i = 0; i < N; i++) {
        const x = xvec[i];
        const p = pvec[j];

        // Two coherent state contributions
        const g1 = Math.exp(-Math.pow(x - x0, 2) - Math.pow(p - p0, 2));
        const g2 = Math.exp(-Math.pow(x + x0, 2) - Math.pow(p + p0, 2));

        // Interference term
        const gInt = Math.exp(-x * x - p * p);
        const interPhase = 2 * (p * x0 - x * p0) + phi;
        const interference = 2 * gInt * Math.cos(interPhase);

        const val = oddLimit
          ? (2 * (x * x + p * p) - 1) * gInt / Math.PI
          : (normSq / Math.PI) * (g1 + g2 + interference);
        row.push(val);
      }
      W.push(row);
    }
    return { xvec, pvec, W };
  }, [realAlpha, imagAlpha, phi]);

  const catType = realAlpha === 0 && imagAlpha === 0
    ? (degrees === 180 ? 'limit |1⟩ as α → 0' : 'vacuum')
    : degrees % 360 === 0 ? 'even cat' : degrees === 180 ? 'odd cat' : 'general superposition';

  return (
    <SimulationPanel title="Schrödinger cat state" caption="The phase Φ sets the parity of the superposition at Φ = 0 (even) and Φ = π (odd).">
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
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <SimulationLabel>
              Re(α): {realAlpha.toFixed(2)}
            </SimulationLabel>
            <Slider
              aria-label="Real part of alpha"
              value={[realAlpha]}
              onValueChange={(val) => setRealAlpha(val[0])}
              min={0}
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
              min={-3}
              max={3}
              step={0.1}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>
              Φ = {degrees}° ({catType})
            </SimulationLabel>
            <Slider
              aria-label="Relative phase in degrees"
              value={[degrees]}
              onValueChange={(val) => setDegrees(val[0])}
              min={0}
              max={360}
              step={1}
              className="w-full"
            />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <WignerPlot x={xvec} y={pvec} z={W} surface={show3D} />
      </SimulationMain>
    </SimulationPanel>
  );
}
