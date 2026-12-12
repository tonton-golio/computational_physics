"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationLabel, SimulationToggle } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { WignerPlot } from './WignerPlot';
import type { SimulationComponentProps } from '@/shared/types/simulation';


/**
 * Wigner function for a squeezed coherent state |alpha, xi>
 *
 * The squeezed state is D(alpha) S(xi) |0> where:
 *   D(alpha) is the displacement operator
 *   S(xi) is the squeeze operator with xi = r * exp(i*theta)
 *
 * The Wigner function is a rotated, anisotropic Gaussian:
 *
 *   W(x, p) = (1/pi) * exp(
 *     -e^{2r} * ((x - x0)*cos(theta/2) + (p - p0)*sin(theta/2))^2
 *     -e^{-2r} * (-(x - x0)*sin(theta/2) + (p - p0)*cos(theta/2))^2
 *   )
 *
 * where alpha = (x0 + i*p0)/sqrt(2)
 */
export default function WignerSqueezed({}: SimulationComponentProps) {
  const [realAlpha, setRealAlpha] = useState(0.0);
  const [imagAlpha, setImagAlpha] = useState(0.0);
  const [squeezeR, setSqueezeR] = useState(0.8);
  const [squeezeTheta, setSqueezeTheta] = useState(0.0);
  const [show3D, setShow3D] = useState(false);

  const { xvec, pvec, W } = useMemo(() => {
    const plotRange = 6;
    const N = 120;
    const xvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));
    const pvec = Array.from({ length: N }, (_, i) => -plotRange + (2 * plotRange * i) / (N - 1));

    const x0 = Math.sqrt(2) * realAlpha;
    const p0 = Math.sqrt(2) * imagAlpha;
    const halfTheta = squeezeTheta / 2;
    const cosHT = Math.cos(halfTheta);
    const sinHT = Math.sin(halfTheta);
    const exp2r = Math.exp(2 * squeezeR);
    const expNeg2r = Math.exp(-2 * squeezeR);

    const W: number[][] = [];
    for (let j = 0; j < N; j++) {
      const row: number[] = [];
      for (let i = 0; i < N; i++) {
        const dx = xvec[i] - x0;
        const dp = pvec[j] - p0;
        // Rotate into squeezed frame
        const u = dx * cosHT + dp * sinHT;
        const v = -dx * sinHT + dp * cosHT;
        const exponent = -(exp2r * u * u + expNeg2r * v * v);
        const val = (1 / Math.PI) * Math.exp(exponent);
        row.push(val);
      }
      W.push(row);
    }
    return { xvec, pvec, W };
  }, [realAlpha, imagAlpha, squeezeR, squeezeTheta]);

  return (
    <SimulationPanel title="Squeezed state" caption="Squeezing reduces variance along one axis and increases it along the perpendicular axis.">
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
              min={-3}
              max={3}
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
              Squeeze parameter r: {squeezeR.toFixed(2)}
            </SimulationLabel>
            <Slider
              aria-label="Squeezing strength"
              value={[squeezeR]}
              onValueChange={(val) => setSqueezeR(val[0])}
              min={0}
              max={2.0}
              step={0.05}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>
              Squeeze angle theta: {(squeezeTheta * 180 / Math.PI).toFixed(0)} deg
            </SimulationLabel>
            <Slider
              aria-label="Squeezing phase"
              value={[squeezeTheta]}
              onValueChange={(val) => setSqueezeTheta(val[0])}
              min={0}
              max={2 * Math.PI}
              step={0.05}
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
