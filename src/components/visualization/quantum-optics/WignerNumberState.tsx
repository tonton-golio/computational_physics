"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  SimulationToggle,
  Slider,
} from '@/components/ui/simulation-standard';
import { WignerPlot } from './WignerPlot';
import { linspace } from '@/lib/math';
import { fockWigner } from '@/domain/simulation/fock-state';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function WignerNumberState({}: SimulationComponentProps) {
  const [photonNumber, setPhotonNumber] = useState(3);
  const [show3D, setShow3D] = useState(false);

  const { xvec, pvec, W } = useMemo(() => {
    const plotRange = Math.max(5, Math.sqrt(2 * photonNumber + 1) + 1.5);
    const N = 140;
    const xvec = linspace(-plotRange, plotRange, N);
    const pvec = xvec;
    const W = pvec.map((p) => xvec.map((x) => fockWigner(photonNumber, x, p)));
    return { xvec, pvec, W };
  }, [photonNumber]);

  return (
    <SimulationPanel title="Fock state" caption="The Wigner function of |n⟩ is rotationally symmetric. Its sign at the origin gives the photon-number parity.">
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
        <div>
          <SimulationLabel>
            Photon number n: {photonNumber}
          </SimulationLabel>
          <Slider
            aria-label="Photon number"
              value={[photonNumber]}
            onValueChange={(val) => setPhotonNumber(Math.round(val[0]))}
            min={0}
            max={15}
            step={1}
            className="w-full max-w-md"
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
        <WignerPlot x={xvec} y={pvec} z={W} surface={show3D} />
      </SimulationMain>
    </SimulationPanel>
  );
}
