"use client";

import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationConfig, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function PhaseSpaceStates({}: SimulationComponentProps) {
  const [radius, setRadius] = useState(2.2);
  const [phase, setPhase] = useState(0.7);
  const [photons, setPhotons] = useState(4);

  const { circleX, circleY, coherent, numberRing } = useMemo(() => {
    const t = Array.from({ length: 200 }, (_, i) => (2 * Math.PI * i) / 199);
    const circleX = t.map((v) => Math.cos(v));
    const circleY = t.map((v) => Math.sin(v));

    const cx = radius * Math.cos(phase);
    const cy = radius * Math.sin(phase);
    const coherent = { x: cx, y: cy };

    const nr = Math.sqrt(photons);
    const numberRing = {
      x: t.map((v) => nr * Math.cos(v)),
      y: t.map((v) => nr * Math.sin(v)),
    };

    return { circleX: circleX.map(x => x + cx), circleY: circleY.map(y => y + cy), coherent, numberRing };
  }, [radius, phase, photons]);

  return (
    <SimulationPanel title="Coherent and number states in the Husimi plane">
      <SimulationConfig>
        <div className="grid w-full gap-3 sm:grid-cols-3">
          <div>
            <SimulationLabel>Amplitude |α| · {radius.toFixed(2)}</SimulationLabel>
            <Slider aria-label="Coherent amplitude" min={0} max={4} step={0.05} value={[radius]} onValueChange={([v]) => setRadius(v)} />
          </div>
          <div>
            <SimulationLabel>Phase · {phase.toFixed(2)} rad</SimulationLabel>
            <Slider aria-label="Coherent phase in radians" min={0} max={6.28} step={0.02} value={[phase]} onValueChange={([v]) => setPhase(v)} />
          </div>
          <div>
            <SimulationLabel>Number state · {photons} photons</SimulationLabel>
            <Slider aria-label="Number state photon count" min={1} max={16} step={1} value={[photons]} onValueChange={([v]) => setPhotons(v)} />
          </div>
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={[
            { x: circleX, y: circleY, type: 'scatter', mode: 'lines', line: { color: '#3b82f6', width: 2 }, name: 'Coherent Q contour' },
            { x: numberRing.x, y: numberRing.y, type: 'scatter', mode: 'lines', line: { color: '#10b981', width: 2, dash: 'dot' }, name: 'Number-state Q peak' },
            { x: [coherent.x], y: [coherent.y], type: 'scatter', mode: 'markers', marker: { size: 11, color: '#3b82f6' }, name: 'Coherent state centroid' },
          ]}
          layout={{
            showlegend: false,
            margin: { t: 12, r: 20, b: 40, l: 50 },
            xaxis: { title: { text: 'Re β' }, range: [-5, 5] },
            yaxis: { title: { text: 'Im β' }, range: [-5, 5], scaleanchor: 'x' },
            height: 320,
          }}
          style={{ width: '100%', height: 320 }}
        />
      </SimulationMain>
    </SimulationPanel>
  );
}
