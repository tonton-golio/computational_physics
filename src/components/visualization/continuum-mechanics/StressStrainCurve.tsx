"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
} from '@/components/ui/simulation-standard';
import { stressStrainCurve, YIELD_OFFSET } from '@/domain/simulation/stress-strain';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function StressStrainCurve({}: SimulationComponentProps) {
  const [youngsMod, setYoungsMod] = useState(200); // GPa
  const [yieldStress, setYieldStress] = useState(0.25); // GPa
  const [hardeningExp, setHardeningExp] = useState(5);
  const [maxStrain, setMaxStrain] = useState(0.05);

  const plotData = useMemo(() => {
    const { strain: epsilonValues, linear: linearSigma, nonlinear: nonlinearSigma, yieldStrain: yieldEps } =
      stressStrainCurve(youngsMod, yieldStress, hardeningExp, maxStrain, 200);
    const yieldSig = yieldStress;

    // 0.2% offset line for reference
    const offsetLineEps: number[] = [];
    const offsetLineSig: number[] = [];
    for (let i = 0; i <= 50; i++) {
      const sig = (i / 50) * yieldStress * 1.3;
      offsetLineEps.push(sig / youngsMod + YIELD_OFFSET);
      offsetLineSig.push(sig);
    }

    return {
      data: [
        {
          type: 'scatter' as const,
          mode: 'lines' as const,
          x: epsilonValues,
          y: linearSigma,
          name: "Hooke's Law (linear)",
          line: { color: swatch.blue, width: 2 },
        },
        {
          type: 'scatter' as const,
          mode: 'lines' as const,
          x: epsilonValues,
          y: nonlinearSigma,
          name: 'Ramberg-Osgood (nonlinear)',
          line: { color: swatch.red, width: 2.5 },
        },
        {
          type: 'scatter' as const,
          mode: 'lines' as const,
          x: offsetLineEps,
          y: offsetLineSig,
          name: '0.2% offset line',
          line: { color: swatch.gray, width: 1, dash: 'dash' as const },
        },
        {
          type: 'scatter' as const,
          mode: 'markers' as const,
          x: [yieldEps],
          y: [yieldSig],
          name: `Yield point (${yieldStress.toFixed(2)} GPa)`,
          marker: { color: swatch.amber, size: 10, symbol: 'diamond' },
        },
      ],
      layout: ({
        title: { text: 'Stress-Strain Curve' },
        xaxis: {
          title: { text: 'Strain \u03b5' },
        },
        yaxis: {
          title: { text: 'Stress \u03c3 [GPa]' },
        },
        height: 500,
        legend: {
          bgcolor: 'transparent',
        },
        margin: { t: 50, b: 60, l: 70, r: 30 },
      }),
    };
  }, [youngsMod, yieldStress, hardeningExp, maxStrain]);

  return (
    <SimulationPanel title="Interactive Stress-Strain Curve" caption="Compare linear elastic response (Hooke's law) with nonlinear Ramberg-Osgood hardening. Adjust material parameters to see how the stress-strain relationship changes.">
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Young&apos;s Modulus E: {youngsMod} GPa
          </SimulationLabel>
          <Slider
            min={50}
            max={400}
            step={10}
            value={[youngsMod]}
            onValueChange={([v]) => setYoungsMod(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Yield Stress &sigma;<sub>Y</sub>: {yieldStress.toFixed(2)} GPa
          </SimulationLabel>
          <Slider
            min={0.05}
            max={1.0}
            step={0.01}
            value={[yieldStress]}
            onValueChange={([v]) => setYieldStress(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Hardening Exponent n: {hardeningExp}
          </SimulationLabel>
          <Slider
            min={2}
            max={20}
            step={1}
            value={[hardeningExp]}
            onValueChange={([v]) => setHardeningExp(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Max Strain: {(maxStrain * 100).toFixed(1)}%
          </SimulationLabel>
          <Slider
            min={0.01}
            max={0.15}
            step={0.005}
            value={[maxStrain]}
            onValueChange={([v]) => setMaxStrain(v)}
            className="w-full"
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
          data={plotData.data}
          layout={plotData.layout}
          style={{ width: '100%', height: 500 }}
        />
      </SimulationMain>

      <SimulationNote>
        <p><strong className="text-[var(--text-muted)]">Straight line:</strong> Linear elastic response &sigma; = E&epsilon; (Hooke&apos;s law).</p>
        <p><strong className="text-[var(--text-muted)]">Nonlinear curve:</strong> Ramberg-Osgood model &epsilon; = &sigma;/E + 0.002(&sigma;/&sigma;<sub>Y</sub>)<sup>n</sup>. At low stress the curves nearly coincide. Beyond yield the material hardens nonlinearly.</p>
        <p><strong className="text-[var(--text-muted)]">Marker:</strong> Conventional yield point defined by the 0.2% offset method.</p>
      </SimulationNote>
    </SimulationPanel>
  );
}
