"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart, type ChartTrace } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationLabel, SimulationCheckbox } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Compare Newtonian (parabolic) vs power-law fluid velocity profiles in pipe
 * flow. The power-law index n controls the shape: n=1 is Newtonian, n<1 is
 * shear-thinning (blunted profile), n>1 is shear-thickening (pointed profile).
 * Glen’s exponent 3 relates strain rate to stress, so the pipe index is 1/3.
 */

export default function PoiseuilleVsPowerLaw({}: SimulationComponentProps) {
  const [n, setN] = useState(0.5);
  const [showGlacier, setShowGlacier] = useState(true);

  const data = useMemo(() => {
    const N = 200;
    const a = 1; // pipe radius normalised
    // Generalised Poiseuille for power-law fluid:
    // v(r) = v_max * (1 - (r/a)^((n+1)/n))
    // For Newtonian (n=1): v = v_max * (1 - r^2/a^2) — standard parabola

    const rArr: number[] = [];
    const vNewtonArr: number[] = [];
    const vPowerArr: number[] = [];
    const vGlacierArr: number[] = [];

    for (let i = 0; i <= N; i++) {
      const r = -a + (2 * a * i) / N; // -a to a for symmetric profile
      const rAbs = Math.abs(r);
      rArr.push(r);

      // Newtonian (n=1)
      vNewtonArr.push(1 - (rAbs / a) ** 2);

      // Power-law
      const exp = (n + 1) / n;
      vPowerArr.push(1 - (rAbs / a) ** exp);

      // Glen exponent 3
      if (showGlacier) {
        const expG = 4;
        vGlacierArr.push(1 - (rAbs / a) ** expG);
      }
    }

    const traces: ChartTrace[] = [
      {
        type: 'scatter',
        mode: 'lines',
        x: vNewtonArr,
        y: rArr,
        name: 'Newtonian (n=1)',
        line: { color: '#8fa3c4', width: 2, dash: 'dash' },
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: vPowerArr,
        y: rArr,
        name: `Power-law (n=${n.toFixed(1)})`,
        line: { color: '#3b82f6', width: 2.5 },
      },
    ];

    if (showGlacier && n !== 1 / 3) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        x: vGlacierArr,
        y: rArr,
        name: 'Glen\'s law (n = ⅓)',
        line: { color: '#10b981', width: 2, dash: 'dot' },
      });
    }

    return traces;
  }, [n, showGlacier]);

  const layout = useMemo(() => ({
    xaxis: { title: { text: 'v / vₘₐₓ' }, range: [0, 1.05] },
    yaxis: { title: { text: 'r / a' }, range: [-1.1, 1.1] },
  }), []);

  const regime = n < 1 ? 'shear-thinning (blunted)' : n > 1 ? 'shear-thickening (pointed)' : 'Newtonian (parabolic)';

  return (
    <SimulationPanel title="Poiseuille Flow: Newtonian vs Power-Law Fluid" caption="Here stress scales as shear rate to the power n. Glen’s law gives shear rate proportional to stress cubed, so ice corresponds to n = ⅓.">
      <SimulationSettings>
        <div className="flex items-end">
          <SimulationCheckbox checked={showGlacier} onChange={setShowGlacier} label="Show Glen's flow law (n = ⅓)" />
        </div>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Power-law index n: {n.toFixed(1)} &mdash; {regime}
          </SimulationLabel>
          <Slider min={0.2} max={5} step={0.1} value={[n]}
            onValueChange={([v]) => setN(v)} className="w-full" />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart data={data} layout={layout} style={{ width: '100%', height: 420 }} />
      </SimulationMain>
      <p className="mt-3 text-xs text-[var(--text-muted)]">
        For n &lt; 1, shear concentrates near the wall and the velocity profile flattens near the axis.
      </p>
    </SimulationPanel>
  );
}
