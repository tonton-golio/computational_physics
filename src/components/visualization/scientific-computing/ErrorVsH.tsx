"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationReadout,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationResults,
  SimulationLabel,
  SimulationToggle,
  Slider,
  CanvasChart,
  swatch,
} from '@/components/ui/simulation-standard';
import { differenceErrorModel } from '@/domain/simulation/finite-differences';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const FUNCTIONS = [
  {
    label: 'sin(x) at x = 1',
    f: (x: number) => Math.sin(x),
    fprime: Math.cos(1),
    x0: 1, second: -Math.sin(1), third: -Math.cos(1), fifth: Math.cos(1),
    name: 'sin(x)',
  },
  {
    label: 'exp(x) at x = 0',
    f: (x: number) => Math.exp(x),
    fprime: 1,
    x0: 0, second: 1, third: 1, fifth: 1,
    name: 'exp(x)',
  },
  {
    label: 'x^3 at x = 1',
    f: (x: number) => x * x * x,
    fprime: 3,
    x0: 1, second: 6, third: 6, fifth: 0,
    name: 'x^3',
  },
];

export default function ErrorVsH({}: SimulationComponentProps) {
  const [funcIdx, setFuncIdx] = useState(0);
  const [epsExponent, setEpsExponent] = useState(-16);

  const modelError = Math.pow(10, epsExponent);
  const chosen = FUNCTIONS[funcIdx];

  const data = useMemo(() => {
    const { f, fprime, x0 } = chosen;
    const model = differenceErrorModel(chosen, modelError);
    const trueDeriv = fprime;

    const hValues: number[] = [];
    const forwardErrors: number[] = [];
    const centeredErrors: number[] = [];
    const richardsonErrors: number[] = [];
    const hTheoryO1: number[] = [];
    const hTheoryO2: number[] = [];
    const hTheoryO4: number[] = [];

    for (let e = -1; e >= -15; e -= 0.25) {
      const h = Math.pow(10, e);
      hValues.push(h);

      // Forward difference: (f(x+h) - f(x)) / h
      const fwd = (f(x0 + h) - f(x0)) / h;
      const fwdErr = Math.abs(fwd - trueDeriv);
      forwardErrors.push(Math.max(fwdErr, 1e-20));

      // Centered difference: (f(x+h) - f(x-h)) / (2h)
      const ctr = (f(x0 + h) - f(x0 - h)) / (2 * h);
      const ctrErr = Math.abs(ctr - trueDeriv);
      centeredErrors.push(Math.max(ctrErr, 1e-20));

      // Richardson extrapolation: (4*D(h/2) - D(h)) / 3 where D is centered diff
      const ctrHalf = (f(x0 + h / 2) - f(x0 - h / 2)) / h;
      const rich = (4 * ctrHalf - ctr) / 3;
      const richErr = Math.abs(rich - trueDeriv);
      richardsonErrors.push(Math.max(richErr, 1e-20));

      hTheoryO1.push(model.forward(h));
      hTheoryO2.push(model.centered(h));
      hTheoryO4.push(model.richardson(h));
    }

    return {
      optimalForward: model.optimalForward,
      optimalCentered: model.optimalCentered,
      hValues,
      forwardErrors,
      centeredErrors,
      richardsonErrors,
      hTheoryO1,
      hTheoryO2,
      hTheoryO4,
    };
  }, [chosen, modelError]);

  return (
    <SimulationPanel title="Numerical Error vs Step Size h" caption="Solid lines show the error measured in your browser. The dashed estimates assume an absolute error of at most ε per function evaluation. Change ε to move the predicted minima.">
      <SimulationSettings>
        <div>
          <SimulationLabel>Function</SimulationLabel>
          <SimulationToggle
            options={FUNCTIONS.map((fn, i) => ({ label: fn.label, value: String(i) }))}
            value={String(funcIdx)}
            onChange={(v) => setFuncIdx(Number(v))}
          />
        </div>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Model error ε: 10^{epsExponent} = {modelError.toExponential(1)}
          </SimulationLabel>
          <Slider
            value={[epsExponent]}
            onValueChange={([v]) => setEpsExponent(v)}
            min={-16}
            max={-4}
            step={1}
            className="w-full"
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
        <CanvasChart
          data={[
            {
              x: data.hValues,
              y: data.forwardErrors,
              type: 'scatter',
              mode: 'lines+markers',
              line: { color: swatch.blue, width: 2 },
              marker: { size: 3 },
              name: 'Forward O(h)',
            },
            {
              x: data.hValues,
              y: data.centeredErrors,
              type: 'scatter',
              mode: 'lines+markers',
              line: { color: swatch.green, width: 2 },
              marker: { size: 3 },
              name: 'Centered O(h\u00B2)',
            },
            {
              x: data.hValues,
              y: data.richardsonErrors,
              type: 'scatter',
              mode: 'lines+markers',
              line: { color: swatch.amber, width: 2 },
              marker: { size: 3 },
              name: 'Richardson O(h\u2074)',
            },
            {
              x: data.hValues,
              y: data.hTheoryO1,
              type: 'scatter',
              mode: 'lines',
              line: { color: swatch.blue, width: 1, dash: 'dash' },
              name: 'Theory O(h)',
            },
            {
              x: data.hValues,
              y: data.hTheoryO2,
              type: 'scatter',
              mode: 'lines',
              line: { color: swatch.green, width: 1, dash: 'dash' },
              name: 'Theory O(h\u00B2)',
            },
            {
              x: data.hValues,
              y: data.hTheoryO4,
              type: 'scatter',
              mode: 'lines',
              line: { color: swatch.amber, width: 1, dash: 'dash' },
              name: 'Theory O(h\u2074)',
            },
          ]}
          layout={{
            title: { text: `Error for f'(x) of ${chosen.name}` },
            xaxis: { title: { text: 'Step size h' }, type: 'log' },
            yaxis: { title: { text: 'Absolute error' }, type: 'log' },
            showlegend: true,
            margin: { t: 40, r: 20, b: 50, l: 60 },
          }}
          style={{ width: '100%', height: 420 }}
        />
      </SimulationMain>

      <SimulationResults>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <SimulationReadout>
            <div className="text-xs text-[var(--text-muted)]">Model ε</div>
            <div className="text-sm font-mono font-semibold text-[var(--text-strong)]">
              {modelError.toExponential(1)}
            </div>
          </SimulationReadout>
          <SimulationReadout>
            <div className="text-xs text-[var(--text-muted)]">h* (forward)</div>
            <div className="text-sm font-mono font-semibold text-[var(--accent)]">
              {data.optimalForward.toExponential(1)}
            </div>
          </SimulationReadout>
          <SimulationReadout>
            <div className="text-xs text-[var(--text-muted)]">h* (centered)</div>
            <div className="text-sm font-mono font-semibold text-[var(--accent)]">
              {data.optimalCentered.toExponential(1)}
            </div>
          </SimulationReadout>
          <SimulationReadout>
            <div className="text-xs text-[var(--text-muted)]">True f&apos;(x)</div>
            <div className="text-sm font-mono font-semibold text-[var(--text-strong)]">
              {chosen.fprime.toFixed(6)}
            </div>
          </SimulationReadout>
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
