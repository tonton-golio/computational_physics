'use client';

import React, { useState, useCallback, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  SimulationCheckbox,
  Slider,
  CanvasChart,
  type ChartTrace,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import StressStrainCurve from './continuum-mechanics/StressStrainCurve';
import StressTensor from './continuum-mechanics/StressTensor';
import ElasticWave from './continuum-mechanics/ElasticWave';
import StressTensorDiagram from './continuum-mechanics/StressTensorDiagram';
import HookesLawDiagram from './continuum-mechanics/HookesLawDiagram';
import DensityFluctuations from './continuum-mechanics/DensityFluctuations';
import AveragingVolume from './continuum-mechanics/AveragingVolume';
import DeformationGrid from './continuum-mechanics/DeformationGrid';
import PSWaveAnimation from './continuum-mechanics/PSWaveAnimation';
import ArchimedesStability from './continuum-mechanics/ArchimedesStability';
import BernoulliStreamline from './continuum-mechanics/BernoulliStreamline';
import BoundaryLayer from './continuum-mechanics/BoundaryLayer';
import PoiseuilleVsPowerLaw from './continuum-mechanics/PoiseuilleVsPowerLaw';
import DispersionRelation from './continuum-mechanics/DispersionRelation';
import StokesFlowDemo from './continuum-mechanics/StokesFlowDemo';
import GlacierCrossSection from './continuum-mechanics/GlacierCrossSection';
import FEMConvergence from './continuum-mechanics/FEMConvergence';
import UnifiedMap from './continuum-mechanics/UnifiedMap';
import { exactBarDisplacement, solveBar } from '@/domain/simulation/fem-bar';
import type { SimulationComponentProps } from '@/shared/types/simulation';

// Stress-Strain Simulation (legacy, kept for backward compatibility)
function StressStrainSim({}: SimulationComponentProps) {
  const [params, setParams] = useState({
    E: 200, // Young's modulus, GPa
    alpha: 0.002,
    n: 5,
    maxStrain: 0.05, // 5%
    numPoints: 100,
  });
  const referenceStress = 0.25; // GPa
  // Bisection method to solve for sigma given epsilon
  const solveSigma = useCallback((epsilon: number, E: number, alpha: number, n: number): number => {
    if (epsilon === 0) return 0;
    let low = 0;
    let high = E * epsilon * 10; // upper bound
    let mid = 0;
    for (let i = 0; i < 100; i++) {
      mid = (low + high) / 2;
      const elastic = mid / E;
      const plastic = alpha * Math.pow(mid / referenceStress, n);
      const calcEpsilon = elastic + plastic;
      if (calcEpsilon < epsilon) {
        low = mid;
      } else {
        high = mid;
      }
    }
    return mid;
  }, []);

  const generateData = useMemo(() => {
    const { E, alpha, n, maxStrain, numPoints } = params;
    const epsilonValues: number[] = [];
    const linearSigma: number[] = [];
    const nonlinearSigma: number[] = [];

    for (let i = 0; i <= numPoints; i++) {
      const epsilon = (i / numPoints) * maxStrain;
      epsilonValues.push(epsilon);
      linearSigma.push(E * epsilon);
      nonlinearSigma.push(solveSigma(epsilon, E, alpha, n));
    }

    const data = [
      {
        type: 'scatter',
        mode: 'lines',
        x: epsilonValues,
        y: linearSigma,
        name: "Linear (Hooke's Law)",
        line: { color: swatch.blue },
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: epsilonValues,
        y: nonlinearSigma,
        name: 'Nonlinear (Ramberg-Osgood)',
        line: { color: swatch.red },
      },
    ];

    const layout = {
      title: { text: 'Stress-Strain Curve' },
      xaxis: { title: { text: 'Strain (\u03b5)' } },
      yaxis: { title: { text: 'Stress (\u03c3) [GPa]' } },
    };

    return { data, layout };
  }, [params, solveSigma]);

  return (
    <SimulationPanel title="Stress-Strain Simulation">
      <SimulationConfig>
        <div>
          <SimulationLabel>Young&apos;s Modulus (E) [GPa]: {params.E}</SimulationLabel>
          <Slider
            min={50}
            max={500}
            step={10}
            value={[params.E]}
            onValueChange={([v]) => setParams((p) => ({ ...p, E: v }))}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Hardening Coefficient (&alpha;): {params.alpha.toFixed(3)}
          </SimulationLabel>
          <Slider
            min={0.001}
            max={0.01}
            step={0.001}
            value={[params.alpha]}
            onValueChange={([v]) => setParams((p) => ({ ...p, alpha: v }))}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>Hardening Exponent (n): {params.n}</SimulationLabel>
          <Slider
            min={1}
            max={10}
            step={0.5}
            value={[params.n]}
            onValueChange={([v]) => setParams((p) => ({ ...p, n: v }))}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>Max Strain: {params.maxStrain.toFixed(3)}</SimulationLabel>
          <Slider
            min={0.01}
            max={0.1}
            step={0.005}
            value={[params.maxStrain]}
            onValueChange={([v]) => setParams((p) => ({ ...p, maxStrain: v }))}
            className="w-full"
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={generateData.data}
          layout={generateData.layout}
          style={{ width: '100%', height: 500 }}
        />
      </SimulationMain>
      <SimulationNote>
        <p>The linear curve follows Hooke&apos;s law: &sigma; = E&epsilon;</p>
        <p>
          The nonlinear curve uses the Ramberg-Osgood model: &epsilon; = &sigma;/E +
          &alpha;(&sigma;/&sigma;₀)ⁿ with &sigma;₀ = {referenceStress} GPa.
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}

function FEM1DBarSim({}: SimulationComponentProps) {
  const [ne, setNe] = useState(3);
  const [showBasis, setShowBasis] = useState(true);

  const fem = useMemo(() => solveBar(ne), [ne]);

  const data = useMemo(() => {
    const exactX = Array.from({ length: 200 }, (_, i) => i / 199);
    const traces: ChartTrace[] = [];
    const { x, u } = fem;

    // Each weighted hat ends at the next node except at the free tip.
    if (showBasis) {
      for (let i = 1; i < u.length; i++) {
        const isTip = i === u.length - 1;
        traces.push({
          x: x.slice(i - 1, i + 2),
          y: isTip ? [0, u[i]] : [0, u[i], 0],
          mode: 'lines',
          fill: 'tozeroy',
          fillcolor: tint(swatch.amber, 0.12),
          line: { color: tint(swatch.amber, 0.45), width: 1 },
          showlegend: false,
        });
      }
    }

    // Exact solution
    traces.push({
      x: exactX,
      y: exactX.map(exactBarDisplacement),
      mode: 'lines',
      line: { color: swatch.gray, width: 2, dash: 'dash' },
      name: 'Exact',
    });

    // FEM solution
    traces.push({
      x,
      y: u,
      mode: 'lines+markers',
      line: { color: swatch.blue, width: 2 },
      marker: { color: swatch.blue, size: 5 },
      name: 'FEM',
    });

    return traces;
  }, [fem, showBasis]);

  return (
    <SimulationPanel
      title="1D Bar Under Distributed Load"
      caption="Fixed at left, uniform body force. The exact displacement is a parabola. Linear elements approximate it with straight segments."
    >
      <SimulationSettings>
        <SimulationCheckbox
          checked={showBasis}
          onChange={setShowBasis}
          label="Show basis functions"
        />
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Elements: {ne}</SimulationLabel>
          <Slider
            min={1}
            max={16}
            value={[ne]}
            onValueChange={([v]) => setNe(v)}
            className="w-full"
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={data}
          layout={{
            xaxis: { title: { text: 'Position x' } },
            yaxis: { title: { text: 'Displacement u(x)' } },
          }}
          style={{ width: '100%', height: 400 }}
        />
      </SimulationMain>
    </SimulationPanel>
  );
}

export const CONTINUUM_MECHANICS_SIMULATIONS: Record<
  string,
  React.ComponentType<SimulationComponentProps>
> = {
  'stress-strain-sim': StressStrainSim,
  'fem-1d-bar-sim': FEM1DBarSim,
  'stress-strain-curve': StressStrainCurve,
  'mohr-circle': StressTensor,
  'elastic-wave': ElasticWave,
  'stress-tensor-diagram': StressTensorDiagram,
  'hookes-law-diagram': HookesLawDiagram,
  'density-fluctuations': DensityFluctuations,
  'averaging-volume': AveragingVolume,
  'deformation-grid': DeformationGrid,
  'ps-wave-animation': PSWaveAnimation,
  'archimedes-stability': ArchimedesStability,
  'bernoulli-streamline': BernoulliStreamline,
  'boundary-layer': BoundaryLayer,
  'poiseuille-vs-power-law': PoiseuilleVsPowerLaw,
  'dispersion-relation': DispersionRelation,
  'stokes-flow-demo': StokesFlowDemo,
  'glacier-cross-section': GlacierCrossSection,
  'fem-convergence': FEMConvergence,
  'unified-map': UnifiedMap,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { CONTINUUM_DESCRIPTIONS } from '@/lib/simulation-descriptions';
