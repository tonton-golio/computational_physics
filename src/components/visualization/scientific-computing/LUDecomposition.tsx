'use client';

import { useState, useMemo, useCallback } from 'react';
import { traceLU, solveLU, matVecMul } from '@/domain/simulation/linear-algebra';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationMain,
  SimulationResults,
  SimulationButton,
  CanvasHeatmap,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

type Matrix = number[][];

const initialMatrix = [
  [1, 4, 12],
  [5, 4, 2],
  [9, 5, 67],
];
const initialRhs = [1, 2, 3];

function formatNum(n: number) {
  if (n !== 0 && (Math.abs(n) < 0.001 || Math.abs(n) >= 1e5)) return n.toExponential(2);
  return Number(n.toFixed(3)).toString();
}

function explain({ action, U }: ReturnType<typeof traceLU>[number]) {
  switch (action.kind) {
    case 'start':
      return 'Start with U = A and L = I.';
    case 'done':
      return 'Factorization complete. Multiply L by U to recover A.';
    case 'blocked':
      return 'Elimination stops at pivot ' + (action.column + 1) + '.';
    case 'multiplier': {
      const { row, column, factor } = action;
      return `L[${row + 1}, ${column + 1}] = ${formatNum(U[row][column])} / ${formatNum(U[column][column])} = ${formatNum(factor)}`;
    }
    case 'eliminate':
      return `Row ${action.row + 1} ← Row ${action.row + 1} − (${formatNum(action.factor)}) × Row ${action.column + 1}`;
  }
}

export default function LUDecomposition({}: SimulationComponentProps) {
  const [matrixInput, setMatrixInput] = useState(initialMatrix);
  const [rhsInput, setRhsInput] = useState(initialRhs);
  const [currentStep, setCurrentStep] = useState(0);
  const [showSolve, setShowSolve] = useState(false);

  const luSteps = useMemo(() => traceLU(matrixInput), [matrixInput]);
  const finalStep = luSteps[luSteps.length - 1];
  const blocked = finalStep.action.kind === 'blocked';
  const solveResult = showSolve ? solveLU(finalStep, rhsInput) : null;

  const step = luSteps[Math.min(currentStep, luSteps.length - 1)];

  const handleNextStep = useCallback(() => {
    setCurrentStep((prev) => Math.min(prev + 1, luSteps.length - 1));
  }, [luSteps.length]);

  const handlePrevStep = useCallback(() => {
    setShowSolve(false);
    setCurrentStep((prev) => Math.max(prev - 1, 0));
  }, []);

  const handleResetMatrix = useCallback(() => {
    setMatrixInput(initialMatrix);
    setRhsInput(initialRhs);
    setCurrentStep(0);
    setShowSolve(false);
  }, []);

  // Heatmap data for L and U
  const makeHeatmap = useCallback((mat: Matrix, title: string, colorscale: string) => {
    const n = mat.length;
    const annotations = mat.flatMap((row, i) =>
      row.map((val, j) => ({
        x: j,
        y: i,
        text: formatNum(val),
        showarrow: false,
        font: { size: 13 },
      }))
    );

    return {
      data: [
        {
          z: mat,
          type: 'heatmap' as const,
          colorscale,
          showscale: false,
          x: Array.from({ length: n }, (_, i) => i),
          y: Array.from({ length: n }, (_, i) => i),
        },
      ],
      layout: {
        margin: { t: 35, r: 10, b: 10, l: 10 },
        title: { text: title, font: { size: 14 } },
        xaxis: { showticklabels: false, ticks: '' as const, showgrid: false },
        yaxis: {
          showticklabels: false,
          ticks: '' as const,
          showgrid: false,
          autorange: 'reversed' as const,
          scaleanchor: 'x',
        },
        annotations,
        height: 300,
      },
    };
  }, []);

  const lHeatmap = useMemo(() => makeHeatmap(step.L, 'L (Lower)', 'Blues'), [step.L, makeHeatmap]);
  const uHeatmap = useMemo(() => makeHeatmap(step.U, 'U (Upper)', 'Reds'), [step.U, makeHeatmap]);

  return (
    <SimulationPanel
      title="LU Decomposition"
      caption="Step through the LU factorization to see how each elimination creates an entry in L while zeroing the corresponding entry in U. Then solve Ax = b via forward and backward substitution."
    >
      <SimulationSettings>
        {/* Matrix input */}
        <div className="flex flex-wrap gap-6 items-start">
          <div>
            <div className="text-sm text-[var(--text-muted)] mb-2">Matrix A:</div>
            <div className="grid grid-cols-3 gap-1">
              {matrixInput.map((row, i) =>
                row.map((val, j) => (
                  <input
                    aria-label={`Matrix A, row ${i + 1}, column ${j + 1}`}
                    key={`${i}-${j}`}
                    type="number"
                    step="1"
                    value={val}
                    onChange={(e) => {
                      const newM = matrixInput.map((r) => [...r]);
                      newM[i][j] = parseFloat(e.target.value) || 0;
                      setMatrixInput(newM);
                      setCurrentStep(0);
                      setShowSolve(false);
                    }}
                    className="w-16 px-2 py-1 bg-[var(--surface-1)] rounded text-[var(--text-strong)] text-center text-sm"
                  />
                ))
              )}
            </div>
          </div>
          <div>
            <div className="text-sm text-[var(--text-muted)] mb-2">RHS b:</div>
            <div className="grid grid-cols-1 gap-1">
              {rhsInput.map((val, i) => (
                <input
                  aria-label={`Right-hand side, row ${i + 1}`}
                  key={i}
                  type="number"
                  step="1"
                  value={val}
                  onChange={(e) => {
                    const newB = [...rhsInput];
                    newB[i] = parseFloat(e.target.value) || 0;
                    setRhsInput(newB);
                    setShowSolve(false);
                  }}
                  className="w-16 px-2 py-1 bg-[var(--surface-1)] rounded text-[var(--text-strong)] text-center text-sm"
                />
              ))}
            </div>
          </div>
        </div>

        {/* Controls */}
        <div className="flex flex-wrap gap-3">
          <SimulationButton
            variant="secondary"
            onClick={handlePrevStep}
            disabled={currentStep === 0}
          >
            Previous
          </SimulationButton>
          <SimulationButton
            variant="primary"
            onClick={handleNextStep}
            disabled={currentStep >= luSteps.length - 1}
          >
            Next Step
          </SimulationButton>
          <SimulationButton variant="primary" onClick={() => setCurrentStep(luSteps.length - 1)}>
            Skip to End
          </SimulationButton>
          <SimulationButton
            variant="primary"
            disabled={blocked}
            onClick={() => {
              setShowSolve(true);
              setCurrentStep(luSteps.length - 1);
            }}
          >
            Solve Ax = b
          </SimulationButton>
          <SimulationButton variant="secondary" onClick={handleResetMatrix}>
            Reset
          </SimulationButton>
        </div>
        {blocked && (
          <p role="status">
            A zero or numerically small pivot prevents this unpivoted solve. Try exchanging rows of
            A and b together, or check for dependent rows.
          </p>
        )}
      </SimulationSettings>

      <SimulationMain>
        {/* LU Heatmaps */}
        <div className="grid grid-cols-2 gap-4">
          <CanvasHeatmap data={lHeatmap.data} layout={lHeatmap.layout} />
          <CanvasHeatmap data={uHeatmap.data} layout={uHeatmap.layout} />
        </div>
      </SimulationMain>

      <SimulationResults>
        {/* Step description */}
        <div className="bg-[var(--surface-1)] rounded-lg p-4">
          <div className="text-sm text-[var(--text-muted)] mb-1">
            Step {currentStep + 1} / {luSteps.length}
          </div>
          <div className="text-[var(--text-strong)] font-mono text-sm">{explain(step)}</div>
        </div>

        {/* Solve result */}
        {solveResult && (
          <div className="space-y-3">
            <div className="bg-[var(--surface-2)] rounded-lg p-4 space-y-2">
              <div className="text-sm text-[var(--text-muted)] font-semibold">
                Forward Substitution (Ly = b):
              </div>
              {solveResult.forward.map((sum, i) => (
                <div key={i} className="text-xs font-mono text-[var(--sim-blue)]">
                  y[{i + 1}] = {formatNum(rhsInput[i])} − ({formatNum(sum)}) ={' '}
                  {formatNum(solveResult.y[i])}
                </div>
              ))}
              <div className="text-sm text-[var(--text-strong)] mt-2">
                y = [{solveResult.y.map((v) => formatNum(v)).join(', ')}]
              </div>
            </div>

            <div className="bg-[var(--surface-2)] rounded-lg p-4 space-y-2">
              <div className="text-sm text-[var(--text-muted)] font-semibold">
                Backward Substitution (Ux = y):
              </div>
              {solveResult.backward
                .map((sum, i) => (
                  <div key={i} className="text-xs font-mono text-[var(--sim-green)]">
                    x[{i + 1}] = ({formatNum(solveResult.y[i])} − ({formatNum(sum)})) /{' '}
                    {formatNum(finalStep.U[i][i])} = {formatNum(solveResult.x[i])}
                  </div>
                ))
                .reverse()}
              <div className="text-sm text-[var(--text-strong)] mt-2">
                x = [{solveResult.x.map((v) => formatNum(v)).join(', ')}]
              </div>
            </div>

            <div className="bg-[var(--surface-2)] rounded-lg p-4">
              <div className="text-sm text-[var(--text-muted)] font-semibold">
                Verification: Ax ={' '}
              </div>
              <div className="text-sm text-[var(--sim-amber)] font-mono">
                [{matVecMul(matrixInput, solveResult.x).map(formatNum).join(', ')}]
              </div>
              <div className="text-sm text-[var(--text-muted)]">
                b = [{rhsInput.map((v) => formatNum(v)).join(', ')}]
              </div>
            </div>
          </div>
        )}
      </SimulationResults>
    </SimulationPanel>
  );
}
