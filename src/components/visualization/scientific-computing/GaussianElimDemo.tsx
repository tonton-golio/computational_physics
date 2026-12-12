'use client';

import { useState } from 'react';
import { SimulationMain } from '@/components/ui/simulation-main';
import {
  SimulationButton,
  SimulationPanel,
  SimulationSettings,
  SimulationResults,
} from '@/components/ui/simulation-panel';

// Keep the row operations exact so each intermediate matrix can be checked by hand.
const initial = [
  [0, 1, 2, 8],
  [2, 2, 1, 9],
  [1, 3, 1, 10],
];
const operations = [
  { label: 'Swap R₁ and R₂ to put the largest pivot first.', swap: 0 },
  { label: 'R₃ ← R₃ − ½ R₁', pivot: 0 },
  { label: 'Swap R₂ and R₃ to use the larger pivot.', swap: 1 },
  { label: 'R₃ ← R₃ − ½ R₂', pivot: 1 },
];

export default function GaussianElimDemo() {
  const [step, setStep] = useState(1);
  const activeRow = step === 0 ? -1 : (operations[step - 1].swap ?? 2);
  const rows = initial.map((row) => [...row]);
  for (const { swap, pivot } of operations.slice(0, step)) {
    if (swap !== undefined) {
      [rows[swap], rows[swap + 1]] = [rows[swap + 1], rows[swap]];
    } else {
      rows[2] = rows[2].map((value, i) => value - rows[pivot][i] / 2);
    }
  }

  return (
    <SimulationPanel
      title="Gaussian elimination"
      caption="Use partial pivoting to reduce the augmented matrix [A | b] to triangular form."
    >
      <SimulationSettings>
        <SimulationButton variant="secondary" disabled={!step} onClick={() => setStep(step - 1)}>
          Previous
        </SimulationButton>
        <SimulationButton disabled={step === operations.length} onClick={() => setStep(step + 1)}>
          Next row operation
        </SimulationButton>
        <SimulationButton variant="secondary" onClick={() => setStep(0)}>
          Reset
        </SimulationButton>
      </SimulationSettings>
      <SimulationMain>
        <table className="mx-auto w-full max-w-lg table-fixed text-center font-mono tabular-nums">
          <caption className="py-3 text-sm">
            Step {step} of {operations.length}
          </caption>
          <thead>
            <tr>
              {['x', 'y', 'z', 'b'].map((name) => (
                <th scope="col" key={name}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr
                key={i}
                className={
                  i === activeRow
                    ? 'bg-[var(--surface-2)] text-[var(--accent)]'
                    : ''
                }
              >
                {row.map((value, j) => (
                  <td
                    key={j}
                    className={j === 3 ? 'border-l border-[var(--border-strong)] py-4' : 'py-4'}
                  >
                    {value}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </SimulationMain>
      <SimulationResults>
        <p aria-live="polite">
          {operations[step - 1]?.label ?? 'The first pivot is zero. Exchange rows before dividing.'}
        </p>
        {step === operations.length && <p>Back substitution gives z = 3, y = 2 and x = 1.</p>}
      </SimulationResults>
    </SimulationPanel>
  );
}
