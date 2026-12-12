"use client";

import dynamic from 'next/dynamic';
import type { SimulationComponentProps } from '@/shared/types/simulation';


const WignerCoherent = dynamic(
  () => import('./quantum-optics/WignerCoherent'),
  { ssr: false }
);

const WignerNumberState = dynamic(
  () => import('./quantum-optics/WignerNumberState'),
  { ssr: false }
);

const WignerSqueezed = dynamic(
  () => import('./quantum-optics/WignerSqueezed'),
  { ssr: false }
);

const WignerCatState = dynamic(
  () => import('./quantum-optics/WignerCatState'),
  { ssr: false }
);

const PhaseSpaceStates = dynamic(
  () => import('./quantum-optics/PhaseSpaceStates'),
  { ssr: false }
);

const PhaseSpaceExplorer = dynamic(
  () => import('./quantum-optics/PhaseSpaceExplorer'),
  { ssr: false }
);

const JaynesCummingsRevival = dynamic(
  () => import('./quantum-optics/JaynesCummingsRevival'),
  { ssr: false }
);

const VacuumRabiOscillation = dynamic(
  () => import('./quantum-optics/VacuumRabiOscillation'),
  { ssr: false }
);

const TMSVEntanglement = dynamic(
  () => import('./quantum-optics/TMSVEntanglement'),
  { ssr: false }
);

const HomodyneTomography = dynamic(
  () => import('./quantum-optics/HomodyneTomography'),
  { ssr: false }
);

export const QUANTUM_OPTICS_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'wigner-coherent': WignerCoherent,
  'wigner-number-state': WignerNumberState,
  'wigner-squeezed': WignerSqueezed,
  'wigner-cat-state': WignerCatState,
  'phase-space-states': PhaseSpaceStates,
  'phase-space-explorer': PhaseSpaceExplorer,
  'jaynes-cummings-revival': JaynesCummingsRevival,
  'vacuum-rabi-oscillation': VacuumRabiOscillation,
  'tmsv-entanglement': TMSVEntanglement,
  'homodyne-tomography': HomodyneTomography,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { QUANTUM_DESCRIPTIONS } from "@/lib/simulation-descriptions";
