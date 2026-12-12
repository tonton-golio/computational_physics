"use client";

import dynamic from 'next/dynamic';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const EigenTransformation = dynamic(
  () => import('./eigenvalue/EigenTransformation'),
  { ssr: false }
);

const PowerMethodAnimation = dynamic(
  () => import('./eigenvalue/PowerMethodAnimation'),
  { ssr: false }
);

const HermitianDemo = dynamic(
  () => import('./eigenvalue/HermitianDemo'),
  { ssr: false }
);

const InverseIterationDemo = dynamic(
  () => import('./eigenvalue/InverseIterationDemo'),
  { ssr: false }
);

const GershgorinCircles = dynamic(
  () => import('./eigenvalue/GershgorinCircles'),
  { ssr: false }
);

const ConvergenceComparison = dynamic(
  () => import('./eigenvalue/ConvergenceComparison'),
  { ssr: false }
);

const QRAlgorithmAnimation = dynamic(
  () => import('./eigenvalue/QRAlgorithmAnimation'),
  { ssr: false }
);

const RayleighQuotientSurface = dynamic(
  () => import('./eigenvalue/RayleighQuotientSurface'),
  { ssr: false }
);

const MatrixExponentialSimulation = dynamic(
  () => import('./eigenvalue/MatrixExponentialSimulation'),
  { ssr: false }
);

const CharacteristicPolynomial = dynamic(
  () => import('./eigenvalue/CharacteristicPolynomial'),
  { ssr: false }
);

export const EIGENVALUE_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'eigen-transformation': EigenTransformation,
  'power-method-animation': PowerMethodAnimation,
  'hermitian-demo': HermitianDemo,
  'inverse-iteration': InverseIterationDemo,
  'gershgorin-circles': GershgorinCircles,
  'convergence-comparison': ConvergenceComparison,
  'qr-algorithm-animation': QRAlgorithmAnimation,
  'rayleigh-convergence': RayleighQuotientSurface,
  'matrix-exponential': MatrixExponentialSimulation,
  'characteristic-polynomial': CharacteristicPolynomial,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { EIGEN_DESCRIPTIONS } from "@/lib/simulation-descriptions";

export { EIGEN_FIGURES } from "@/lib/figure-definitions";
