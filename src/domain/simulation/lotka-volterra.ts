import { bisect } from '@/lib/math';
import type { LotkaVolterraParams, LotkaVolterraResult } from '@/shared/types/simulation';

type Rates = Pick<LotkaVolterraParams, 'alpha' | 'beta' | 'gamma' | 'delta'>;
type State = [number, number];

function growthRates(x: number, y: number, p: Rates): State {
  return [p.alpha - p.beta * y, p.delta * x - p.gamma];
}

export function populationChange(x: number, y: number, p: Rates): State {
  const [a, b] = growthRates(x, y, p);
  return [a * x, b * y];
}

/** Integrate log ratios with RK4 so coarse steps cannot produce negative populations. */
export function solveLotkaVolterra(params: LotkaVolterraParams): LotkaVolterraResult {
  const { x0, y0, dt, steps } = params;
  const t: number[] = [];
  const x: number[] = [];
  const y: number[] = [];
  if (x0 === 0 || y0 === 0) {
    // Each axis is invariant. The surviving population changes exponentially.
    for (let i = 0; i < steps; i++) {
      const prey = x0 ? x0 * Math.exp(params.alpha * i * dt) : 0;
      if (!Number.isFinite(prey)) break;
      t.push(i * dt);
      x.push(prey);
      y.push(y0 * Math.exp(-params.gamma * i * dt));
    }
    return { t, x, y };
  }
  let u = 0;
  let v = 0;
  const rate = (a: number, b: number) => growthRates(x0 * Math.exp(a), y0 * Math.exp(b), params);

  for (let i = 0; i < steps; i++) {
    const prey = x0 * Math.exp(u);
    const predators = y0 * Math.exp(v);
    // With no predation the model can grow beyond floating-point range.
    if (!Number.isFinite(prey + predators) || prey === 0 || predators === 0) break;
    t.push(i * dt);
    x.push(prey);
    y.push(predators);
    const [a, b] = growthRates(prey, predators, params);
    const [c, d] = rate(u + (a * dt) / 2, v + (b * dt) / 2);
    const [e, f] = rate(u + (c * dt) / 2, v + (d * dt) / 2);
    const [g, h] = rate(u + e * dt, v + f * dt);
    u += ((a + 2 * c + 2 * e + g) * dt) / 6;
    v += ((b + 2 * d + 2 * f + h) * dt) / 6;
  }
  return { t, x, y };
}

// For u = log(x/x*) and v = log(y/y*), γ F(u) + α F(v) is constant.
// At each turning point the other population crosses its equilibrium.
function potential(z: number) {
  return Math.expm1(z) - z;
}

function turningPoints(center: number, energy: number): State {
  const residual = (z: number) => potential(z) - energy;
  const lo = bisect(residual, -energy - 1, 0);
  const hi = bisect(residual, 0, 2 * Math.log1p(energy) + 1);
  return [center * Math.exp(lo), center * Math.exp(hi)];
}

export function orbitBounds({
  alpha,
  beta,
  gamma,
  delta,
  x0,
  y0,
}: Omit<LotkaVolterraParams, 'dt' | 'steps'>) {
  if (Math.min(alpha, beta, gamma, delta, x0, y0) <= 0) return null;
  const xStar = gamma / delta;
  const yStar = alpha / beta;
  const energy = gamma * potential(Math.log(x0 / xStar)) + alpha * potential(Math.log(y0 / yStar));
  const [minX, maxX] = turningPoints(xStar, energy / gamma);
  const [minY, maxY] = turningPoints(yStar, energy / alpha);
  return { minX, maxX, minY, maxY };
}
