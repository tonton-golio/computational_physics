import Link from 'next/link';
import type { ReactNode } from 'react';
import { plateNumber } from '@/features/simulation/simulation-manifest';
import { SIMULATION_DESCRIPTIONS, simulationTitle } from '@/lib/simulation-descriptions';

// The same four plates introduce the book and its gallery. Draw them at icon
// scale so neither index needs a running simulation or a raster thumbnail.
const experiments = [
  {
    id: 'percolation',
    icon: (
      <g strokeWidth="6" strokeDasharray="6 4">
        <path d="M23 8h6 M73 8h16 M13 18h16 M83 18h16 M23 28h6 M73 28h16 M13 38h26 M93 38h6 M23 48h6 M83 48h16 M13 58h16 M73 58h16 M23 68h6 M73 68h6" />
        <path
          stroke="var(--flare)"
          d="M53 8h6 M43 18h16 M43 28h16 M53 38h16 M53 48h16 M43 58h16 M43 68h6"
        />
      </g>
    ),
  },
  {
    id: 'applied-stats-sim-1',
    icon: (
      <>
        <path d="M9 61L103 14" stroke="var(--flare)" />
        {[
          [14, 48],
          [20, 59],
          [29, 40],
          [34, 53],
          [42, 46],
          [46, 30],
          [54, 41],
          [62, 21],
          [70, 32],
          [77, 15],
          [84, 29],
          [91, 12],
          [99, 21],
        ].map(([x, y]) => (
          <circle key={x} cx={x} cy={y} r="2.6" />
        ))}
      </>
    ),
  },
  {
    id: 'wigner-number-state',
    icon: Array.from({ length: 6 }, (_, i) => (
      <circle
        key={i}
        cx="56"
        cy="38"
        r={4 + 6 * i}
        stroke={i % 2 ? 'currentColor' : 'var(--flare)'}
      />
    )),
  },
  {
    id: 'deformation-grid',
    icon: (
      <>
        <path d="M14 68V8H74V68" stroke="var(--flare)" strokeDasharray="3 3" />
        <path d="M14 68l24-60h60L74 68ZM26 68l24-60M38 68l24-60M50 68l24-60M62 68l24-60M18.8 56h60M23.6 44h60M28.4 32h60M33.2 20h60" />
      </>
    ),
  },
];

export function PlateLink({
  id,
  icon,
  compact,
}: {
  id: string;
  icon?: ReactNode;
  compact?: boolean;
}) {
  const title = simulationTitle(id);
  const number = plateNumber(id);
  return (
    <Link
      href={`/simulations?id=${id}#player`}
      aria-label={`Plate ${number} · ${title}`}
      prefetch={false}
      className="index-plate"
    >
      <figure>
        <div className="machine">
          Plate {number} <span aria-hidden="true">↗</span>
        </div>
        {icon && (
          <svg
            viewBox="0 0 112 76"
            aria-hidden="true"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
          >
            {icon}
          </svg>
        )}
        <figcaption>
          <strong>{title}</strong>
          {!compact && SIMULATION_DESCRIPTIONS[id]}
        </figcaption>
      </figure>
    </Link>
  );
}

export function FeaturedSimulations({ gallery = false }: { gallery?: boolean }) {
  return (
    <section
      aria-label={gallery ? 'Selected plates' : undefined}
      aria-labelledby={gallery ? undefined : 'experiments-title'}
    >
      {!gallery && (
        <div className="section-bar">
          <h2 id="experiments-title">Featured experiments</h2>
        </div>
      )}
      <div className="plate-grid">
        {experiments.map(({ id, icon }) => (
          <PlateLink key={id} id={id} icon={icon} compact={!gallery} />
        ))}
      </div>
    </section>
  );
}
