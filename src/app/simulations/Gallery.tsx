'use client';

import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import { SimulationHost } from '@/features/simulation/SimulationHost';
import { galleryGroups, plateNumber, plates } from '@/features/simulation/simulation-manifest';
import { SIMULATION_DESCRIPTIONS, simulationTitle } from '@/lib/simulation-descriptions';
import { TOPICS } from '@/lib/topic-config';
import { topicHref } from '@/lib/topic-navigation';
import { useState } from 'react';

// A few small line drawings introduce the index without loading any simulations.
const samples = ['percolation', 'applied-stats-sim-1', 'wigner-number-state', 'deformation-grid'];

function Illustration({ id }: { id: string }) {
  return (
    <svg viewBox="0 0 200 104" aria-hidden="true" fill="none" stroke="currentColor">
      {id === 'percolation' &&
        Array.from({ length: 216 }, (_, i) => {
          const col = i % 18;
          const row = Math.floor(i / 18);
          const path = [8, 8, 7, 7, 7, 8, 8, 9, 9, 9, 8, 8];
          const connected = col === path[row] || col === path[row - 1];
          if (!connected && (i * 13 + i * i * 7) % 31 > 16) return null;
          return (
            <rect
              key={i}
              x={29 + col * 8}
              y={5 + row * 8}
              width="6"
              height="6"
              stroke="none"
              fill={connected ? 'var(--flare)' : 'currentColor'}
            />
          );
        })}
      {id === 'applied-stats-sim-1' && (
        <>
          <path d="M12 92L188 12" stroke="var(--flare)" strokeWidth="2" />
          {Array.from({ length: 32 }, (_, i) => (
            <circle key={i} cx={22 + i * 5} cy={85 - 2.2 * i + ((i * i * 17) % 39) - 17} r="2.3" />
          ))}
        </>
      )}
      {id === 'wigner-number-state' &&
        Array.from({ length: 10 }, (_, i) => (
          <circle
            key={i}
            cx="100"
            cy="52"
            r={5 + 5 * i}
            stroke={i % 3 === 0 ? 'var(--flare)' : 'currentColor'}
            strokeWidth={i % 3 === 0 ? 3 : 1}
          />
        ))}
      {id === 'deformation-grid' && (
        <>
          <path d="M38 7H128V97H38Z" stroke="var(--flare)" strokeDasharray="3 3" />
          {Array.from({ length: 10 }, (_, i) => (
            <path key={i} d={`M${38 + i * 10} 97l34 -90 M${38 + (i * 34) / 9} ${97 - i * 10}h90`} />
          ))}
        </>
      )}
    </svg>
  );
}

function PlateLink({ id, illustrated = false }: { id: string; illustrated?: boolean }) {
  return (
    <Link
      href={`/simulations?id=${id}#player`}
      aria-label={`Plate ${plateNumber(id)} · ${simulationTitle(id)}`}
      prefetch={false}
      className="index-plate"
    >
      <figure>
        <div className="machine">
          Plate {plateNumber(id)} <span aria-hidden="true">↗</span>
        </div>
        {illustrated && <Illustration id={id} />}
        <figcaption>
          <strong>{simulationTitle(id)}</strong>
          {SIMULATION_DESCRIPTIONS[id]}
        </figcaption>
      </figure>
    </Link>
  );
}

export function Gallery() {
  const params = useSearchParams();
  const requested = params.get('id');
  const selected = requested === 'lu-decomposition' ? 'lu-decomp-demo' : requested;
  const position = plates.findIndex((item) => item.id === selected);
  const [query, setQuery] = useState('');
  const search = query.trim().toLowerCase();
  const matches = galleryGroups.map(({ title, ids }) => ({
    title,
    ids: ids.filter((id) =>
      `${title} ${simulationTitle(id)} ${SIMULATION_DESCRIPTIONS[id]}`
        .toLowerCase()
        .includes(search)
    ),
  }));

  const count = matches.reduce((n, group) => n + group.ids.length, 0);

  function show(nextId: string) {
    const url = new URL(window.location.href);
    url.searchParams.set('id', nextId);
    window.history.replaceState(null, '', url);
  }

  return (
    <>
      <div className="catalog-tools" id="player">
        <select
          className="catalog-search min-w-0 flex-1"
          aria-label="Choose a simulation"
          value={plates[position]?.id ?? ''}
          onChange={(event) => show(event.target.value)}
        >
          <option value="" disabled>
            Choose a simulation
          </option>
          {galleryGroups.map((group) => (
            <optgroup key={group.title} label={group.title}>
              {group.ids.map((key) => (
                <option key={key} value={key}>
                  {simulationTitle(key)}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        <div className="switch-group">
          <button
            type="button"
            aria-label="Previous simulation"
            onClick={() =>
              show(plates[(Math.max(0, position) + plates.length - 1) % plates.length].id)
            }
          >
            ←
          </button>
          <button
            type="button"
            aria-label="Next simulation"
            onClick={() => show(plates[(position + 1) % plates.length].id)}
          >
            →
          </button>
        </div>
      </div>
      {requested && position < 0 && (
        <p role="status">Unknown plate. Choose a simulation from the index below.</p>
      )}
      {position >= 0 && (
        <>
          <SimulationHost id={plates[position].id} key={plates[position].id} />
          <div className="flex flex-wrap justify-between mt-3">
            <Link href={topicHref(plates[position].topic)} className="reading-link">
              {TOPICS[plates[position].topic].title} lessons →
            </Link>
            <Link href="/simulations" className="reading-link">
              Close plate ×
            </Link>
          </div>
        </>
      )}
      <div className="gallery-index">
        {position < 0 && !search && (
          <section aria-label="Selected plates" className="plate-grid">
            {samples.map((id) => (
              <PlateLink key={id} id={id} illustrated />
            ))}
          </section>
        )}
        <div className="section-bar">
          <h2>Index of plates</h2>
          <input
            className="catalog-search"
            type="search"
            aria-label="Search plates"
            placeholder="Search plates"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <p role="status" className="machine">
          {count === 0 ? 'No matching plates.' : count === 1 ? '1 plate' : count + ' plates'}
        </p>
        {count === 0 && (
          <button type="button" className="reading-link" onClick={() => setQuery('')}>Clear search</button>
        )}
        {matches.map(
          ({ title, ids }) =>
            ids.length > 0 && (
              <section key={title} className="catalog-section">
                <h2>{title}</h2>
                <div className="plate-grid">
                  {ids.map((id) => (
                    <PlateLink key={id} id={id} />
                  ))}
                </div>
              </section>
            )
        )}
      </div>
    </>
  );
}
