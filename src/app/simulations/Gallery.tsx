'use client';

import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import { SimulationHost } from '@/features/simulation/SimulationHost';
import { galleryGroups, plates } from '@/features/simulation/simulation-manifest';
import { SIMULATION_DESCRIPTIONS, simulationTitle } from '@/lib/simulation-descriptions';
import { TOPICS } from '@/lib/topic-config';
import { topicHref } from '@/lib/topic-navigation';
import { useState } from 'react';
import { FeaturedSimulations, PlateLink } from '@/components/landing/FeaturedSimulations';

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
        {position < 0 && !search && <FeaturedSimulations gallery />}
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
