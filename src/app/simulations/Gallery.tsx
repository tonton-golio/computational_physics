"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { SimulationHost } from "@/features/simulation/SimulationHost";
import { simulationGroups } from "@/features/simulation/simulation-manifest";
import { simulationTitle } from "@/lib/simulation-descriptions";
import { TOPICS } from "@/lib/topic-config";
import { topicHref } from "@/lib/topic-navigation";

// Both LU ids resolve to the same component. Show one choice in the gallery.
const groups = simulationGroups.map((group) => ({
  ...group,
  ids: group.ids.filter((id) => id !== "lu-decomposition"),
}));
const experiments = groups.flatMap((group) => group.ids.map((id) => ({ id, topic: group.topic })));

export function Gallery() {
  const params = useSearchParams();
  const requested = params.get("id");
  const selected = requested === "lu-decomposition" ? "lu-decomp-demo" : requested;
  const index = experiments.findIndex((item) => item.id === selected);
  const position = index >= 0 ? index : experiments.findIndex((item) => item.id === "percolation");
  const { id, topic } = experiments[position];

  function show(nextId: string) {
    const url = new URL(window.location.href);
    url.searchParams.set("id", nextId);
    window.history.replaceState(null, "", url);
  }

  return (
    <>
      <div className="catalog-tools">
        <select
          className="catalog-search min-w-0 flex-1"
          aria-label="Choose a simulation"
          value={id}
          onChange={(event) => show(event.target.value)}
        >
          {groups.map((group) => (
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
            onClick={() => show(experiments[(position + experiments.length - 1) % experiments.length].id)}
          >
            ←
          </button>
          <button
            type="button"
            aria-label="Next simulation"
            onClick={() => show(experiments[(position + 1) % experiments.length].id)}
          >
            →
          </button>
        </div>
      </div>
      <SimulationHost id={id} key={id} />
      <Link href={topicHref(topic)} className="reading-link mt-5 inline-block">
        {TOPICS[topic].title} lessons →
      </Link>
    </>
  );
}
