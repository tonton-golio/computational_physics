'use client';

import Link from 'next/link';
import { clamp } from '@/lib/math';
import { boundedPan, initialViewport, zoomAt } from './map-viewport';
import { useSearchParams } from 'next/navigation';
import { useEffect, useMemo, useRef, useState, useCallback } from 'react';
import { chapterNumber, topicHref, topicSections } from '@/lib/topic-navigation';
import { useTheme } from '@/lib/use-theme';
import { ExportPdfButton } from '@/components/content/ExportPdfButton';

export interface TopicsSearchEntry {
  routeSlug: string;
  topicId: string;
  meta: {
    title: string;
    description?: string;
  };
  lessons: Array<{
    slug: string;
    title: string;
    summary?: string;
  }>;
}

interface TopicsSearchGridProps {
  entries: TopicsSearchEntry[];
}

export function TopicCards({
  entries,
  expand = false,
}: TopicsSearchGridProps & { expand?: boolean }) {
  return (
    <div className="mt-5">
      {topicSections.map((section) => {
        const matches = section.topics.flatMap((id) =>
          entries.filter((entry) => entry.topicId === id)
        );
        if (!matches.length) return null;
        return (
          <section key={section.title} className="catalog-section">
            <h2>{section.title}</h2>
            <div className="chapter-list">
              {matches.map((entry) => (
                <div key={entry.routeSlug} className="catalog-card">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="machine chapter">
                        Chapter {String(chapterNumber(entry.topicId)).padStart(2, '0')}
                      </p>
                      <h3>
                        <Link href={topicHref(entry.routeSlug)} className="topic-title">
                          {entry.meta.title}
                        </Link>
                      </h3>
                      <p className="mt-2 text-[var(--text-muted)]">{entry.meta.description}</p>
                    </div>
                    <ExportPdfButton
                      topicId={entry.topicId}
                      topicTitle={entry.meta.title}
                      variant="compact"
                    />
                  </div>

                  <details
                    key={expand ? 'matches' : 'browse'}
                    open={expand ? true : undefined}
                    className="lesson-disclosure"
                  >
                    <summary>
                      {entry.lessons.length} {entry.lessons.length === 1 ? 'lesson' : 'lessons'}
                    </summary>
                    <div className="mt-2 grid">
                      {entry.lessons.map((lesson) => (
                        <Link
                          key={lesson.slug}
                          href={topicHref(entry.routeSlug, lesson.slug)}
                          title={lesson.summary}
                          className="lesson-row"
                        >
                          {lesson.title}
                        </Link>
                      ))}
                    </div>
                  </details>
                </div>
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}

interface PointCloudPoint {
  topicId: string;
  topicTitle: string;
  routeSlug: string;
  lessonSlug: string;
  lessonTitle: string;
  x: number;
  y: number;
}

interface PointCloudData {
  points: PointCloudPoint[];
}

const TOPIC_COLORS_DARK: Record<string, string> = {
  'quantum-optics': '#b392d6',
  'continuum-mechanics': '#7ba3d4',
  'inverse-problems': '#6db88a',
  'complex-physics': '#d4a373',
  'scientific-computing': '#5fb8c9',
  'online-reinforcement-learning': '#c98aab',
  'advanced-deep-learning': '#c9827e',
  'applied-statistics': '#c4b06a',
  'applied-machine-learning': '#8b8ec4',
  'dynamical-models': '#6aad9e',
};

const TOPIC_COLORS_LIGHT: Record<string, string> = {
  'quantum-optics': '#7b4db0',
  'continuum-mechanics': '#3d6fa8',
  'inverse-problems': '#2e8854',
  'complex-physics': '#b07838',
  'scientific-computing': '#2890a3',
  'online-reinforcement-learning': '#a8506e',
  'advanced-deep-learning': '#a84f4a',
  'applied-statistics': '#8a7a1e',
  'applied-machine-learning': '#5558a0',
  'dynamical-models': '#3a8672',
};

function topicColor(topicId: string, theme: 'light' | 'dark'): string {
  const palette = theme === 'light' ? TOPIC_COLORS_LIGHT : TOPIC_COLORS_DARK;
  return palette[topicId] ?? (theme === 'light' ? '#4a5568' : '#64748b');
}

function stableHash(input: string): number {
  let hash = 0;
  for (let i = 0; i < input.length; i += 1) {
    hash = (hash * 31 + input.charCodeAt(i)) >>> 0;
  }
  return hash;
}

function pointerDistance(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function TopicsSearchGrid({ entries }: TopicsSearchGridProps) {
  const searchParams = useSearchParams();
  const theme = useTheme();
  const [searchIndex, setSearchIndex] = useState<Record<string, string> | null>(null);
  const [indexError, setIndexError] = useState(false);
  const [pointCloudData, setPointCloudData] = useState<PointCloudData | null>(null);
  const [pointCloudError, setPointCloudError] = useState<string | null>(null);
  const [nearestTopicId, setNearestTopicId] = useState<string | null>(null);
  const [{ zoom, pan }, setViewport] = useState(initialViewport);
  const [dragStart, setDragStart] = useState<{
    x: number;
    y: number;
    panX: number;
    panY: number;
  } | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<{
    point: PointCloudPoint;
    x: number;
    y: number;
    above: boolean;
  } | null>(null);
  const cloudRef = useRef<HTMLDivElement | null>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchDistance = useRef<number | null>(null);

  const normalizedQuery = (searchParams.get('q') ?? '').trim().toLowerCase();
  const view = searchParams.get('view') === 'points' ? 'points' : 'boxes';

  const needsIndex = Boolean(normalizedQuery) && !searchIndex && !indexError;
  useEffect(() => {
    if (!needsIndex) return;
    const controller = new AbortController();
    fetch('/api/content/search-index', { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error('Search index unavailable');
        return response.json();
      })
      .then(setSearchIndex)
      .catch(() => {
        if (!controller.signal.aborted) setIndexError(true);
      });
    return () => controller.abort();
  }, [needsIndex]);

  function updateSearch(key: 'q' | 'view', value: string) {
    const url = new URL(window.location.href);
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
    window.history.replaceState(null, '', url);
  }

  useEffect(() => {
    if (view !== 'points') return;
    let active = true;
    async function loadPointCloud() {
      try {
        const response = await fetch('/data/topic-points.json');
        if (!response.ok) {
          throw new Error('Unable to load points data.');
        }
        const data = (await response.json()) as PointCloudData;
        if (!active) return;
        setPointCloudData(data);
        setPointCloudError(null);
      } catch (error) {
        if (!active) return;
        setPointCloudData(null);
        setPointCloudError(error instanceof Error ? error.message : 'Unable to load points data.');
      }
    }
    void loadPointCloud();
    return () => {
      active = false;
    };
  }, [view]);

  const lessonSummaryMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const entry of entries) {
      for (const lesson of entry.lessons) {
        if (lesson.summary) {
          map.set(`${entry.routeSlug}:${lesson.slug}`, lesson.summary);
        }
      }
    }
    return map;
  }, [entries]);

  const filteredEntries = useMemo(() => {
    if (!normalizedQuery) return entries;

    return entries
      .map((entry) => ({
        ...entry,
        lessons: entry.meta.title.toLowerCase().includes(normalizedQuery)
          ? entry.lessons
          : entry.lessons.filter((lesson) =>
              (
                searchIndex?.[`${entry.routeSlug}/${lesson.slug}`] ?? lesson.title.toLowerCase()
              ).includes(normalizedQuery)
            ),
      }))
      .filter((entry) => entry.lessons.length > 0);
  }, [entries, normalizedQuery, searchIndex]);

  const lessonMatchCount = useMemo(
    () => filteredEntries.reduce((count, entry) => count + entry.lessons.length, 0),
    [filteredEntries]
  );

  const filteredPoints = useMemo(() => {
    const lessons = new Map(
      filteredEntries.flatMap((entry) =>
        entry.lessons.map((lesson) => [`${entry.routeSlug}/${lesson.slug}`, lesson.title] as const)
      )
    );
    return (pointCloudData?.points ?? []).flatMap((point) => {
      const title = lessons.get(`${point.routeSlug}/${point.lessonSlug}`);
      return title ? [{ ...point, lessonTitle: title }] : [];
    });
  }, [pointCloudData, filteredEntries]);

  const plottedPoints = useMemo(
    () =>
      filteredPoints.map((point) => {
        const base = stableHash(`${point.topicId}:${point.lessonSlug}`);
        const jx = ((base & 1023) / 1023 - 0.5) * 0.04;
        const jy = (((base >> 10) & 1023) / 1023 - 0.5) * 0.04;
        const worldX = clamp(point.x + jx, 0.025, 0.975);
        const worldY = clamp(point.y + jy, 0.025, 0.975);
        return { ...point, worldX, worldY, hash: base };
      }),
    [filteredPoints]
  );

  const transformedPoints = useMemo(() => {
    return plottedPoints
      .map((point) => {
        const x = (point.worldX - 0.5) * zoom + 0.5 + pan.x;
        const y = (point.worldY - 0.5) * zoom + 0.5 + pan.y;
        return { ...point, tx: x, ty: y };
      })
      .filter((point) => point.tx >= 0 && point.tx <= 1 && point.ty >= 0 && point.ty <= 1)
      .sort((a, b) => a.hash - b.hash);
  }, [plottedPoints, zoom, pan.x, pan.y]);

  function resetView() {
    setViewport(initialViewport);
    setHoveredPoint(null);
    setNearestTopicId(null);
  }

  useEffect(() => {
    if (view !== 'points') return;
    resetView();
  }, [view, normalizedQuery]);

  const zoomFrom = useCallback((rect: DOMRect, x: number, y: number, factor: number) => {
    if (!rect.width || !rect.height) return;
    const cx = (x - rect.left) / rect.width;
    const cy = (y - rect.top) / rect.height;
    setViewport((prev) => zoomAt(prev, factor, cx, cy));
    setHoveredPoint(null);
  }, []);

  const handleWheel = useCallback(
    (event: WheelEvent) => {
      const container = cloudRef.current;
      if (!container || !event.deltaY) return;
      event.preventDefault();
      zoomFrom(
        container.getBoundingClientRect(),
        event.clientX,
        event.clientY,
        event.deltaY > 0 ? 1 / 1.1 : 1.1
      );
    },
    [zoomFrom]
  );

  useEffect(() => {
    const el = cloudRef.current;
    if (!el) return;
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [handleWheel, view]);

  const handlePointerDown = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      pointersRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (!(event.target as Element).closest('a, button'))
        event.currentTarget.setPointerCapture(event.pointerId);

      if (pointersRef.current.size === 1) {
        setDragStart({ x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y });
      } else if (pointersRef.current.size === 2) {
        // Start pinch
        setDragStart(null);
        const pts = Array.from(pointersRef.current.values());
        pinchDistance.current = pointerDistance(pts[0], pts[1]);
      }
    },
    [pan.x, pan.y]
  );

  const handlePointerMove = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      if (pointersRef.current.has(event.pointerId))
        pointersRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
      const container = cloudRef.current;
      if (!container) return;
      const rect = container.getBoundingClientRect();

      if (pointersRef.current.size === 2 && pinchDistance.current !== null) {
        const [a, b] = pointersRef.current.values();
        const distance = pointerDistance(a, b);
        if (pinchDistance.current && distance) {
          zoomFrom(rect, (a.x + b.x) / 2, (a.y + b.y) / 2, distance / pinchDistance.current);
        }
        pinchDistance.current = distance;
        return;
      }

      if (dragStart && pointersRef.current.size === 1) {
        const dx = (event.clientX - dragStart.x) / rect.width;
        const dy = (event.clientY - dragStart.y) / rect.height;
        setViewport((prev) => ({
          ...prev,
          pan: boundedPan(dragStart.panX + dx, dragStart.panY + dy),
        }));
        setHoveredPoint(null);
      }

      // Nearest topic tracking (for hover highlighting)
      if (pointersRef.current.size <= 1) {
        const mx = (event.clientX - rect.left) / rect.width;
        const my = (event.clientY - rect.top) / rect.height;
        let minDist = Infinity;
        let nearest: string | null = null;
        for (const p of transformedPoints) {
          const dist = Math.hypot(p.tx - mx, p.ty - my);
          if (dist < minDist) {
            minDist = dist;
            nearest = p.topicId;
          }
        }
        setNearestTopicId(minDist < 0.1 ? nearest : null);
      }
    },
    [dragStart, zoomFrom, transformedPoints]
  );

  const finishPointer = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(event.pointerId);
    if (pointersRef.current.size < 2) pinchDistance.current = null;
    if (!pointersRef.current.size) {
      setDragStart(null);
      if (event.type !== 'pointerup') {
        setHoveredPoint(null);
        setNearestTopicId(null);
      }
    }
  }, []);

  function showTooltip(anchor: HTMLAnchorElement, point: PointCloudPoint) {
    const rect = cloudRef.current?.getBoundingClientRect();
    if (!rect) return;
    const target = anchor.getBoundingClientRect();
    const x = target.left + target.width / 2 - rect.left;
    const y = target.top + target.height / 2 - rect.top;
    const above = y > rect.height / 2;
    setHoveredPoint({
      point,
      x: clamp(x - 140, 8, rect.width - 288),
      y: y + (above ? -15 : 15),
      above,
    });
  }

  return (
    <div>
      <div className="catalog-tools">
        <label className="min-w-0 flex-1">
          <span className="sr-only">Search topics and lessons</span>
          <input
            type="search"
            className="catalog-search"
            placeholder="Search topics and lessons"
            value={searchParams.get('q') ?? ''}
            onChange={(event) => updateSearch('q', event.target.value)}
          />
        </label>
        <div className="switch-group" role="group" aria-label="Topic view">
          <button
            type="button"
            aria-pressed={view === 'boxes'}
            onClick={() => updateSearch('view', '')}
          >
            List
          </button>
          <button
            type="button"
            aria-pressed={view === 'points'}
            onClick={() => updateSearch('view', 'points')}
          >
            Map
          </button>
        </div>
      </div>
      <p className="text-sm text-[var(--text-muted)]" role="status">
        {needsIndex
          ? 'Searching lesson text…'
          : normalizedQuery &&
            `${view === 'points' ? filteredPoints.length : lessonMatchCount} matching lessons`}
      </p>
      {indexError && normalizedQuery && (
        <p className="text-sm">
          Showing title matches.{' '}
          <button className="reading-link" onClick={() => setIndexError(false)}>
            Retry full-text search
          </button>
        </p>
      )}

      {view === 'points' ? (
        <div className="mt-3">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
            <span className="text-sm text-[var(--text-muted)]">
              {transformedPoints.length}/{filteredPoints.length} lessons · {zoom.toFixed(2)}×
            </span>
            <div className="switch-group">
              <button
                type="button"
                aria-label="Zoom out"
                disabled={zoom <= 0.8}
                onClick={() => setViewport((prev) => zoomAt(prev, 1 / 1.25))}
              >
                −
              </button>
              <button type="button" onClick={resetView}>
                Reset view
              </button>
              <button
                type="button"
                aria-label="Zoom in"
                disabled={zoom >= 4}
                onClick={() => setViewport((prev) => zoomAt(prev, 1.25))}
              >
                +
              </button>
            </div>
          </div>
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_16rem]">
            <div className="map-surface relative min-w-0 overflow-hidden border border-[var(--border-strong)] bg-[var(--surface-1)]">
              <div
                ref={cloudRef}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={finishPointer}
                onPointerCancel={finishPointer}
                onPointerLeave={finishPointer}
                className={`relative h-full w-full overflow-hidden ${
                  dragStart ? 'cursor-grabbing' : 'cursor-grab'
                }`}
                style={{ touchAction: 'none' }}
              >
                {pointCloudError ? (
                  <div className="absolute inset-x-6 top-6 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-1)] p-3 text-sm text-[var(--text-muted)]">
                    {pointCloudError}
                  </div>
                ) : !pointCloudData || pointCloudData.points.length === 0 ? (
                  <div className="absolute inset-x-6 top-6 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-1)] p-3 text-sm text-[var(--text-muted)]">
                    {pointCloudData
                      ? 'No lessons are available on the map.'
                      : 'Loading lesson map…'}
                  </div>
                ) : filteredPoints.length === 0 ? (
                  <div className="absolute inset-x-6 top-6 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-1)] p-3 text-sm text-[var(--text-muted)]">
                    No lessons match this search.
                  </div>
                ) : transformedPoints.length === 0 ? (
                  <div className="absolute inset-x-6 top-6 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-1)] p-3 text-sm text-[var(--text-muted)]">
                    <p>Pan or reset to see lessons.</p>
                  </div>
                ) : (
                  <>
                    {transformedPoints.map((point) => {
                      const isHighlighted = nearestTopicId === point.topicId;
                      const isDimmed = nearestTopicId !== null && !isHighlighted;
                      return (
                        <Link
                          key={`${point.topicId}:${point.lessonSlug}`}
                          href={topicHref(point.routeSlug, point.lessonSlug)}
                          onMouseEnter={(event) => showTooltip(event.currentTarget, point)}
                          onFocus={(event) => showTooltip(event.currentTarget, point)}
                          onBlur={() => setHoveredPoint(null)}
                          onMouseLeave={() => setHoveredPoint(null)}
                          className="absolute -translate-x-1/2 -translate-y-1/2 map-point"
                          style={{
                            left: `${point.tx * 100}%`,
                            top: `${point.ty * 100}%`,
                            color: topicColor(point.topicId, theme),
                            width: '44px',
                            height: '44px',
                            opacity: isDimmed ? 0.25 : 1,
                            zIndex: isHighlighted ? 15 : 5,
                            transition: 'opacity 0.15s ease',
                          }}
                          aria-label={`${point.topicTitle}: ${point.lessonTitle}`}
                        >
                          <span style={{ width: isHighlighted ? 13 : 10 }} />
                        </Link>
                      );
                    })}
                    {hoveredPoint ? (
                      <div
                        role="tooltip"
                        className="pointer-events-none absolute z-30 w-[280px] max-w-[calc(100%-1rem)] rounded-md border border-[var(--border-strong)] bg-[var(--surface-1)] px-2 py-1.5 text-[11px] shadow-md"
                        style={{
                          left: hoveredPoint.x,
                          top: hoveredPoint.y,
                          transform: hoveredPoint.above ? 'translateY(-100%)' : undefined,
                        }}
                      >
                        <p className="font-semibold text-[var(--text-strong)]">
                          {hoveredPoint.point.lessonTitle}
                        </p>
                        <p className="text-xs text-[var(--text-muted)]">
                          {hoveredPoint.point.topicTitle}
                        </p>
                        {lessonSummaryMap.get(
                          `${hoveredPoint.point.routeSlug}:${hoveredPoint.point.lessonSlug}`
                        ) && (
                          <p className="mt-1 text-xs leading-tight text-[var(--text-soft)]">
                            {lessonSummaryMap.get(
                              `${hoveredPoint.point.routeSlug}:${hoveredPoint.point.lessonSlug}`
                            )}
                          </p>
                        )}
                      </div>
                    ) : null}
                  </>
                )}
              </div>
            </div>
            <nav
              aria-label="Map topics"
              className="grid grid-cols-2 content-start gap-x-3 lg:grid-cols-1"
            >
              {filteredEntries.map(({ topicId, routeSlug, meta }) => (
                <Link
                  key={topicId}
                  href={topicHref(routeSlug)}
                  className="flex min-h-11 items-center gap-2 border-b border-[var(--border)] py-2 text-sm leading-tight hover:underline"
                  onMouseEnter={() => setNearestTopicId(topicId)}
                  onMouseLeave={() => setNearestTopicId(null)}
                  onFocus={() => setNearestTopicId(topicId)}
                  onBlur={() => setNearestTopicId(null)}
                >
                  <span
                    aria-hidden="true"
                    className="size-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: topicColor(topicId, theme) }}
                  />
                  <span className={nearestTopicId === topicId ? 'underline' : ''}>
                    {meta.title}
                  </span>
                </Link>
              ))}
            </nav>
          </div>
        </div>
      ) : filteredEntries.length === 0 ? (
        <div className="mx-3 sm:mx-6 mt-4 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-1)] p-6 text-center text-sm text-[var(--text-muted)]">
          No lessons match this search.
        </div>
      ) : (
        <TopicCards entries={filteredEntries} expand={Boolean(normalizedQuery)} />
      )}
    </div>
  );
}
