import Link from "next/link";
import { ExportPdfButton } from "@/components/content/ExportPdfButton";
import { topicHref } from "@/lib/topic-navigation";

interface TopicSidebarProps {
  routeSlug: string;
  topicMeta: { title: string; description: string };
  topicId: string;
  lessons: Array<{ slug: string; title: string; summary?: string }>;
  activeSlug?: string;
}

export function TopicSidebar({ routeSlug, topicMeta, topicId, lessons, activeSlug }: TopicSidebarProps) {
  return (
    <aside className="h-fit p-3">
      <div className="border-b border-[var(--border-strong)] pb-3">
        <div className="text-[11px] uppercase tracking-[0.18em] text-[var(--accent)]">{lessons.length} lessons</div>
        <Link href={topicHref(routeSlug)} className="mt-1 block text-lg font-semibold text-[var(--text-strong)] hover:text-[var(--accent)] transition">{topicMeta.title}</Link>
        <p className="mt-2 text-xs text-[var(--text-muted)]">{topicMeta.description}</p>
        <ExportPdfButton topicId={topicId} topicTitle={topicMeta.title} />
      </div>

      <nav aria-label="Lessons in this topic" className="mt-4 space-y-1 text-sm">
        {lessons.map((entry, index) => {
          const active = entry.slug === activeSlug;
          return (
            <Link
              key={entry.slug}
              href={topicHref(routeSlug, entry.slug)}
              aria-current={active ? "page" : undefined}
              title={entry.summary}
              className={`flex gap-2 rounded-md border px-2 py-2 transition ${
                active
                  ? "border-[var(--accent)] bg-[var(--surface-3)] text-[var(--accent-strong)]"
                  : "border-transparent text-[var(--text-muted)] hover:border-[var(--border-strong)] hover:bg-[var(--surface-2)] hover:text-[var(--text-strong)]"
              }`}
            >
              <span aria-hidden="true" className="font-mono text-xs leading-5 text-[var(--text-soft)]">{String(index + 1).padStart(2, "0")}</span>
              {entry.title}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
