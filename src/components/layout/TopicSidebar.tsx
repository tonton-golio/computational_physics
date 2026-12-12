import Link from "next/link";
import { ExportPdfButton } from "@/components/content/ExportPdfButton";
import { chapterNumber, topicHref } from "@/lib/topic-navigation";

interface TopicSidebarProps {
  routeSlug: string;
  topicMeta: { title: string; description: string };
  topicId: string;
  lessons: Array<{ slug: string; title: string; summary?: string }>;
  activeSlug?: string;
}

export function TopicSidebar({ routeSlug, topicMeta, topicId, lessons, activeSlug }: TopicSidebarProps) {
  return (
    <aside className="contents-rail h-fit">
      <div className="border-b border-[var(--border-strong)] pb-3">
        <div className="machine chapter">Ch. {chapterNumber(topicId)} / {lessons.length} lessons</div>
        <Link href={topicHref(routeSlug)} className="mt-2 block font-serif text-2xl text-[var(--text-strong)] hover:text-[var(--accent)] transition">{topicMeta.title}</Link>
        <p className="mt-2 text-sm text-[var(--text-muted)]">{topicMeta.description}</p>
        <ExportPdfButton topicId={topicId} topicTitle={topicMeta.title} />
      </div>

      <nav aria-label="Lessons in this topic" className="mt-4 text-sm">
        {lessons.map((entry, index) => {
          const active = entry.slug === activeSlug;
          return (
            <Link
              key={entry.slug}
              href={topicHref(routeSlug, entry.slug)}
              aria-current={active ? "page" : undefined}
              title={entry.summary}
              className={`flex items-baseline gap-2 border-l-2 px-2 py-2 transition ${
                active
                  ? "border-[var(--flare)] bg-[var(--surface-2)] text-[var(--accent-strong)]"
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
