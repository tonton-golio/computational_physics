import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { MarkdownContent } from "@/components/content/MarkdownContent";
import { CollapsibleTopicLayout } from "@/components/layout/CollapsibleTopicLayout";
import { TopicSidebar } from "@/components/layout/TopicSidebar";
import { TOPICS } from "@/lib/topic-config";
import { getTopicLesson } from "@/features/content/content-gateway";
import { chapterNumber, resolveTopicRoute, topicHref, TOPIC_ROUTES } from "@/lib/topic-navigation";
import { isLandingPage, getLessonsForTopic, getLessonSummary } from "@/features/content/topic-lessons";

interface LessonPageProps {
  params: Promise<{ topic: string; slug: string }>;
}

export async function generateMetadata({ params }: LessonPageProps): Promise<Metadata> {
  const { topic, slug } = await params;
  const route = resolveTopicRoute(topic);
  if (!route) return { title: "Not found" };

  const topicMeta = TOPICS[route.topicId];
  const lesson = await getTopicLesson(route.topicId, slug);
  const title = lesson?.title ?? slug;
  const summary = getLessonSummary(route.topicId, slug);

  return {
    title: `${title} · ${topicMeta.title}`,
    description: summary ?? topicMeta.description,
    alternates: { canonical: topicHref(route.routeSlug, isLandingPage(slug) ? undefined : slug) },
    openGraph: {
      title: `${title} · ${topicMeta.title}`,
      description: summary ?? topicMeta.description,
    },
  };
}

export function generateStaticParams() {
  return TOPIC_ROUTES.flatMap((topic) =>
    getLessonsForTopic(topic.topicId).map((lesson) => ({
      topic: topic.routeSlug,
      slug: lesson.slug,
    }))
  );
}

export default async function LessonPage({ params }: LessonPageProps) {
  const { topic, slug } = await params;
  const route = resolveTopicRoute(topic);
  if (!route) notFound();

  const topicMeta = TOPICS[route.topicId];
  const lessons = getLessonsForTopic(route.topicId).filter((l) => !isLandingPage(l.slug));
  const lesson = await getTopicLesson(route.topicId, slug);
  if (!lesson) notFound();

  const position = lessons.findIndex(entry => entry.slug === lesson.slug);
  const previous = lessons[position - 1];
  const next = lessons[position + 1];

  const chapter = chapterNumber(route.topicId);
  const section = position >= 0 ? `${chapter}.${position + 1}` : String(chapter);

  return (
    <div className="page-shell reader-page">
      <CollapsibleTopicLayout
        sidebar={
          <TopicSidebar
            routeSlug={route.routeSlug}
            topicMeta={topicMeta}
            topicId={route.topicId}
            lessons={lessons}
            activeSlug={lesson.slug}
          />
        }
      >
        <article className="reader-article">
          <nav aria-label="Breadcrumb" className="breadcrumbs">
            <span className="chapter">§ {section}</span>
            <Link href="/topics" className="text-xs text-[var(--accent)] hover:text-[var(--accent-strong)]">
              Topics
            </Link>
            <span className="text-xs text-[var(--text-soft)]">/</span>
            <Link href={topicHref(route.routeSlug)} className="text-xs text-[var(--accent)] hover:text-[var(--accent-strong)]">
              {topicMeta.title}
            </Link>
            <span className="position-divider text-xs text-[var(--text-soft)]">/</span>
            <span className="lesson-position text-xs text-[var(--text-strong)]">{position >= 0 ? `Lesson ${position + 1} of ${lessons.length}` : "Overview"}</span>
          </nav>
          <MarkdownContent content={lesson.content} section={section} summary={getLessonSummary(route.topicId, slug)} />
          <nav className="lesson-next" aria-label="Lesson navigation">
            <Link className="reading-link" href={topicHref(route.routeSlug, previous?.slug)}>
              <small>← {previous ? "Previous" : "Overview"}</small>
              {previous?.title ?? topicMeta.title}
            </Link>
            <Link className="reading-link" href={next ? topicHref(route.routeSlug, next.slug) : "/topics"}>
              <small>{next ? "Next" : "Browse"} →</small>
              {next?.title ?? "All topics"}
            </Link>
          </nav>
        </article>
      </CollapsibleTopicLayout>
    </div>
  );
}
