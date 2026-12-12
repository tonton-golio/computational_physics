import type { Metadata } from "next";
import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { MarkdownContent } from "@/components/content/MarkdownContent";
import { CollapsibleTopicLayout } from "@/components/layout/CollapsibleTopicLayout";
import { TopicSidebar } from "@/components/layout/TopicSidebar";
import { SimulationHost } from "@/features/simulation/SimulationHost";
import { TOPICS, type TopicId } from "@/lib/topic-config";
import { getTopicLesson } from "@/features/content/content-gateway";
import { FURTHER_VIEWING } from "@/features/content/further-viewing";
import { chapterNumber, resolveTopicRoute, topicHref, TOPIC_ROUTES } from "@/lib/topic-navigation";
import {
  isLandingPage,
  getLandingPageSlug,
  getLessonsForTopic,
  getOrderedLessonSlugs,
} from "@/features/content/topic-lessons";

const topicExperiment: Record<TopicId, string> = {
  "complex-physics": "percolation",
  "continuum-mechanics": "deformation-grid",
  "quantum-optics": "wigner-cat-state",
  "dynamical-models": "gillespie-trajectory",
  "inverse-problems": "linear-tomography",
  "scientific-computing": "error-vs-h",
  "applied-statistics": "weighted-mean",
  "applied-machine-learning": "aml-loss-curves-outliers",
  "advanced-deep-learning": "adl-convolution-demo",
  "online-reinforcement-learning": "gridworld-mdp",
};

interface TopicPageProps {
  params: Promise<{ topic: string }>;
}

export function generateStaticParams() {
  return TOPIC_ROUTES.map((topic) => ({ topic: topic.routeSlug }));
}

export async function generateMetadata({ params }: TopicPageProps): Promise<Metadata> {
  const { topic } = await params;
  const route = resolveTopicRoute(topic);
  if (!route) return { title: "Not found" };

  const topicMeta = TOPICS[route.topicId];

  return {
    title: topicMeta.title,
    alternates: { canonical: topicHref(route.routeSlug) },
    description: topicMeta.description,
    openGraph: {
      title: topicMeta.title,
      description: topicMeta.description,
    },
  };
}

export default async function TopicPage({ params }: TopicPageProps) {
  const { topic } = await params;
  const route = resolveTopicRoute(topic);
  if (!route) notFound();

  const landingSlug = getLandingPageSlug(route.topicId);

  if (!landingSlug) {
    const slugs = getOrderedLessonSlugs(route.topicId);
    if (!slugs.length) redirect("/topics");
    redirect(topicHref(route.routeSlug, slugs[0]));
  }

  const topicMeta = TOPICS[route.topicId];
  const lessons = getLessonsForTopic(route.topicId).filter((l) => !isLandingPage(l.slug));
  const lesson = await getTopicLesson(route.topicId, landingSlug);
  if (!lesson) notFound();

  const chapter = chapterNumber(route.topicId);
  const section = String(chapter);

  return (
    <div className="page-shell reader-page">
      <CollapsibleTopicLayout
        sidebar={
          <TopicSidebar
            routeSlug={route.routeSlug}
            topicMeta={topicMeta}
            topicId={route.topicId}
            lessons={lessons}
          />
        }
      >
        <article className="reader-article">
          <nav aria-label="Breadcrumb" className="breadcrumbs">
            <span className="chapter">Chapter {chapter}</span>
            <Link href="/topics" className="text-xs text-[var(--accent)] hover:text-[var(--accent-strong)]">
              Topics
            </Link>
            <span className="text-xs text-[var(--text-soft)]">/</span>
            <span className="text-xs text-[var(--text-strong)]">{topicMeta.title}</span>
          </nav>
          <MarkdownContent content={lesson.content} section={section} />
          {lessons.length > 0 && (
            <Link className="reading-link lesson-next" href={topicHref(route.routeSlug, lessons[0].slug)}>
              Start with {lessons[0].title} <span aria-hidden="true">→</span>
            </Link>
          )}
          <div className="mt-8">
            <SimulationHost id={topicExperiment[route.topicId]} key={route.topicId} />
            <Link href={`/simulations?id=${topicExperiment[route.topicId]}`} className="reading-link inline-block mt-4">
              Open in the simulation gallery →
            </Link>
          </div>
          <section className="lesson-prose further-viewing" aria-labelledby="further-viewing">
            <h2 id="further-viewing">Further Viewing</h2>
            <ol>
              {FURTHER_VIEWING[route.topicId].map(({ url, title, channel, note }) => (
                <li key={url}>
                  <a href={url} target="_blank" rel="noopener noreferrer">{title}</a>
                  <span aria-hidden="true"> ↗</span>
                  <div><bdi>{channel}</bdi> · {note}</div>
                </li>
              ))}
            </ol>
          </section>
        </article>
      </CollapsibleTopicLayout>
    </div>
  );
}
