import { Suspense } from "react";
import { TOPICS } from "@/lib/topic-config";
import { TOPIC_ROUTES } from "@/lib/topic-navigation";
import { getLessonsForTopic, isLandingPage } from "@/features/content/topic-lessons";
import { TopicCards, TopicsSearchGrid } from "@/components/topics/TopicsSearchGrid";

export const metadata = { title: "Topics", description: "Find numerical methods, physical models and machine learning in Anton Golles’s UCPH notes." };

export default function TopicsPage() {
  const entries = TOPIC_ROUTES.map((topic) => ({
    routeSlug: topic.routeSlug,
    topicId: topic.topicId,
    meta: TOPICS[topic.topicId],
    lessons: getLessonsForTopic(topic.topicId).filter(lesson => !isLandingPage(lesson.slug)),
  }));

  return (
    <div className="page-shell catalog-page">
      <p className="catalog-meta">Computational physics · UCPH</p>
      <h1 className="page-title">Topics</h1>
      <Suspense fallback={<TopicCards entries={entries} />}>
        <TopicsSearchGrid entries={entries} />
      </Suspense>
    </div>
  );
}
