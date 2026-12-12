import { getSearchableLessonsForTopic } from "@/features/content/topic-lessons";
import { TOPIC_ROUTES } from "@/lib/topic-navigation";

export const dynamic = "force-static";

export function GET() {
  const index = Object.fromEntries(TOPIC_ROUTES.flatMap(({ topicId, routeSlug }) =>
    getSearchableLessonsForTopic(topicId).map(lesson => [
      `${routeSlug}/${lesson.slug}`, lesson.searchableText,
    ])
  ));
  return Response.json(index);
}
