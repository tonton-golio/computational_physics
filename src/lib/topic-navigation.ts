import { TOPICS } from "@/lib/topic-config";

export interface TopicRouteConfig {
  routeSlug: string;
  topicId: keyof typeof TOPICS;
}

export const TOPIC_ROUTES: TopicRouteConfig[] = Object.keys(TOPICS).map(
  (id) => ({ routeSlug: id, topicId: id as keyof typeof TOPICS }),
);

export function resolveTopicRoute(routeSlug: string): TopicRouteConfig | null {
  return TOPIC_ROUTES.find((topic) => topic.routeSlug === routeSlug) ?? null;
}

export function topicHref(routeSlug: string, slug?: string): string {
  if (slug) return `/topics/${routeSlug}/${slug}`;
  return `/topics/${routeSlug}`;
}

export const topicSections = [
  {
    title: "Physical systems",
    topics: ["complex-physics", "quantum-optics", "continuum-mechanics", "dynamical-models"],
  },
  {
    title: "Numerical methods and inference",
    topics: ["scientific-computing", "applied-statistics", "inverse-problems"],
  },
  {
    title: "Machine learning",
    topics: ["applied-machine-learning", "advanced-deep-learning", "online-reinforcement-learning"],
  },
];

const chapters = topicSections.flatMap((section) => section.topics);

export function chapterNumber(topicId: string): number {
  return chapters.indexOf(topicId) + 1;
}
