import { createClient } from "@/infra/supabase/server";

export const metadata = {
  title: "Leaderboard",
};

type LeaderboardEntry = {
  user_id: string;
  display_name: string;
  avatar_url: string | null;
  implemented_count: number;
};

export default async function LeaderboardPage() {
  const supabase = await createClient();

  const { data } = supabase ? await supabase.rpc("get_leaderboard") : { data: null };
  const entries: LeaderboardEntry[] = data ?? [];

  return (
    <div className="mx-auto max-w-2xl px-4 py-12">
      <p className="machine chapter">Koala Brain / Contributors</p>
      <h1 className="page-title">
        Leaderboard
      </h1>
      <p className="mt-1 text-sm text-[var(--text-muted)]">
        Contributors ranked by suggestions put into practice.
      </p>

      {entries.length === 0 ? (
        <p className="mt-8 text-sm text-[var(--text-muted)]">
          Contributors appear here once a suggestion goes live.
        </p>
      ) : (
        <ol className="mt-8 border-t border-[var(--text-strong)]">
          {entries.map((entry, index) => (
            <li
              key={entry.user_id}
              className="flex items-center gap-4 border-b border-[var(--border-strong)] font-mono px-2 py-3"
            >
              <span className="w-8 text-center text-sm font-semibold text-[var(--text-muted)]">
                {index + 1}
              </span>

              {entry.avatar_url ? (
                /* eslint-disable-next-line @next/next/no-img-element */
                <img
                  src={entry.avatar_url}
                  alt=""
                  className="h-8 w-8 object-cover"
                  referrerPolicy="no-referrer"
                />
              ) : (
                <span className="flex h-8 w-8 items-center justify-center bg-[var(--accent)] text-sm font-bold text-[var(--accent-ink)]">
                  {entry.display_name?.[0]?.toUpperCase() ?? "?"}
                </span>
              )}

              <span className="min-w-0 flex-1 truncate text-sm font-medium text-[var(--text-strong)]">
                {entry.display_name}
              </span>

              <span className="shrink-0 rounded-md bg-[var(--surface-2)] px-3 py-1 text-sm font-semibold text-[var(--accent)]">
                {entry.implemented_count}
              </span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
