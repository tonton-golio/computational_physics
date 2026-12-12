import Link from "next/link";
import { ThemeToggle } from "@/components/layout/ThemeToggle";
import { LeaderboardButton } from "@/components/layout/LeaderboardButton";
import { AuthButton } from "@/components/layout/AuthButton";

export function Header() {
  return (
    <header className="site-header">
      <div className="page-shell flex min-h-16 items-center gap-3 sm:gap-6">
        <Link href="/" className="wordmark">Koala Brain</Link>
        <Link href="/topics" className="header-link">Topics</Link>
        <nav className="ml-auto flex items-center gap-1" aria-label="Account and preferences">
          <AuthButton />
          <LeaderboardButton />
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}
