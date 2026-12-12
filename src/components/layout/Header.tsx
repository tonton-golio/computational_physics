import { InteriorOnly } from './InteriorOnly';
import { Brand } from './Brand';
import Link from 'next/link';
import { ThemeToggle } from '@/components/layout/ThemeToggle';
import { LeaderboardButton } from '@/components/layout/LeaderboardButton';
import { AuthButton } from '@/components/layout/AuthButton';

export function Header() {
  return (
    <header className="site-header">
      <div className="page-shell header-inner">
        <Link href="/" className="brand-link">
          <Brand />
        </Link>
        <InteriorOnly>
          <nav className="main-nav" aria-label="Main">
            <Link href="/topics" className="header-link">
              Topics
            </Link>
            <Link href="/simulations" className="header-link">
              Simulations
            </Link>
          </nav>
        </InteriorOnly>
        <nav className="ml-auto flex items-center gap-1" aria-label="Account and preferences">
          <InteriorOnly>
            <AuthButton />
            <LeaderboardButton />
          </InteriorOnly>
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}
