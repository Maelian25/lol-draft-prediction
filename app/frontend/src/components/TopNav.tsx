import { Command, History, LayoutGrid, Moon, Sun, Swords } from 'lucide-react'
import type { Lang, TranslationDict } from '../i18n/translations'

export type AppPage = 'draft' | 'champions' | 'history'
export type Theme = 'light' | 'dark'

interface TopNavProps {
  activePage: AppPage
  onNavigate: (page: AppPage) => void
  lang: Lang
  onChangeLang: (lang: Lang) => void
  theme: Theme
  onToggleTheme: () => void
  t: TranslationDict
  championsCount: number
  savedDraftsCount: number
  modelsReadyLabel: string
  onOpenCommands: () => void
}

export function TopNav({
  activePage,
  onNavigate,
  lang,
  onChangeLang,
  theme,
  onToggleTheme,
  t,
  championsCount,
  savedDraftsCount,
  modelsReadyLabel,
  onOpenCommands,
}: TopNavProps) {
  return (
    <nav className="top-nav">
      <div className="nav-brand">
        <span className="nav-logo">
          <Swords size={14} />
        </span>
        <span className="nav-title">{t.appTitle}</span>
      </div>

      <div className="nav-links" role="tablist">
        <button
          className={`nav-link ${activePage === 'draft' ? 'active' : ''}`}
          onClick={() => onNavigate('draft')}
        >
          <Swords size={14} />
          <span>{t.navSimulator}</span>
        </button>
        <button
          className={`nav-link ${activePage === 'champions' ? 'active' : ''}`}
          onClick={() => onNavigate('champions')}
        >
          <LayoutGrid size={14} />
          <span>{t.navChampions}</span>
          {championsCount > 0 && <span className="nav-count">{championsCount}</span>}
        </button>
        <button
          className={`nav-link ${activePage === 'history' ? 'active' : ''}`}
          onClick={() => onNavigate('history')}
        >
          <History size={14} />
          <span>{t.navHistory}</span>
          {savedDraftsCount > 0 && <span className="nav-count">{savedDraftsCount}</span>}
        </button>
      </div>

      <div className="nav-right">
        <span className="nav-status">{modelsReadyLabel}</span>
        <button
          className="cmd-trigger-btn"
          onClick={onOpenCommands}
          title={`${t.cmdPaletteHint} (⌘K)`}
        >
          <Command size={12} />
          <span>K</span>
        </button>
        <button
          className="cmd-trigger-btn icon-only"
          onClick={onToggleTheme}
          title={theme === 'light' ? t.themeDark : t.themeLight}
          aria-label={t.cmdSwitchTheme}
        >
          {theme === 'light' ? <Moon size={13} /> : <Sun size={13} />}
        </button>
        <div className="lang-switcher" role="group" aria-label="Language">
          <button
            className={`lang-btn ${lang === 'fr' ? 'active' : ''}`}
            onClick={() => onChangeLang('fr')}
          >
            FR
          </button>
          <button
            className={`lang-btn ${lang === 'en' ? 'active' : ''}`}
            onClick={() => onChangeLang('en')}
          >
            EN
          </button>
        </div>
      </div>
    </nav>
  )
}
