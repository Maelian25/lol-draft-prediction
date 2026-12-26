import {
  Activity,
  Command,
  LayoutGrid,
  Moon,
  Sun,
  Swords,
  UserCircle2,
  Zap,
} from 'lucide-react'
import { motion } from 'motion/react'
import { NavLink, useLocation } from 'react-router-dom'
import { useDraft } from '../context/DraftContext'

export function TopNav() {
  const {
    t,
    lang,
    setLang,
    theme,
    toggleTheme,
    models,
    selectedModelId,
    savedDrafts,
    setCmdOpen,
  } = useDraft()
  const location = useLocation()

  const activeModel = models.find((m) => m.id === selectedModelId)
  const navItems = [
    { to: '/', label: t.navSimulator, icon: Zap, end: true },
    { to: '/arena', label: t.navArena, icon: Swords, end: false },
    { to: '/champions', label: t.navChampions, icon: LayoutGrid, end: false },
    { to: '/models', label: t.navModels, icon: Activity, end: false },
    {
      to: '/account',
      label: t.navAccount,
      icon: UserCircle2,
      end: false,
      badge: savedDrafts.length > 0 ? savedDrafts.length : undefined,
    },
  ]

  const isActivePath = (to: string, end: boolean) =>
    end ? location.pathname === to : location.pathname.startsWith(to)

  return (
    <>
      <header className="top-nav">
        <NavLink to="/" className="brand-link" aria-label={t.appTitle}>
          <span className="brand-mark">DP</span>
          <span className="brand-name">{t.appTitle}</span>
        </NavLink>

        <nav className="nav-center" aria-label="Main navigation">
          <div className="nav-links">
            {navItems.map((item) => {
              const Icon = item.icon
              const active = isActivePath(item.to, item.end)
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={`nav-item ${active ? 'active' : ''}`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-active-pill"
                      className="nav-item-indicator"
                      transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                    />
                  )}
                  <Icon size={15} />
                  <span>{item.label}</span>
                  {item.badge !== undefined && (
                    <span className="nav-badge">{item.badge}</span>
                  )}
                </NavLink>
              )
            })}
          </div>
        </nav>

        <div className="nav-right">
          {activeModel && (
            <NavLink
              to="/models"
              className="model-status-dot"
              title={activeModel.weights_source}
            >
              <span
                className={`status-dot ${activeModel.weights_loaded ? '' : 'warn'}`}
              />
              <span>
                {activeModel.key === 'oracle'
                  ? 'Oracle v2'
                  : activeModel.key === 'graphnet'
                    ? 'GraphNet'
                    : activeModel.key === 'transformer'
                      ? 'Transformer'
                      : 'MLP'}
              </span>
            </NavLink>
          )}

          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => setCmdOpen(true)}
            title={`${t.cmdPaletteHint} (⌘K)`}
            aria-label={t.cmdPaletteHint}
          >
            <Command size={14} />
            <span className="mono" style={{ fontSize: '0.72rem' }}>
              K
            </span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-icon btn-ghost"
            onClick={toggleTheme}
            title={theme === 'light' ? t.themeDark : t.themeLight}
            aria-label={t.cmdSwitchTheme}
          >
            {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
          </button>

          <div className="seg-group" role="group" aria-label="Language">
            {(['fr', 'en'] as const).map((code) => (
              <button
                key={code}
                type="button"
                className={`seg-btn ${lang === code ? 'active' : ''}`}
                onClick={() => setLang(code)}
                style={{ height: 24, padding: '0 8px', fontSize: '0.72rem' }}
              >
                {lang === code && (
                  <motion.span
                    layoutId="lang-active-pill"
                    className="seg-pill-bg"
                    transition={{ type: 'spring', stiffness: 500, damping: 36 }}
                  />
                )}
                {code.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </header>

      <nav className="mobile-nav" aria-label="Mobile navigation">
        {navItems.map((item) => {
          const Icon = item.icon
          const active = isActivePath(item.to, item.end)
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={`mobile-nav-item ${active ? 'active' : ''}`}
            >
              <Icon size={18} />
              <span>{item.label.split(' ')[0]}</span>
            </NavLink>
          )
        })}
      </nav>
    </>
  )
}
