import { motion } from 'motion/react'
import {
  Download,
  ExternalLink,
  Eye,
  HardDrive,
  Moon,
  Search,
  Sun,
  Trash2,
  User,
  X,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { RoleIcon } from '../components/RoleIcon'
import { useDraft } from '../context/DraftContext'
import { ROLE_LABELS, type SavedDraft } from '../types/draft'

type SourceFilter = 'all' | 'live' | 'arena_ai' | 'arena_sim' | 'arena_friend'
type HistorySort = 'newest' | 'oldest' | 'blue_wr' | 'red_wr'

function getDraftSource(d: SavedDraft): Exclude<SourceFilter, 'all'> {
  return d.source ?? 'live'
}

function getAllChampNames(d: SavedDraft): string[] {
  const names: string[] = []
  for (const p of d.draft.bluePicks) if (p.champion) names.push(p.champion.name)
  for (const p of d.draft.redPicks) if (p.champion) names.push(p.champion.name)
  for (const b of d.draft.blueBans) if (b) names.push(b.name)
  for (const b of d.draft.redBans) if (b) names.push(b.name)
  return names
}

function downloadJson(filename: string, payload: unknown) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json',
  })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export function AccountPage() {
  const navigate = useNavigate()
  const {
    t,
    lang,
    setLang,
    theme,
    toggleTheme,
    models,
    selectedModelId,
    setSelectedModelId,
    savedDrafts,
    loadSavedDraft,
    deleteSavedDraft,
    clearSavedDrafts,
    setShowSummary,
  } = useDraft()

  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all')
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState<HistorySort>('newest')
  const [confirmClear, setConfirmClear] = useState(false)

  const kpis = useMemo(() => {
    const total = savedDrafts.length
    const arenaCount = savedDrafts.filter((d) => {
      const s = getDraftSource(d)
      return s === 'arena_ai' || s === 'arena_sim' || s === 'arena_friend'
    }).length

    const avgBlueWr =
      total > 0
        ? savedDrafts.reduce((acc, d) => acc + d.blueWinrate, 0) / total
        : null

    const counts = new Map<string, number>()
    for (const d of savedDrafts) {
      counts.set(d.modelLabel, (counts.get(d.modelLabel) ?? 0) + 1)
    }
    let favModel =
      models.find((m) => m.id === selectedModelId)?.label ??
      models[0]?.label ??
      '—'
    let bestCount = 0
    for (const [label, c] of counts.entries()) {
      if (c > bestCount) {
        bestCount = c
        favModel = label
      }
    }

    return { total, arenaCount, avgBlueWr, favModel }
  }, [savedDrafts, models, selectedModelId])

  const filteredDrafts = useMemo(() => {
    const q = search.trim().toLowerCase()
    const list = savedDrafts.filter((d) => {
      if (sourceFilter !== 'all' && getDraftSource(d) !== sourceFilter) {
        return false
      }
      if (!q) return true
      return getAllChampNames(d).some((name) => name.toLowerCase().includes(q))
    })

    return [...list].sort((a, b) => {
      if (sortBy === 'newest') return b.createdAt.localeCompare(a.createdAt)
      if (sortBy === 'oldest') return a.createdAt.localeCompare(b.createdAt)
      if (sortBy === 'blue_wr') return b.blueWinrate - a.blueWinrate
      return a.blueWinrate - b.blueWinrate
    })
  }, [savedDrafts, sourceFilter, search, sortBy])

  const sourceLabel = (src: Exclude<SourceFilter, 'all'>): string => {
    switch (src) {
      case 'arena_ai':
        return t.accountFilterAi
      case 'arena_sim':
        return t.accountFilterSim
      case 'arena_friend':
        return t.accountFilterFriend
      default:
        return t.accountFilterLive
    }
  }

  const sourcePillTone = (src: Exclude<SourceFilter, 'all'>): string => {
    switch (src) {
      case 'arena_ai':
        return 'blue'
      case 'arena_sim':
        return 'gold'
      case 'arena_friend':
        return 'good'
      default:
        return ''
    }
  }

  const formatDate = (iso: string) => {
    const d = new Date(iso)
    if (Number.isNaN(d.getTime())) return iso
    return d.toLocaleString(lang === 'fr' ? 'fr-FR' : 'en-US', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
    })
  }

  const handleOpenInDraft = (entry: SavedDraft) => {
    loadSavedDraft(entry)
    navigate('/')
  }

  const handleOpenSummary = (entry: SavedDraft) => {
    loadSavedDraft(entry)
    setShowSummary(true)
  }

  const handleClear = () => {
    if (!confirmClear) {
      setConfirmClear(true)
      window.setTimeout(() => setConfirmClear(false), 3500)
      return
    }
    clearSavedDrafts()
    setConfirmClear(false)
  }

  const filterOptions: { id: SourceFilter; label: string }[] = [
    { id: 'all', label: t.accountFilterAll },
    { id: 'live', label: t.accountFilterLive },
    { id: 'arena_ai', label: t.accountFilterAi },
    { id: 'arena_sim', label: t.accountFilterSim },
    { id: 'arena_friend', label: t.accountFilterFriend },
  ]

  return (
    <div className="page-frame">
      <header className="page-header">
        <div>
          <h1 className="page-title">{t.accountTitle}</h1>
          <p className="page-desc">{t.accountSub}</p>
        </div>
      </header>

      {/* Local-first profile banner */}
      <section className="ac-profile-card">
        <div className="ac-profile-left">
          <div className="ac-avatar" aria-hidden="true">
            <User size={26} />
          </div>
          <div style={{ minWidth: 0 }}>
            <div className="ac-profile-title-row">
              <h2 className="ac-profile-name">
                {lang === 'fr' ? 'Analyste DraftPilot' : 'DraftPilot Analyst'}
              </h2>
              <span className="pill gold">{t.accountLocalBadge}</span>
            </div>
            <p className="ac-profile-note">{t.accountAuthSoon}</p>
          </div>
        </div>

        <div className="ac-sync-chip">
          <HardDrive size={14} className="good-txt" />
          <span>
            {lang === 'fr' ? 'Stockage local navigateur' : 'Browser local storage'}
          </span>
        </div>
      </section>

      {/* KPI summary strip */}
      <section className="ac-kpi-grid" aria-label="Account summary">
        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatDrafts}</span>
          <strong className="pg-kpi-value">{kpis.total}</strong>
        </div>

        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatArena}</span>
          <strong className="pg-kpi-value blue-txt">{kpis.arenaCount}</strong>
        </div>

        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatAvgWr}</span>
          <strong className="pg-kpi-value">
            {kpis.avgBlueWr !== null ? `${(kpis.avgBlueWr * 100).toFixed(1)}%` : '—'}
          </strong>
        </div>

        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatFavModel}</span>
          <strong className="pg-kpi-value" style={{ fontSize: '1.45rem' }}>
            {kpis.favModel}
          </strong>
        </div>
      </section>

      <div className="ac-main-grid">
        {/* History column */}
        <section className="panel ac-history-panel">
          <div className="pg-section-head">
            <div>
              <h2 className="pg-section-title">{t.draftHistory}</h2>
              <p className="pg-section-sub">{t.historySub}</p>
            </div>

            <div className="ac-draft-btn-group">
              <button
                type="button"
                className="btn btn-sm"
                disabled={savedDrafts.length === 0}
                onClick={() => downloadJson('draftpilot-history.json', savedDrafts)}
              >
                <Download size={13} />
                <span>{lang === 'fr' ? 'Exporter JSON' : 'Export JSON'}</span>
              </button>

              <button
                type="button"
                className={`btn btn-sm ${confirmClear ? 'btn-red' : 'btn-ghost'}`}
                disabled={savedDrafts.length === 0}
                onClick={handleClear}
              >
                <Trash2 size={13} />
                <span>
                  {confirmClear
                    ? lang === 'fr'
                      ? 'Confirmer ?'
                      : 'Confirm?'
                    : t.clear}
                </span>
              </button>
            </div>
          </div>

          <div className="ac-history-controls">
            <div className="ac-filter-scroll">
              <div className="seg-group" role="tablist">
                {filterOptions.map((opt) => {
                  const isAct = sourceFilter === opt.id
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="tab"
                      aria-selected={isAct}
                      className={`seg-btn ${isAct ? 'active' : ''}`}
                      onClick={() => setSourceFilter(opt.id)}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ac-filter-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span>{opt.label}</span>
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="ac-control-row">
              <div className="input-wrap ac-search">
                <Search size={14} />
                <input
                  type="text"
                  placeholder={t.accountSearchChamp}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                {search && (
                  <button
                    type="button"
                    className="input-clear"
                    onClick={() => setSearch('')}
                    aria-label="Clear filter"
                  >
                    <X size={12} />
                  </button>
                )}
              </div>

              <select
                className="select-clean"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as HistorySort)}
                aria-label="Sort drafts"
              >
                <option value="newest">{t.accountSortNewest}</option>
                <option value="oldest">{t.accountSortOldest}</option>
                <option value="blue_wr">{t.accountSortBlueWr}</option>
                <option value="red_wr">{t.accountSortRedWr}</option>
              </select>
            </div>
          </div>

          {savedDrafts.length === 0 ? (
            <div className="empty-state">
              <h3>{lang === 'fr' ? 'Historique vide' : 'Empty history'}</h3>
              <p>{t.emptyHistory}</p>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                style={{ marginTop: 6 }}
                onClick={() => navigate('/')}
              >
                {t.navSimulator}
              </button>
            </div>
          ) : filteredDrafts.length === 0 ? (
            <div className="empty-state">
              <p>{t.accountEmptyFilter}</p>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setSourceFilter('all')
                  setSearch('')
                }}
              >
                {t.reset}
              </button>
            </div>
          ) : (
            <div className="ac-history-list">
              {filteredDrafts.map((entry) => {
                const src = getDraftSource(entry)
                const bluePct = Math.round(entry.blueWinrate * 1000) / 10
                const redPct = Number((100 - bluePct).toFixed(1))

                return (
                  <article key={entry.id} className="ac-draft-card">
                    <div className="ac-draft-top">
                      <div className="ac-draft-meta">
                        <span>{formatDate(entry.createdAt)}</span>
                        <span className={`pill ${sourcePillTone(src)}`}>
                          {sourceLabel(src)}
                        </span>
                        <span className="pill mono">{entry.modelLabel}</span>
                        <span className="mono" style={{ fontSize: '0.7rem' }}>
                          {entry.draft.step} {t.stepsCount}
                        </span>
                      </div>

                      <div className="ac-wr-readout">
                        <span className="blue-txt">{bluePct.toFixed(1)}%</span>
                        <div className="ac-wr-mini-track" aria-hidden="true">
                          <div
                            className="ac-wr-mini-blue"
                            style={{ width: `${Math.min(100, Math.max(0, bluePct))}%` }}
                          />
                        </div>
                        <span className="red-txt">{redPct.toFixed(1)}%</span>
                      </div>
                    </div>

                    <div className="ac-teams-row">
                      <div className="ac-team-strip" aria-label={t.blueTeam}>
                        {entry.draft.bluePicks.map((slot, idx) =>
                          slot.champion ? (
                            <span
                              key={`b-${idx}`}
                              className="ac-pick-chip"
                              title={
                                slot.role !== null
                                  ? `${slot.champion.name} · ${ROLE_LABELS[slot.role]}`
                                  : slot.champion.name
                              }
                            >
                              <img
                                src={slot.champion.image_url}
                                alt={slot.champion.name}
                                loading="lazy"
                              />
                              {slot.role !== null && (
                                <span className="ac-pick-role-dot">
                                  <RoleIcon role={slot.role} size={9} />
                                </span>
                              )}
                            </span>
                          ) : (
                            <span key={`b-${idx}`} className="ac-pick-empty" />
                          )
                        )}
                      </div>

                      <span className="ac-vs-label">VS</span>

                      <div className="ac-team-strip red" aria-label={t.redTeam}>
                        {entry.draft.redPicks.map((slot, idx) =>
                          slot.champion ? (
                            <span
                              key={`r-${idx}`}
                              className="ac-pick-chip"
                              title={
                                slot.role !== null
                                  ? `${slot.champion.name} · ${ROLE_LABELS[slot.role]}`
                                  : slot.champion.name
                              }
                            >
                              <img
                                src={slot.champion.image_url}
                                alt={slot.champion.name}
                                loading="lazy"
                              />
                              {slot.role !== null && (
                                <span className="ac-pick-role-dot">
                                  <RoleIcon role={slot.role} size={9} />
                                </span>
                              )}
                            </span>
                          ) : (
                            <span key={`r-${idx}`} className="ac-pick-empty" />
                          )
                        )}
                      </div>
                    </div>

                    <div className="ac-draft-actions">
                      <div className="ac-draft-btn-group">
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => handleOpenInDraft(entry)}
                        >
                          <ExternalLink size={13} />
                          <span>{t.accountLoadLive}</span>
                        </button>

                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => handleOpenSummary(entry)}
                        >
                          <Eye size={13} />
                          <span>{t.summary}</span>
                        </button>
                      </div>

                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={() => deleteSavedDraft(entry.id)}
                        aria-label={lang === 'fr' ? 'Supprimer' : 'Delete'}
                      >
                        <Trash2 size={13} />
                        <span>{lang === 'fr' ? 'Supprimer' : 'Delete'}</span>
                      </button>
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </section>

        {/* Preferences card */}
        <aside className="panel ac-prefs-card">
          <h2 className="pg-section-title">{t.accountPrefsTitle}</h2>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefLang}</span>
            <div className="seg-group ac-pref-segs" role="group" aria-label={t.accountPrefLang}>
              {(
                [
                  { id: 'fr' as const, label: 'FR · Français' },
                  { id: 'en' as const, label: 'EN · English' },
                ] as const
              ).map((opt) => {
                const isAct = lang === opt.id
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => setLang(opt.id)}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ac-lang-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{opt.label}</span>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefTheme}</span>
            <div className="seg-group ac-pref-segs" role="group" aria-label={t.accountPrefTheme}>
              {(
                [
                  {
                    id: 'dark' as const,
                    label: lang === 'fr' ? 'Sombre' : 'Dark',
                    icon: Moon,
                  },
                  {
                    id: 'light' as const,
                    label: lang === 'fr' ? 'Clair' : 'Light',
                    icon: Sun,
                  },
                ] as const
              ).map((opt) => {
                const Icon = opt.icon
                const isAct = theme === opt.id
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => {
                      if (theme !== opt.id) toggleTheme()
                    }}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ac-theme-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <Icon size={13} />
                    <span>{opt.label}</span>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefModel}</span>
            {models.length > 0 ? (
              <div
                className="seg-group ac-pref-segs"
                role="group"
                aria-label={t.accountPrefModel}
              >
                {models.map((m) => {
                  const isAct = selectedModelId === m.id
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={`seg-btn ${isAct ? 'active' : ''}`}
                      onClick={() => setSelectedModelId(m.id)}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ac-model-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span>{m.label}</span>
                    </button>
                  )
                })}
              </div>
            ) : (
              <span className="pg-section-sub">{t.loading}</span>
            )}
          </div>
        </aside>
      </div>
    </div>
  )
}
