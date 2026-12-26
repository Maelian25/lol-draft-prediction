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
import type { Lang, TranslationDict } from '../i18n/translations'
import { ROLE_LABELS, type PickSlot, type SavedDraft } from '../types/draft'
import { downloadJson, shortModelLabel } from '../utils/draftAnalytics'

type SourceFilter = 'all' | 'live' | 'arena_ai' | 'arena_sim' | 'arena_friend'
type DraftSource = Exclude<SourceFilter, 'all'>
type HistorySort = 'newest' | 'oldest' | 'blue_wr' | 'red_wr'

const SOURCE_TONE: Record<DraftSource, string> = {
  live: '',
  arena_ai: 'blue',
  arena_sim: 'gold',
  arena_friend: 'good',
}

function getDraftSource(d: SavedDraft): DraftSource {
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

function TeamPickStrip({
  picks,
  label,
  isRed = false,
}: {
  picks: PickSlot[]
  label: string
  isRed?: boolean
}) {
  return (
    <div className={`ac-team-strip ${isRed ? 'red' : ''}`} aria-label={label}>
      {picks.map((slot, idx) =>
        slot.champion ? (
          <span
            key={idx}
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
          <span key={idx} className="ac-pick-empty" />
        )
      )}
    </div>
  )
}

interface SavedDraftCardProps {
  entry: SavedDraft
  sourceText: string
  lang: Lang
  t: TranslationDict
  onOpenInDraft: (entry: SavedDraft) => void
  onOpenSummary: (entry: SavedDraft) => void
  onDelete: (id: string) => void
}

function SavedDraftCard({
  entry,
  sourceText,
  lang,
  t,
  onOpenInDraft,
  onOpenSummary,
  onDelete,
}: SavedDraftCardProps) {
  const src = getDraftSource(entry)
  const bluePct = Math.round(entry.blueWinrate * 1000) / 10
  const redPct = Number((100 - bluePct).toFixed(1))

  const dateObj = new Date(entry.createdAt)
  const formattedDate = Number.isNaN(dateObj.getTime())
    ? entry.createdAt
    : dateObj.toLocaleString(lang === 'fr' ? 'fr-FR' : 'en-US', {
        day: '2-digit',
        month: 'short',
        hour: '2-digit',
        minute: '2-digit',
      })

  return (
    <article className="ac-draft-card">
      <div className="ac-draft-top">
        <div className="ac-draft-meta">
          <span>{formattedDate}</span>
          <span className={`pill ${SOURCE_TONE[src]}`}>{sourceText}</span>
          <span className="pill mono">{shortModelLabel(entry.modelLabel)}</span>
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
        <TeamPickStrip picks={entry.draft.bluePicks} label={t.blueTeam} />
        <span className="ac-vs-label">VS</span>
        <TeamPickStrip picks={entry.draft.redPicks} label={t.redTeam} isRed />
      </div>

      <div className="ac-draft-actions">
        <div className="ac-draft-btn-group">
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => onOpenInDraft(entry)}
          >
            <ExternalLink size={13} />
            <span>{t.accountLoadLive}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onOpenSummary(entry)}
          >
            <Eye size={13} />
            <span>{t.summary}</span>
          </button>
        </div>

        <button
          type="button"
          className="btn btn-sm btn-ghost"
          onClick={() => onDelete(entry.id)}
          aria-label={lang === 'fr' ? 'Supprimer' : 'Delete'}
        >
          <Trash2 size={13} />
          <span>{lang === 'fr' ? 'Supprimer' : 'Delete'}</span>
        </button>
      </div>
    </article>
  )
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
    const arenaCount = savedDrafts.filter((d) => getDraftSource(d) !== 'live').length
    const avgBlueWr =
      total > 0
        ? savedDrafts.reduce((acc, d) => acc + d.blueWinrate, 0) / total
        : null

    const counts = new Map<string, number>()
    for (const d of savedDrafts) {
      counts.set(d.modelLabel, (counts.get(d.modelLabel) ?? 0) + 1)
    }
    let favModel =
      models.find((m) => m.id === selectedModelId)?.label ?? models[0]?.label ?? '—'
    let bestCount = 0
    for (const [label, c] of counts.entries()) {
      if (c > bestCount) {
        bestCount = c
        favModel = label
      }
    }

    return { total, arenaCount, avgBlueWr, favModel: shortModelLabel(favModel) }
  }, [savedDrafts, models, selectedModelId])

  const filteredDrafts = useMemo(() => {
    const q = search.trim().toLowerCase()
    const list = savedDrafts.filter((d) => {
      if (sourceFilter !== 'all' && getDraftSource(d) !== sourceFilter) return false
      return !q || getAllChampNames(d).some((name) => name.toLowerCase().includes(q))
    })

    return [...list].sort((a, b) => {
      if (sortBy === 'newest') return b.createdAt.localeCompare(a.createdAt)
      if (sortBy === 'oldest') return a.createdAt.localeCompare(b.createdAt)
      if (sortBy === 'blue_wr') return b.blueWinrate - a.blueWinrate
      return a.blueWinrate - b.blueWinrate
    })
  }, [savedDrafts, sourceFilter, search, sortBy])

  const sourceLabels: Record<DraftSource, string> = {
    live: t.accountFilterLive,
    arena_ai: t.accountFilterAi,
    arena_sim: t.accountFilterSim,
    arena_friend: t.accountFilterFriend,
  }

  const filterOptions: { id: SourceFilter; label: string }[] = [
    { id: 'all', label: t.accountFilterAll },
    { id: 'live', label: t.accountFilterLive },
    { id: 'arena_ai', label: t.accountFilterAi },
    { id: 'arena_sim', label: t.accountFilterSim },
    { id: 'arena_friend', label: t.accountFilterFriend },
  ]

  const handleClear = () => {
    if (!confirmClear) {
      setConfirmClear(true)
      window.setTimeout(() => setConfirmClear(false), 3500)
      return
    }
    clearSavedDrafts()
    setConfirmClear(false)
  }

  return (
    <div className="page-frame">
      <header className="page-header">
        <div>
          <h1 className="page-title">{t.accountTitle}</h1>
          <p className="page-desc">{t.accountSub}</p>
        </div>
      </header>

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
                  {confirmClear ? (lang === 'fr' ? 'Confirmer ?' : 'Confirm?') : t.clear}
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
              {filteredDrafts.map((entry) => (
                <SavedDraftCard
                  key={entry.id}
                  entry={entry}
                  sourceText={sourceLabels[getDraftSource(entry)]}
                  lang={lang}
                  t={t}
                  onOpenInDraft={(item) => {
                    loadSavedDraft(item)
                    navigate('/')
                  }}
                  onOpenSummary={(item) => {
                    loadSavedDraft(item)
                    setShowSummary(true)
                  }}
                  onDelete={deleteSavedDraft}
                />
              ))}
            </div>
          )}
        </section>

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
                  { id: 'dark' as const, label: lang === 'fr' ? 'Sombre' : 'Dark', icon: Moon },
                  { id: 'light' as const, label: lang === 'fr' ? 'Clair' : 'Light', icon: Sun },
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
                className="seg-group ac-pref-models"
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
                      title={m.label}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ac-model-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span className="ac-pref-model-label">{shortModelLabel(m.label)}</span>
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
