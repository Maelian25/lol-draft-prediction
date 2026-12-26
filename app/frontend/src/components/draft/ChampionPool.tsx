import { AnimatePresence, motion } from 'motion/react'
import { Lock, Search, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { Lang, TranslationDict } from '../../i18n/translations'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionMetaEntry,
  type DraftStep,
  type RoleIndex,
  type SavedDraft,
} from '../../types/draft'
import {
  CLASS_FILTERS,
  ROLES_LIST,
  pickBestRoleForChampion,
} from '../../utils/draftAnalytics'
import { RoleIcon } from '../RoleIcon'

const SPRING_LOCK = { type: 'spring', stiffness: 420, damping: 30 } as const

interface ChampionPoolProps {
  lang: Lang
  t: TranslationDict
  champions: Champion[]
  championsMeta: Record<string, ChampionMetaEntry>
  currentStep: DraftStep | null
  isAiTurn: boolean
  usedChampionIds: Set<number>
  fearlessLockedIds: Set<number>
  activeAvailRoles: number[]
  predictedTopRole: RoleIndex | undefined
  aiRankMap: Map<number, { rank: number; prob: number }>
  activeRole: RoleIndex | 'all'
  onSelectActiveRole: (role: RoleIndex | 'all') => void
  selectedChampion: Champion | null
  onSelectChampion: (champ: Champion | null) => void
  onHoverChampion: (champ: Champion | null) => void
  onCommitChampion: (
    champOverride?: Champion,
    source?: SavedDraft['source'],
    roleOverride?: RoleIndex
  ) => void
}

export function ChampionPool({
  lang,
  t,
  champions,
  championsMeta,
  currentStep,
  isAiTurn,
  usedChampionIds,
  fearlessLockedIds,
  activeAvailRoles,
  predictedTopRole,
  aiRankMap,
  activeRole,
  onSelectActiveRole,
  selectedChampion,
  onSelectChampion,
  onHoverChampion,
  onCommitChampion,
}: ChampionPoolProps) {
  const searchRef = useRef<HTMLInputElement>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [activeClass, setActiveClass] = useState<string>('All')
  const [sortBy, setSortBy] = useState<'ai' | 'az'>('ai')
  const [lockRole, setLockRole] = useState<RoleIndex | null>(null)

  useEffect(() => {
    if (!selectedChampion || !currentStep || currentStep.phase !== 'pick') {
      setLockRole(null)
      return
    }
    const preferred = activeRole !== 'all' ? activeRole : predictedTopRole
    const smart = pickBestRoleForChampion(
      selectedChampion.id,
      activeAvailRoles,
      championsMeta,
      preferred,
      activeRole !== 'all' && activeAvailRoles[activeRole] === 1 ? activeRole : undefined
    )
    setLockRole(smart)
  }, [
    selectedChampion?.id,
    currentStep?.step,
    currentStep?.phase,
    activeRole,
    activeAvailRoles,
    predictedTopRole,
    championsMeta,
  ])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA' &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        e.preventDefault()
        searchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const filteredChampions = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    const list = champions.filter((c) => {
      if (activeClass !== 'All' && !c.tags.includes(activeClass)) return false
      if (activeRole !== 'all') {
        const meta = championsMeta[String(c.id)]
        if (meta && meta.role_distribution.length === 5) {
          const share = meta.role_distribution[activeRole] ?? 0
          if (meta.primary_role !== activeRole && share < 0.1) return false
        }
      }
      return !q || c.name.toLowerCase().includes(q) || c.key.toLowerCase().includes(q)
    })

    if (sortBy === 'ai' && aiRankMap.size > 0) {
      return [...list].sort((a, b) => {
        const aUsed = usedChampionIds.has(a.id) ? 1 : 0
        const bUsed = usedChampionIds.has(b.id) ? 1 : 0
        if (aUsed !== bUsed) return aUsed - bUsed
        const aRank = aiRankMap.get(a.id)?.rank ?? 999
        const bRank = aiRankMap.get(b.id)?.rank ?? 999
        return aRank !== bRank ? aRank - bRank : a.name.localeCompare(b.name)
      })
    }

    return [...list].sort((a, b) => a.name.localeCompare(b.name))
  }, [
    champions,
    searchQuery,
    activeClass,
    activeRole,
    championsMeta,
    sortBy,
    aiRankMap,
    usedChampionIds,
  ])

  const selectedAiInfo = selectedChampion ? aiRankMap.get(selectedChampion.id) : undefined

  return (
    <>
      <section className="picker-col">
        <div className="picker-toolbar">
          <div className="input-wrap picker-search">
            <Search size={15} />
            <input
              ref={searchRef}
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={t.searchPlaceholder}
              aria-label={t.searchPlaceholder}
            />
            {searchQuery ? (
              <button
                type="button"
                className="input-clear"
                onClick={() => setSearchQuery('')}
                aria-label="Clear search"
              >
                <X size={12} />
              </button>
            ) : (
              <span className="kbd-hint">/</span>
            )}
          </div>

          <select
            className="select-clean picker-class-select"
            value={activeClass}
            onChange={(e) => setActiveClass(e.target.value)}
            aria-label="Champion class"
          >
            {CLASS_FILTERS.map((cls) => (
              <option key={cls} value={cls}>
                {cls === 'All' ? t.tagAll : cls}
              </option>
            ))}
          </select>

          <div className="seg-group" role="tablist" aria-label="Sort champions">
            {(
              [
                { id: 'ai' as const, label: t.sortAi, title: t.sortTitle },
                { id: 'az' as const, label: t.sortAz, title: undefined },
              ] as const
            ).map((opt) => {
              const active = sortBy === opt.id
              return (
                <button
                  key={opt.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  className={`seg-btn ${active ? 'active' : ''}`}
                  onClick={() => setSortBy(opt.id)}
                  title={opt.title}
                >
                  {active && (
                    <motion.span
                      layoutId="picker-sort-pill"
                      className="seg-pill-bg"
                      transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                    />
                  )}
                  {opt.label}
                </button>
              )
            })}
          </div>
        </div>

        <div className="picker-filters role-filter-row" role="tablist" aria-label="Champion roles">
          <button
            type="button"
            role="tab"
            aria-selected={activeRole === 'all'}
            className={`filter-pill ${activeRole === 'all' ? 'active' : ''}`}
            onClick={() => onSelectActiveRole('all')}
          >
            {activeRole === 'all' && (
              <motion.span
                layoutId="picker-role-pill"
                className="filter-pill-bg"
                transition={{ type: 'spring', stiffness: 460, damping: 34 }}
              />
            )}
            {t.tagAll}
          </button>
          {ROLES_LIST.map((r) => {
            const active = activeRole === r
            return (
              <button
                key={r}
                type="button"
                role="tab"
                aria-selected={active}
                className={`filter-pill role-filter-pill ${active ? 'active' : ''}`}
                onClick={() => onSelectActiveRole(active ? 'all' : r)}
              >
                {active && (
                  <motion.span
                    layoutId="picker-role-pill"
                    className="filter-pill-bg"
                    transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                  />
                )}
                <RoleIcon role={r} size={13} />
                <span>{ROLE_LABELS[r]}</span>
              </button>
            )
          })}
        </div>

        <div className="champ-grid-viewport">
          <div className="champ-grid-scroll">
            {filteredChampions.length === 0 ? (
              <div className="picker-empty">
                <p>
                  {t.noChampFound} <strong>“{searchQuery}”</strong>
                </p>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setSearchQuery('')
                    setActiveClass('All')
                    onSelectActiveRole('all')
                  }}
                >
                  {t.reset}
                </button>
              </div>
            ) : (
              <div className="champ-grid">
                {filteredChampions.map((champ) => {
                  const isFearless = fearlessLockedIds.has(champ.id)
                  const isUsed = usedChampionIds.has(champ.id)
                  const isSelected = selectedChampion?.id === champ.id
                  const rankInfo = !isUsed ? aiRankMap.get(champ.id) : undefined
                  const showRank = rankInfo && rankInfo.rank <= 5
                  const disabled = isUsed || !currentStep || isAiTurn

                  return (
                    <button
                      key={champ.id}
                      type="button"
                      className={`champ-tile ${isSelected ? 'is-selected' : ''} ${
                        isUsed ? 'is-disabled' : ''
                      } ${isFearless ? 'is-fearless' : ''}`}
                      disabled={disabled}
                      onClick={() => onSelectChampion(isSelected ? null : champ)}
                      onDoubleClick={() => {
                        if (!disabled) onCommitChampion(champ)
                      }}
                      onMouseEnter={() => {
                        if (!disabled) onHoverChampion(champ)
                      }}
                      onMouseLeave={() => onHoverChampion(null)}
                      title={
                        isFearless
                          ? `${champ.name} — ${t.fearlessLockedLabel}`
                          : champ.name
                      }
                    >
                      <div className="champ-tile-img-wrap">
                        <img src={champ.image_url} alt={champ.name} loading="lazy" />
                        {showRank && (
                          <span
                            className={`champ-rank-badge ${
                              rankInfo.rank === 1 ? 'is-top1' : ''
                            }`}
                          >
                            #{rankInfo.rank}
                          </span>
                        )}
                        {isFearless && (
                          <span className="champ-fearless-badge">
                            <Lock size={14} />
                          </span>
                        )}
                      </div>
                      <span className="champ-tile-name">{champ.name}</span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      </section>

      <AnimatePresence>
        {selectedChampion && currentStep && !isAiTurn && (
          <motion.div
            key="floating-lock-bar"
            className="lock-bar"
            initial={{ opacity: 0, y: 24, x: '-50%', scale: 0.96 }}
            animate={{ opacity: 1, y: 0, x: '-50%', scale: 1 }}
            exit={{ opacity: 0, y: 18, x: '-50%', scale: 0.96 }}
            transition={SPRING_LOCK}
          >
            <img
              src={selectedChampion.image_url}
              alt={selectedChampion.name}
              className="lock-bar-avatar"
            />
            <div className="lock-bar-info">
              <span className="lock-bar-name">{selectedChampion.name}</span>
              <span className="lock-bar-sub">
                <span>
                  {currentStep.phase === 'ban' ? t.banLabel : t.pickLabel} ·{' '}
                  {currentStep.side === 'blue' ? t.blueLabel : t.redLabel}
                </span>
                {selectedAiInfo && (
                  <span className="lock-bar-rank">
                    #{selectedAiInfo.rank}
                    {selectedAiInfo.prob > 0
                      ? ` · ${(selectedAiInfo.prob * 100).toFixed(1)}%`
                      : ''}
                  </span>
                )}
              </span>
            </div>

            {currentStep.phase === 'pick' && (
              <div className="lock-role-selector" role="group" aria-label={t.predictedRole}>
                {ROLES_LIST.map((r) => {
                  const isChosen = lockRole === r
                  const taken = activeAvailRoles[r] === 0
                  return (
                    <button
                      key={r}
                      type="button"
                      className={`lock-role-btn ${
                        isChosen ? `is-active ${currentStep.side}` : ''
                      } ${taken ? 'is-taken' : ''}`}
                      onClick={() => setLockRole(r)}
                      title={ROLE_LABELS[r]}
                      aria-label={ROLE_LABELS[r]}
                      aria-pressed={isChosen}
                    >
                      <RoleIcon role={r} size={14} />
                    </button>
                  )
                })}
              </div>
            )}

            <div className="lock-bar-actions">
              <button
                type="button"
                className="btn btn-sm btn-icon btn-ghost"
                onClick={() => onSelectChampion(null)}
                aria-label="Cancel selection"
              >
                <X size={15} />
              </button>
              <button
                type="button"
                className={`btn ${
                  currentStep.phase === 'ban' || currentStep.side === 'red'
                    ? 'btn-red'
                    : 'btn-blue'
                }`}
                onClick={() =>
                  onCommitChampion(
                    undefined,
                    undefined,
                    currentStep.phase === 'pick' && lockRole !== null ? lockRole : undefined
                  )
                }
              >
                {currentStep.phase === 'ban' ? t.banAction : t.lockAction}
              </button>
              <span className="kbd-hint">{lang === 'fr' ? 'Entrée' : 'Enter'}</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
