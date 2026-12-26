import { AnimatePresence, motion } from 'motion/react'
import {
  BarChart3,
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  LayoutList,
  Loader2,
  Lock,
  Pause,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  Undo2,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { TURN_DURATION_SEC, pickBestRoleForChampion, useDraft } from '../../context/DraftContext'
import {
  DRAFT_SEQUENCE,
  ROLE_LABELS,
  type Champion,
  type RoleIndex,
  type Side,
} from '../../types/draft'
import { analyzeTeamProfile } from '../../utils/draftAnalytics'
import { RoleIcon } from '../RoleIcon'
import { AdvisorRail } from './AdvisorRail'
import { AnalysisDrawer } from './AnalysisDrawer'
import { TeamColumn } from './TeamColumn'

const ROLES_LIST: RoleIndex[] = [0, 1, 2, 3, 4]
const CLASS_FILTERS = [
  'All',
  'Fighter',
  'Tank',
  'Mage',
  'Assassin',
  'Marksman',
  'Support',
] as const

const TIMELINE_GROUPS = [
  { id: 'b1', label: 'Bans 1', steps: DRAFT_SEQUENCE.slice(0, 6) },
  { id: 'p1', label: 'Picks 1', steps: DRAFT_SEQUENCE.slice(6, 12) },
  { id: 'b2', label: 'Bans 2', steps: DRAFT_SEQUENCE.slice(12, 16) },
  { id: 'p2', label: 'Picks 2', steps: DRAFT_SEQUENCE.slice(16, 20) },
]

const TIMER_RADIUS = 13.5
const TIMER_CIRCUMFERENCE = 2 * Math.PI * TIMER_RADIUS
const SPRING_LOCK = { type: 'spring', stiffness: 420, damping: 30 } as const

interface DraftBoardProps {
  variant: 'live' | 'arena'
}

export function DraftBoard({ variant }: DraftBoardProps) {
  const {
    lang,
    t,
    champions,
    championsById,
    championsMeta,
    models,
    selectedModelId,
    setSelectedModelId,
    compareMode,
    mode,
    aiSimRunning,
    setAiSimRunning,
    timerEnabled,
    secondsLeft,
    fearlessLockedIds,
    draft,
    currentStep,
    usedChampionIds,
    blueRolesAvailable,
    redRolesAvailable,
    isAiTurn,
    winrateDelta,
    canUndo,
    selectedChampion,
    setSelectedChampion,
    setHoveredChampion,
    previewChampion,
    prediction,
    comparePrediction,
    isPredicting,
    predictError,
    commitChampion,
    handleAutoPick,
    handleSkipBans,
    handleUndo,
    handleReset,
    handleRoleChange,
    saveDraftSnapshot,
    setShowSummary,
  } = useDraft()

  const searchRef = useRef<HTMLInputElement>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [activeClass, setActiveClass] = useState<string>('All')
  const [activeRole, setActiveRole] = useState<RoleIndex | 'all'>('all')
  const [lockRole, setLockRole] = useState<RoleIndex | null>(null)
  const [openRoleMenu, setOpenRoleMenu] = useState<{ side: Side; idx: number } | null>(null)
  const [sortBy, setSortBy] = useState<'ai' | 'az'>('ai')
  const [timelineOpen, setTimelineOpen] = useState(true)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [blueCollapsed, setBlueCollapsed] = useState(false)
  const [redCollapsed, setRedCollapsed] = useState(false)

  // Close inline role popover on outside click or Escape
  useEffect(() => {
    if (!openRoleMenu) return
    const onPointerDown = (e: MouseEvent) => {
      if (!(e.target as HTMLElement).closest('.role-popover-anchor')) {
        setOpenRoleMenu(null)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenRoleMenu(null)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [openRoleMenu])

  // Compute smart default role whenever selectedChampion or turn changes
  const activeAvailRoles =
    currentStep?.side === 'red' ? redRolesAvailable : blueRolesAvailable

  useEffect(() => {
    if (!selectedChampion || !currentStep || currentStep.phase !== 'pick') {
      setLockRole(null)
      return
    }
    const preferred = activeRole !== 'all' ? activeRole : prediction?.top_roles
    const smart = pickBestRoleForChampion(
      selectedChampion.id,
      activeAvailRoles,
      championsMeta,
      preferred,
      activeRole !== 'all' && activeAvailRoles[activeRole] === 1 ? activeRole : undefined
    )
    setLockRole(smart)
  }, [selectedChampion?.id, currentStep?.step, currentStep?.phase, activeRole, championsMeta])

  // Focus picker search with `/`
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

  const blueWrPct = (prediction?.blue_winrate ?? 0.5) * 100
  const redWrPct = 100 - blueWrPct
  const clampedBluePct = Math.max(8, Math.min(92, blueWrPct))

  const aiRankMap = useMemo(() => {
    const map = new Map<number, { rank: number; prob: number }>()
    if (!prediction) return map
    const recs = prediction.recommendations
    if (recs && recs.length > 0) {
      let rank = 1
      for (const r of recs) {
        if (usedChampionIds.has(r.champion_id)) continue
        map.set(r.champion_id, { rank, prob: r.probability })
        rank += 1
        if (rank > 12) break
      }
    } else {
      let rank = 1
      for (const id of prediction.top_champions) {
        if (usedChampionIds.has(id)) continue
        map.set(id, { rank, prob: 0 })
        rank += 1
        if (rank > 12) break
      }
    }
    return map
  }, [prediction, usedChampionIds])

  const top5Recommendations = useMemo(() => {
    if (!prediction) return []
    const out: { champion: Champion; rank: number; prob: number }[] = []
    if (prediction.recommendations && prediction.recommendations.length > 0) {
      for (const r of prediction.recommendations) {
        if (usedChampionIds.has(r.champion_id)) continue
        const champ = championsById.get(r.champion_id)
        if (!champ) continue
        out.push({ champion: champ, rank: out.length + 1, prob: r.probability })
        if (out.length === 5) break
      }
    } else {
      for (const id of prediction.top_champions) {
        if (usedChampionIds.has(id)) continue
        const champ = championsById.get(id)
        if (!champ) continue
        out.push({ champion: champ, rank: out.length + 1, prob: 0 })
        if (out.length === 5) break
      }
    }
    return out
  }, [prediction, usedChampionIds, championsById])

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
      if (q && !c.name.toLowerCase().includes(q) && !c.key.toLowerCase().includes(q)) {
        return false
      }
      return true
    })

    if (sortBy === 'ai' && aiRankMap.size > 0) {
      return [...list].sort((a, b) => {
        const aUsed = usedChampionIds.has(a.id) ? 1 : 0
        const bUsed = usedChampionIds.has(b.id) ? 1 : 0
        if (aUsed !== bUsed) return aUsed - bUsed
        const aRank = aiRankMap.get(a.id)?.rank ?? 999
        const bRank = aiRankMap.get(b.id)?.rank ?? 999
        if (aRank !== bRank) return aRank - bRank
        return a.name.localeCompare(b.name)
      })
    }

    return [...list].sort((a, b) => a.name.localeCompare(b.name))
  }, [champions, searchQuery, activeClass, activeRole, championsMeta, sortBy, aiRankMap, usedChampionIds])

  const blueProfile = useMemo(
    () => analyzeTeamProfile(draft.bluePicks, t),
    [draft.bluePicks, t]
  )
  const redProfile = useMemo(
    () => analyzeTeamProfile(draft.redPicks, t),
    [draft.redPicks, t]
  )

  const selectedAiInfo = selectedChampion ? aiRankMap.get(selectedChampion.id) : undefined
  const activeModel = models.find((m) => m.id === selectedModelId)
  const otherModel = models.find((m) => m.id !== selectedModelId)
  const showCompare = variant === 'arena' && compareMode && !!comparePrediction && !!otherModel
  const showTimer = variant === 'arena' && timerEnabled && !!currentStep
  const timerRatio = Math.max(0, Math.min(1, secondsLeft / TURN_DURATION_SEC))
  const timerOffset = TIMER_CIRCUMFERENCE * (1 - timerRatio)
  const timerStateCls =
    secondsLeft <= 6 ? 'is-danger' : secondsLeft <= 12 ? 'is-warn' : ''

  const maxRecProb = top5Recommendations[0]?.prob || 1

  const getTimelineChampion = (side: Side, phase: 'ban' | 'pick', slotIndex: number) => {
    if (phase === 'ban') {
      return side === 'blue' ? draft.blueBans[slotIndex] : draft.redBans[slotIndex]
    }
    return side === 'blue'
      ? draft.bluePicks[slotIndex].champion
      : draft.redPicks[slotIndex].champion
  }

  const teamIsAi = (side: Side) => {
    if (variant === 'live') return false
    if (mode === 'ai_vs_ai') return true
    if (mode === 'vs_ai_blue') return side === 'red'
    if (mode === 'vs_ai_red') return side === 'blue'
    return false
  }

  const renderTeamColumn = (side: Side) => {
    const isBlue = side === 'blue'
    return (
      <TeamColumn
        side={side}
        picks={isBlue ? draft.bluePicks : draft.redPicks}
        bans={isBlue ? draft.blueBans : draft.redBans}
        profile={isBlue ? blueProfile : redProfile}
        collapsed={isBlue ? blueCollapsed : redCollapsed}
        onToggleCollapsed={() =>
          isBlue ? setBlueCollapsed((v) => !v) : setRedCollapsed((v) => !v)
        }
        isAiControlled={teamIsAi(side)}
        currentStep={currentStep}
        previewChampion={previewChampion}
        openRoleMenu={openRoleMenu}
        setOpenRoleMenu={setOpenRoleMenu}
        championsMeta={championsMeta}
        onRoleChange={handleRoleChange}
        t={t}
      />
    )
  }

  return (
    <div className="draft-board">
      {/* Slim Top Turn & Winrate Command Bar */}
      <div className="draft-topbar">
        <div className="turn-cluster">
          {currentStep ? (
            <div className={`turn-badge is-${currentStep.side}`}>
              <span className={`turn-dot ${currentStep.side}`} />
              <span className="turn-step-count">{currentStep.step + 1}/20</span>
              <span className="turn-sep">·</span>
              <span className="turn-phase-text">
                {currentStep.phase === 'ban' ? t.banLabel : t.pickLabel}{' '}
                {currentStep.side === 'blue' ? t.blueLabel : t.redLabel}
              </span>
            </div>
          ) : (
            <div className="turn-badge is-done">
              <span className="turn-dot done" />
              <span>{t.draftComplete}</span>
            </div>
          )}

          {showTimer && (
            <div className={`timer-ring-wrap ${timerStateCls}`} aria-label={`${secondsLeft}s`}>
              <svg className="timer-ring-svg" viewBox="0 0 34 34">
                <circle cx="17" cy="17" r={TIMER_RADIUS} className="timer-ring-track" />
                <circle
                  cx="17"
                  cy="17"
                  r={TIMER_RADIUS}
                  className="timer-ring-progress"
                  strokeDasharray={TIMER_CIRCUMFERENCE}
                  strokeDashoffset={timerOffset}
                />
              </svg>
              <span className="timer-ring-num">{secondsLeft}</span>
            </div>
          )}

          {isAiTurn && (
            <span className="turn-ai-chip">
              <Loader2 size={12} className="spin-icon" />
              {t.aiThinking}
            </span>
          )}
        </div>

        {/* Gliding Blue vs Red Winrate Bar */}
        <div className="draft-wr-center">
          <div className="wr-side-readout">
            <span className="wr-side-pct blue-txt">{blueWrPct.toFixed(1)}%</span>
            <span className="wr-side-lbl">{t.blueLabel}</span>
          </div>

          <div className="wr-bar-stack">
            <div className="wr-bar-meta">
              {winrateDelta !== null && Math.abs(winrateDelta) >= 0.0005 && (
                <span
                  className={`wr-delta-chip ${winrateDelta >= 0 ? 'pos' : 'neg'}`}
                >
                  {winrateDelta > 0 ? '+' : ''}
                  {(winrateDelta * 100).toFixed(1)}%
                </span>
              )}
              {isPredicting && (
                <span className="wr-predict-note">
                  <Loader2 size={11} className="spin-icon" />
                  {t.calculating}
                </span>
              )}
            </div>
            <div className="wr-bar-track lg">
              <div
                className="wr-bar-blue"
                style={{ width: `${clampedBluePct}%` }}
              />
              <div className="wr-bar-mid" />
              <div
                className="wr-bar-node"
                style={{ left: `${clampedBluePct}%` }}
              />
            </div>
          </div>

          <div className="wr-side-readout is-red">
            <span className="wr-side-pct red-txt">{redWrPct.toFixed(1)}%</span>
            <span className="wr-side-lbl">{t.redLabel}</span>
          </div>
        </div>

        {/* Compact Action Buttons */}
        <div className="draft-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleUndo}
            disabled={!canUndo}
            title={t.undoTitle}
            aria-label={t.undo}
          >
            <Undo2 size={14} />
            <span className="action-label">{t.undo}</span>
          </button>

          {variant === 'arena' && mode === 'ai_vs_ai' && currentStep ? (
            <button
              type="button"
              className={`btn btn-sm draft-action-btn ${aiSimRunning ? 'is-active' : ''}`}
              onClick={() => setAiSimRunning(!aiSimRunning)}
              aria-label={aiSimRunning ? t.pause : t.play}
            >
              {aiSimRunning ? <Pause size={14} /> : <Play size={14} />}
              <span className="action-label">{aiSimRunning ? t.pause : t.play}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleAutoPick}
              disabled={!currentStep || isAiTurn || !prediction}
              title={t.autoAiTitle}
              aria-label={t.autoAi}
            >
              <Sparkles size={14} />
              <span className="action-label">{t.autoAi}</span>
            </button>
          )}

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => saveDraftSnapshot()}
            title={t.saveTitle}
            aria-label={t.save}
          >
            <BookmarkPlus size={14} />
            <span className="action-label">{t.save}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm draft-action-btn ${!currentStep ? 'is-ready' : ''}`}
            onClick={() => setShowSummary(true)}
            aria-label={t.summary}
          >
            <LayoutList size={14} />
            <span className="action-label">{t.summary}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm draft-action-btn ${drawerOpen ? 'is-active' : ''}`}
            onClick={() => setDrawerOpen((v) => !v)}
            aria-expanded={drawerOpen}
            aria-label={t.analysisDrawer}
          >
            <BarChart3 size={14} />
            <span className="action-label">{t.analysisDrawer}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={handleReset}
            title={t.resetTitle}
            aria-label={t.reset}
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      {/* Collapsible Compact 20-Step Draft Timeline */}
      <div className="draft-timeline-shell">
        <button
          type="button"
          className="draft-timeline-head"
          onClick={() => setTimelineOpen((v) => !v)}
          aria-expanded={timelineOpen}
        >
          <span className="timeline-head-left">
            <span>{t.timelineToggle}</span>
            <span className="timeline-head-phase">
              {currentStep ? currentStep.label : t.draftComplete} · {draft.step}/20
            </span>
          </span>
          {timelineOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        <AnimatePresence initial={false}>
          {timelineOpen && (
            <motion.div
              key="timeline-content"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              style={{ overflow: 'hidden' }}
            >
              <div className="timeline-track-wrap">
                <div className="timeline-track">
                  {TIMELINE_GROUPS.map((group, gIdx) => (
                    <div key={group.id} className="timeline-phase-group">
                      {gIdx > 0 && <span className="timeline-divider" />}
                      <span className="tl-phase-lbl">{group.label}</span>
                      <div className="tl-phase-slots">
                        {group.steps.map((st) => {
                          const champ = getTimelineChampion(st.side, st.phase, st.slotIndex)
                          const isActive = currentStep?.step === st.step
                          return (
                            <div
                              key={st.step}
                              className={`tl-slot ${st.phase === 'ban' ? 'is-ban' : ''} ${
                                champ ? `is-filled ${st.side}` : ''
                              } ${isActive ? `is-active ${st.side}` : ''}`}
                              title={champ ? `${st.label}: ${champ.name}` : st.label}
                            >
                              {champ ? (
                                <>
                                  <img src={champ.image_url} alt={champ.name} />
                                  {st.phase === 'ban' && <span className="tl-slot-ban-slash" />}
                                </>
                              ) : (
                                <span className={`tl-slot-code ${st.side}`}>
                                  {st.side === 'blue' ? 'B' : 'R'}
                                </span>
                              )}
                              {isActive && (
                                <motion.span
                                  layoutId="timeline-active-ring"
                                  className="tl-active-ring"
                                  transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                                />
                              )}
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {predictError && <div className="draft-inline-error">{predictError}</div>}

      {/* Main 4-Zone Spatial Board */}
      <div className="draft-grid">
        {renderTeamColumn('blue')}

        {/* Center Champion Picker */}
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
              <button
                type="button"
                role="tab"
                aria-selected={sortBy === 'ai'}
                className={`seg-btn ${sortBy === 'ai' ? 'active' : ''}`}
                onClick={() => setSortBy('ai')}
                title={t.sortTitle}
              >
                {sortBy === 'ai' && (
                  <motion.span
                    layoutId="picker-sort-pill"
                    className="seg-pill-bg"
                    transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                  />
                )}
                {t.sortAi}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sortBy === 'az'}
                className={`seg-btn ${sortBy === 'az' ? 'active' : ''}`}
                onClick={() => setSortBy('az')}
              >
                {sortBy === 'az' && (
                  <motion.span
                    layoutId="picker-sort-pill"
                    className="seg-pill-bg"
                    transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                  />
                )}
                {t.sortAz}
              </button>
            </div>
          </div>

          {/* Role Filters (with Challenger role_distribution) */}
          <div className="picker-filters role-filter-row" role="tablist" aria-label="Champion roles">
            <button
              type="button"
              role="tab"
              aria-selected={activeRole === 'all'}
              className={`filter-pill ${activeRole === 'all' ? 'active' : ''}`}
              onClick={() => setActiveRole('all')}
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
                  onClick={() => setActiveRole((cur) => (cur === r ? 'all' : r))}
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

          {/* Portrait Grid */}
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
                      setActiveRole('all')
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
                        onClick={() => setSelectedChampion(isSelected ? null : champ)}
                        onDoubleClick={() => {
                          if (!disabled) commitChampion(champ)
                        }}
                        onMouseEnter={() => {
                          if (!disabled) setHoveredChampion(champ)
                        }}
                        onMouseLeave={() => setHoveredChampion(null)}
                        title={
                          isFearless
                            ? `${champ.name} — ${t.fearlessLockedLabel}`
                            : champ.name
                        }
                      >
                        <div className="champ-tile-img-wrap">
                          <img
                            src={champ.image_url}
                            alt={champ.name}
                            loading="lazy"
                          />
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

        {renderTeamColumn('red')}

        <AdvisorRail
          t={t}
          currentStep={currentStep}
          stepCount={draft.step}
          isAiTurn={isAiTurn}
          isPredicting={isPredicting}
          models={models}
          selectedModelId={selectedModelId}
          onSelectModel={setSelectedModelId}
          showCompare={showCompare}
          prediction={prediction}
          comparePrediction={comparePrediction}
          activeModel={activeModel}
          otherModel={otherModel}
          top5Recommendations={top5Recommendations}
          maxRecProb={maxRecProb}
          usedChampionIds={usedChampionIds}
          championsById={championsById}
          championsMeta={championsMeta}
          onCommitChampion={commitChampion}
          onHoverChampion={setHoveredChampion}
          onSkipBans={handleSkipBans}
        />
      </div>

      {/* Floating Bottom Lock Bar */}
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
                      className={`lock-role-btn ${isChosen ? `is-active ${currentStep.side}` : ''} ${
                        taken ? 'is-taken' : ''
                      }`}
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
                onClick={() => setSelectedChampion(null)}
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
                  commitChampion(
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

      {/* Slide-over Analysis Drawer */}
      <AnalysisDrawer isOpen={drawerOpen} onClose={() => setDrawerOpen(false)} />
    </div>
  )
}
