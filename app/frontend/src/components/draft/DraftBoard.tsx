import { AnimatePresence, motion } from 'motion/react'
import {
  BarChart3,
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  FastForward,
  LayoutList,
  Loader2,
  Lock,
  Pause,
  Play,
  RotateCcw,
  Search,
  Shield,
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
  type PredictionResponse,
  type RoleIndex,
  type Side,
} from '../../types/draft'
import { analyzeTeamProfile, getChampionCombatInfo } from '../../utils/draftAnalytics'
import { RoleIcon } from '../RoleIcon'
import { AnalysisDrawer } from './AnalysisDrawer'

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

function getDamageTag(champ: Champion): { label: 'AD' | 'AP' | 'MIX'; cls: string } {
  const info = getChampionCombatInfo(champ)
  if (info.attack >= info.magic + 2) return { label: 'AD', cls: 'ad' }
  if (info.magic >= info.attack + 2) return { label: 'AP', cls: 'ap' }
  return { label: 'MIX', cls: 'mix' }
}

function shortModelLabel(label: string): string {
  const lower = label.toLowerCase()
  if (lower.includes('oracle')) return 'Oracle v2'
  if (lower.includes('graph')) return 'GraphNet'
  if (lower.includes('transformer')) return 'Transformer'
  if (lower.includes('mlp')) return 'MLP'
  return label
}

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
    targetRole,
    setTargetRole,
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
  const activeRole: RoleIndex | 'all' = targetRole ?? 'all'
  const setActiveRole = (val: RoleIndex | 'all' | ((cur: RoleIndex | 'all') => RoleIndex | 'all')) => {
    const next = typeof val === 'function' ? val(activeRole) : val
    setTargetRole(next === 'all' ? null : next)
  }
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

  const renderCompareColumn = (label: string, res: PredictionResponse) => {
    const items: { champion: Champion; prob: number }[] = []
    if (res.recommendations && res.recommendations.length > 0) {
      for (const r of res.recommendations) {
        if (usedChampionIds.has(r.champion_id)) continue
        const c = championsById.get(r.champion_id)
        if (!c) continue
        items.push({ champion: c, prob: r.probability })
        if (items.length === 4) break
      }
    }
    return (
      <div className="ai-compare-col">
        <div className="ai-compare-col-title">{shortModelLabel(label)}</div>
        {items.map((item, idx) => (
          <button
            key={item.champion.id}
            type="button"
            className={`ai-compare-item ${idx === 0 ? 'is-top1' : ''}`}
            disabled={!currentStep || isAiTurn}
            onClick={() => commitChampion(item.champion)}
            onMouseEnter={() => setHoveredChampion(item.champion)}
            onMouseLeave={() => setHoveredChampion(null)}
          >
            <img src={item.champion.image_url} alt={item.champion.name} />
            <div className="ai-compare-info">
              <span className="ai-compare-name">{item.champion.name}</span>
              <span className="ai-compare-pct">
                #{idx + 1} · {(item.prob * 100).toFixed(1)}%
              </span>
            </div>
          </button>
        ))}
      </div>
    )
  }

  const renderTeamColumn = (side: Side) => {
    const isBlue = side === 'blue'
    const picks = isBlue ? draft.bluePicks : draft.redPicks
    const bans = isBlue ? draft.blueBans : draft.redBans
    const profile = isBlue ? blueProfile : redProfile
    const collapsed = isBlue ? blueCollapsed : redCollapsed
    const toggleCollapsed = () =>
      isBlue ? setBlueCollapsed((v) => !v) : setRedCollapsed((v) => !v)

    const roleCounts = new Map<RoleIndex, number>()
    for (const slot of picks) {
      if (slot.champion && slot.role !== null) {
        roleCounts.set(slot.role, (roleCounts.get(slot.role) ?? 0) + 1)
      }
    }

    return (
      <section className={`team-col ${side} ${collapsed ? 'is-collapsed' : ''}`}>
        <header className="team-col-header">
          <button
            type="button"
            className="team-col-toggle"
            onClick={toggleCollapsed}
            aria-expanded={!collapsed}
          >
            <span className="team-col-title">
              <span className={`team-dot ${side}`} />
              <span>{isBlue ? t.blueTeam : t.redTeam}</span>
            </span>
            <span className="team-col-meta">
              <span className="pill">
                {teamIsAi(side) ? t.ai : t.manual}
              </span>
              <span className="team-count-tag">{profile.pickCount}/5</span>
              <span className="team-collapse-icon">
                {collapsed ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
              </span>
            </span>
          </button>
        </header>

        <div className="team-col-body">
          {/* 5 Picks */}
          <div className="pick-list">
            {picks.map((slot, idx) => {
              const isSlotActive =
                currentStep?.side === side &&
                currentStep?.phase === 'pick' &&
                currentStep?.slotIndex === idx
              const champ = slot.champion
              const showPreview = !champ && isSlotActive && !!previewChampion
              const displayChamp = champ ?? (showPreview ? previewChampion : null)
              const dmg = champ ? getDamageTag(champ) : null
              const pickCode = `${isBlue ? 'B' : 'R'}${idx + 1}`

              return (
                <div
                  key={`${side}-pick-${idx}`}
                  className={`pick-slot ${isSlotActive ? `is-active ${side}` : ''} ${
                    showPreview ? 'is-preview' : ''
                  }`}
                >
                  {displayChamp && (
                    <>
                      <div className={`pick-slot-splash ${showPreview ? 'is-preview' : ''}`}>
                        <img src={displayChamp.splash_url} alt="" />
                      </div>
                      <div className={`pick-slot-scrim ${side}`} />
                    </>
                  )}

                  {champ ? (
                    <motion.div
                      key={champ.id}
                      className="pick-slot-inner"
                      initial={{ scale: 0.94, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      transition={SPRING_LOCK}
                    >
                      <img
                        src={champ.image_url}
                        alt={champ.name}
                        className="pick-avatar"
                      />
                      <div className="pick-info">
                        <div className="pick-name-row">
                          <span className="pick-name">{champ.name}</span>
                        </div>
                        <div className="pick-sub-row">
                          <div className="role-popover-anchor">
                            <button
                              type="button"
                              className={`role-pill-btn ${
                                openRoleMenu?.side === side && openRoleMenu?.idx === idx
                                  ? 'is-open'
                                  : ''
                              }`}
                              onClick={() =>
                                setOpenRoleMenu((cur) =>
                                  cur?.side === side && cur?.idx === idx
                                    ? null
                                    : { side, idx }
                                )
                              }
                              aria-label={`${champ.name} role`}
                              aria-expanded={
                                openRoleMenu?.side === side && openRoleMenu?.idx === idx
                              }
                            >
                              <RoleIcon role={slot.role ?? (idx as RoleIndex)} size={11} />
                              <span>{ROLE_LABELS[slot.role ?? (idx as RoleIndex)]}</span>
                              <ChevronDown size={10} />
                            </button>

                            <AnimatePresence>
                              {openRoleMenu?.side === side && openRoleMenu?.idx === idx && (
                                <motion.div
                                  className={`role-popover ${isBlue ? 'align-left' : 'align-right'}`}
                                  initial={{ opacity: 0, y: 4, scale: 0.96 }}
                                  animate={{ opacity: 1, y: 0, scale: 1 }}
                                  exit={{ opacity: 0, y: 4, scale: 0.96 }}
                                  transition={{ duration: 0.14, ease: [0.22, 1, 0.36, 1] }}
                                  role="menu"
                                >
                                  {ROLES_LIST.map((r) => {
                                    const current = (slot.role ?? idx) === r
                                    const share =
                                      championsMeta[String(champ.id)]?.role_distribution?.[r]
                                    const pct =
                                      share !== undefined && share >= 0.03
                                        ? `${Math.round(share * 100)}%`
                                        : null
                                    const taken = (roleCounts.get(r) ?? 0) > 0 && !current
                                    return (
                                      <button
                                        key={r}
                                        type="button"
                                        role="menuitem"
                                        className={`role-popover-item ${
                                          current ? `is-active ${side}` : ''
                                        }`}
                                        onClick={() => {
                                          handleRoleChange(side, idx, r)
                                          setOpenRoleMenu(null)
                                        }}
                                      >
                                        <RoleIcon role={r} size={13} />
                                        <span className="role-popover-label">
                                          {ROLE_LABELS[r]}
                                        </span>
                                        {pct ? (
                                          <span className="role-popover-pct">{pct}</span>
                                        ) : taken ? (
                                          <span className="role-popover-swap">⇄</span>
                                        ) : null}
                                      </button>
                                    )
                                  })}
                                </motion.div>
                              )}
                            </AnimatePresence>
                          </div>
                          {dmg && (
                            <span className={`dmg-badge ${dmg.cls}`}>{dmg.label}</span>
                          )}
                        </div>
                      </div>
                    </motion.div>
                  ) : showPreview && previewChampion ? (
                    <div className="pick-slot-inner">
                      <img
                        src={previewChampion.image_url}
                        alt={previewChampion.name}
                        className="pick-avatar is-preview"
                      />
                      <div className="pick-info">
                        <span className="pick-name is-preview">{previewChampion.name}</span>
                        <span className="pick-name is-empty">{t.selecting}</span>
                      </div>
                    </div>
                  ) : (
                    <div className="pick-slot-inner">
                      <div
                        className={`pick-empty-code ${side} ${isSlotActive ? 'active' : ''}`}
                      >
                        {pickCode}
                      </div>
                      <span className="pick-name is-empty">
                        {isSlotActive ? t.selecting : t.freeSlot}
                      </span>
                    </div>
                  )}
                </div>
              )
            })}
          </div>

          {/* 5-Role Coverage Micro Row */}
          <div className="role-coverage-strip" title={t.roleCoverage}>
            {([0, 1, 2, 3, 4] as RoleIndex[]).map((r) => {
              const cnt = roleCounts.get(r) ?? 0
              const cls =
                cnt > 1 ? 'is-dup' : cnt === 1 ? `is-filled ${side}` : ''
              return (
                <span
                  key={r}
                  className={`role-cov-item ${cls}`}
                  title={`${ROLE_LABELS[r]} — ${
                    cnt > 1 ? t.roleDuplicate : cnt === 1 ? t.roleAssigned : t.roleFree
                  }`}
                >
                  <RoleIcon role={r} size={13} />
                </span>
              )
            })}
          </div>

          {/* 5 Bans */}
          <div className="ban-section">
            <span className="ban-section-label">{t.bans}</span>
            <div className="ban-row">
              {bans.map((banChamp, idx) => {
                const isBanActive =
                  currentStep?.side === side &&
                  currentStep?.phase === 'ban' &&
                  currentStep?.slotIndex === idx
                const showBanPreview = !banChamp && isBanActive && !!previewChampion

                return (
                  <div
                    key={`${side}-ban-${idx}`}
                    className={`ban-sq ${isBanActive ? `is-active ${side}` : ''} ${
                      showBanPreview ? 'is-preview' : ''
                    }`}
                    title={banChamp ? `${t.bannedPrefix} ${banChamp.name}` : `${t.banLabel} ${idx + 1}`}
                  >
                    {banChamp ? (
                      <motion.div
                        key={banChamp.id}
                        style={{ width: '100%', height: '100%', position: 'relative' }}
                        initial={{ scale: 0.85, opacity: 0 }}
                        animate={{ scale: 1, opacity: 1 }}
                        transition={SPRING_LOCK}
                      >
                        <img src={banChamp.image_url} alt={banChamp.name} />
                        <span className="ban-sq-slash" />
                      </motion.div>
                    ) : showBanPreview && previewChampion ? (
                      <img src={previewChampion.image_url} alt={previewChampion.name} />
                    ) : (
                      <span className="ban-sq-num">{idx + 1}</span>
                    )}
                  </div>
                )
              })}
            </div>
          </div>

          {/* Compact AD / AP Balance & Tactical Alerts */}
          {profile.pickCount > 0 && (
            <div className="team-telemetry">
              <div className="dmg-bar-head">
                <span>
                  {profile.physicalPct}% {t.adShort} · {profile.magicPct}% {t.apShort}
                </span>
                <span className="dmg-bar-front">
                  <Shield size={11} />
                  {profile.frontlineCount}
                </span>
              </div>
              <div className="dmg-bar-track">
                <div
                  className="dmg-bar-ad"
                  style={{ width: `${profile.physicalPct}%` }}
                />
                <div
                  className="dmg-bar-ap"
                  style={{ width: `${profile.magicPct}%` }}
                />
              </div>
              {profile.alerts.length > 0 && (
                <div className="team-alerts">
                  {profile.alerts.map((al) => (
                    <span key={al.id} className={`team-alert-pill ${al.tone}`}>
                      {al.label}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </section>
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

        {/* Sticky Top 5 AI Rail (becomes horizontal Top 5 strip below 1340px via CSS grid) */}
        <aside className="ai-rail" aria-label={t.aiAdvisor}>
          <div className="ai-rail-top-row">
            <div className="ai-rail-head">
              <div className="ai-rail-title-wrap">
                <Sparkles size={15} className="gold-txt" />
                <h2 className="ai-rail-title">
                  {!currentStep
                    ? t.aiAdvisor
                    : currentStep.phase === 'ban'
                      ? t.suggestedBans
                      : t.suggestedPicks}
                </h2>
              </div>
              {isPredicting && <Loader2 size={14} className="spin-icon muted-txt" />}
            </div>

            {models.length > 0 && (
              <div
                className="seg-group ai-model-switch"
                role="tablist"
                aria-label={t.arenaModelLabel}
              >
                {models.map((m) => {
                  const active = m.id === selectedModelId
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      className={`seg-btn ${active ? 'active' : ''}`}
                      onClick={() => setSelectedModelId(m.id)}
                    >
                      {active && (
                        <motion.span
                          layoutId="ai-model-switch"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                        />
                      )}
                      {shortModelLabel(m.label)}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {!currentStep ? (
            <div className="ai-rail-empty">{t.advisorDone}</div>
          ) : showCompare && prediction && comparePrediction && activeModel && otherModel ? (
            <div className="ai-compare-grid">
              {renderCompareColumn(activeModel.label, prediction)}
              {renderCompareColumn(otherModel.label, comparePrediction)}
            </div>
          ) : (
            <div className="ai-rec-list">
              <AnimatePresence mode="popLayout" initial={false}>
                {top5Recommendations.map(({ champion, rank, prob }) => {
                  const barPct = maxRecProb > 0 ? Math.max(8, (prob / maxRecProb) * 100) : 50
                  return (
                    <motion.button
                      key={champion.id}
                      layout
                      type="button"
                      className={`ai-rec-card ${rank === 1 ? 'is-top1' : ''}`}
                      disabled={!currentStep || isAiTurn}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, scale: 0.96 }}
                      transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      onClick={() => commitChampion(champion)}
                      onMouseEnter={() => setHoveredChampion(champion)}
                      onMouseLeave={() => setHoveredChampion(null)}
                    >
                      <span className="ai-rec-rank">#{rank}</span>
                      <img
                        src={champion.image_url}
                        alt={champion.name}
                        className="ai-rec-avatar"
                      />
                      <div className="ai-rec-body">
                        <div className="ai-rec-top-row">
                          <span className="ai-rec-name">{champion.name}</span>
                          {prob > 0 && (
                            <span className="ai-rec-prob">
                              {(prob * 100).toFixed(1)}%
                            </span>
                          )}
                        </div>
                        <div className="ai-rec-bar-track">
                          <div
                            className="ai-rec-bar-fill"
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                        {currentStep.phase === 'pick' && (() => {
                          const metaRole = championsMeta[String(champion.id)]?.primary_role
                          const displayRole =
                            metaRole !== null && metaRole !== undefined
                              ? metaRole
                              : rank === 1 && prediction
                                ? prediction.top_roles
                                : null
                          if (displayRole === null) return null
                          return (
                            <span className="ai-rec-role-pill">
                              <RoleIcon role={displayRole} size={10} />
                              {ROLE_LABELS[displayRole]}
                            </span>
                          )
                        })()}
                      </div>
                    </motion.button>
                  )
                })}
              </AnimatePresence>
            </div>
          )}

          {/* Role Probability Micro-bars on pick phases */}
          {currentStep?.phase === 'pick' && prediction?.role_probabilities && (
            <div className="ai-roles-box">
              <span className="ai-roles-head">{t.predictedRole}</span>
              <div className="ai-roles-list">
                {([0, 1, 2, 3, 4] as RoleIndex[]).map((r) => {
                  const pct = (prediction.role_probabilities[r] ?? 0) * 100
                  const isTop = prediction.top_roles === r
                  return (
                    <div key={r} className={`ai-role-row ${isTop ? 'is-top' : ''}`}>
                      <span className="ai-role-label">
                        <RoleIcon role={r} size={11} />
                        {ROLE_LABELS[r].slice(0, 3)}
                      </span>
                      <div className="ai-role-track">
                        <div
                          className={`ai-role-fill ${currentStep.side === 'red' ? 'red' : ''}`}
                          style={{ width: `${Math.min(100, pct)}%` }}
                        />
                      </div>
                      <span className="ai-role-pct">{pct.toFixed(0)}%</span>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {draft.step < 6 && !isAiTurn && (
            <button
              type="button"
              className="btn btn-sm btn-ghost ai-skip-bans-btn"
              onClick={handleSkipBans}
            >
              <FastForward size={13} />
              <span>{t.cmdSkipBans}</span>
            </button>
          )}
        </aside>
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
