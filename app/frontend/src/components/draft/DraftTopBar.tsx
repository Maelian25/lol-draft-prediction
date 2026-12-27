import { AnimatePresence, motion } from 'motion/react'
import {
  BarChart3,
  BookmarkPlus,
  Check,
  ChevronDown,
  ChevronUp,
  LayoutList,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Undo2,
} from 'lucide-react'
import { TURN_DURATION_SEC } from '../../context/DraftContext'
import type { TranslationDict } from '../../i18n/translations'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type DraftMode,
  type DraftState,
  type DraftStep,
  type Side,
} from '../../types/draft'

const TIMELINE_GROUPS = [
  { id: 'b1', label: 'Bans 1', steps: DRAFT_SEQUENCE.slice(0, 6) },
  { id: 'p1', label: 'Picks 1', steps: DRAFT_SEQUENCE.slice(6, 12) },
  { id: 'b2', label: 'Bans 2', steps: DRAFT_SEQUENCE.slice(12, 16) },
  { id: 'p2', label: 'Picks 2', steps: DRAFT_SEQUENCE.slice(16, 20) },
]

const TIMER_RADIUS = 13.5
const TIMER_CIRCUMFERENCE = 2 * Math.PI * TIMER_RADIUS

function getTimelineChampion(
  draft: DraftState,
  side: Side,
  phase: 'ban' | 'pick',
  slotIndex: number
): Champion | null {
  if (phase === 'ban') {
    return side === 'blue' ? draft.blueBans[slotIndex] : draft.redBans[slotIndex]
  }
  return side === 'blue'
    ? draft.bluePicks[slotIndex].champion
    : draft.redPicks[slotIndex].champion
}

interface DraftTopBarProps {
  variant: 'live' | 'arena'
  mode: DraftMode
  draft: DraftState
  currentStep: DraftStep | null
  blueWinrate: number
  winrateDelta: number | null
  isPredicting: boolean
  isAiTurn: boolean
  hasPrediction: boolean
  canUndo: boolean
  aiSimRunning: boolean
  showTimer: boolean
  secondsLeft: number
  timelineOpen: boolean
  drawerOpen: boolean
  t: TranslationDict
  onToggleAiSim: () => void
  onUndo: () => void
  onAutoPick: () => void
  onSaveSnapshot: () => void
  isSaved: boolean
  onOpenSummary: () => void
  onToggleDrawer: () => void
  onReset: () => void
  onToggleTimeline: () => void
}

export function DraftTopBar({
  variant,
  mode,
  draft,
  currentStep,
  blueWinrate,
  winrateDelta,
  isPredicting,
  isAiTurn,
  hasPrediction,
  canUndo,
  aiSimRunning,
  showTimer,
  secondsLeft,
  timelineOpen,
  drawerOpen,
  t,
  onToggleAiSim,
  onUndo,
  onAutoPick,
  onSaveSnapshot,
  isSaved,
  onOpenSummary,
  onToggleDrawer,
  onReset,
  onToggleTimeline,
}: DraftTopBarProps) {
  const blueWrPct = blueWinrate * 100
  const redWrPct = 100 - blueWrPct
  const clampedBluePct = Math.max(8, Math.min(92, blueWrPct))

  const timerRatio = Math.max(0, Math.min(1, secondsLeft / TURN_DURATION_SEC))
  const timerOffset = TIMER_CIRCUMFERENCE * (1 - timerRatio)
  const timerStateCls =
    secondsLeft <= 6 ? 'is-danger' : secondsLeft <= 12 ? 'is-warn' : ''

  return (
    <>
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

        <div className="draft-wr-center">
          <div className="wr-side-readout">
            <span className="wr-side-pct blue-txt">{blueWrPct.toFixed(1)}%</span>
            <span className="wr-side-lbl">{t.blueLabel}</span>
          </div>

          <div className="wr-bar-stack">
            <div className="wr-bar-meta">
              {winrateDelta !== null && Math.abs(winrateDelta) >= 0.0005 && (
                <span className={`wr-delta-chip ${winrateDelta >= 0 ? 'pos' : 'neg'}`}>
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
              <div className="wr-bar-blue" style={{ width: `${clampedBluePct}%` }} />
              <div className="wr-bar-mid" />
              <div className="wr-bar-node" style={{ left: `${clampedBluePct}%` }} />
            </div>
          </div>

          <div className="wr-side-readout is-red">
            <span className="wr-side-pct red-txt">{redWrPct.toFixed(1)}%</span>
            <span className="wr-side-lbl">{t.redLabel}</span>
          </div>
        </div>

        <div className="draft-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={onUndo}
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
              onClick={onToggleAiSim}
              aria-label={aiSimRunning ? t.pause : t.play}
            >
              {aiSimRunning ? <Pause size={14} /> : <Play size={14} />}
              <span className="action-label">{aiSimRunning ? t.pause : t.play}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-sm"
              onClick={onAutoPick}
              disabled={!currentStep || isAiTurn || !hasPrediction}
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
            onClick={onSaveSnapshot}
            disabled={isSaved}
            title={isSaved ? t.savedToast : t.saveTitle}
            aria-label={isSaved ? t.saved : t.save}
          >
            {isSaved ? <Check size={14} /> : <BookmarkPlus size={14} />}
            <span className="action-label">{isSaved ? t.saved : t.save}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm draft-action-btn ${!currentStep ? 'is-ready' : ''}`}
            onClick={onOpenSummary}
            aria-label={t.summary}
          >
            <LayoutList size={14} />
            <span className="action-label">{t.summary}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm draft-action-btn ${drawerOpen ? 'is-active' : ''}`}
            onClick={onToggleDrawer}
            aria-expanded={drawerOpen}
            aria-label={t.analysisDrawer}
          >
            <BarChart3 size={14} />
            <span className="action-label">{t.analysisDrawer}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={onReset}
            title={t.resetTitle}
            aria-label={t.reset}
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      <div className="draft-timeline-shell">
        <button
          type="button"
          className="draft-timeline-head"
          onClick={onToggleTimeline}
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
                          const champ = getTimelineChampion(draft, st.side, st.phase, st.slotIndex)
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
    </>
  )
}
