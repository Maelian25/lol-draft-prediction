import { BookmarkPlus, Bot, Cpu, FileText, Pause, Play, RotateCcw, ShieldBan, Sparkles, Timer, Undo2, User } from 'lucide-react'
import type { TranslationDict } from '../i18n/translations'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type DraftMode,
  type DraftState,
  type DraftStep,
  type SeriesFormat,
} from '../types/draft'

interface DraftHeaderProps {
  draft: DraftState
  currentStepIndex: number
  currentStep: DraftStep | null
  mode: DraftMode
  onModeChange: (mode: DraftMode) => void
  blueWinrate: number | null
  redWinrate: number | null
  winrateDelta: number | null
  canUndo: boolean
  canAutoPick: boolean
  isPredicting: boolean
  isAiTurn: boolean
  aiSimRunning: boolean
  aiDelayMs: number
  timerEnabled: boolean
  secondsLeft: number
  seriesFormat: SeriesFormat
  seriesGameNumber: number
  fearlessLockedCount: number
  previewChampion?: Champion | null
  t: TranslationDict
  onChangeSeriesFormat: (fmt: SeriesFormat) => void
  onToggleAiSim: () => void
  onCycleAiSpeed: () => void
  onToggleTimer: () => void
  onUndo: () => void
  onReset: () => void
  onAutoPick: () => void
  onSaveDraft: () => void
  onOpenSummary: () => void
}

function getSlotChampion(draft: DraftState, s: DraftStep): Champion | null {
  if (s.phase === 'ban') {
    return s.side === 'blue' ? draft.blueBans[s.slotIndex] : draft.redBans[s.slotIndex]
  }
  return s.side === 'blue'
    ? draft.bluePicks[s.slotIndex].champion
    : draft.redPicks[s.slotIndex].champion
}

export function DraftHeader({
  draft,
  currentStepIndex,
  currentStep,
  mode,
  onModeChange,
  blueWinrate,
  redWinrate,
  winrateDelta,
  canUndo,
  canAutoPick,
  isPredicting,
  isAiTurn,
  aiSimRunning,
  aiDelayMs,
  timerEnabled,
  secondsLeft,
  seriesFormat,
  seriesGameNumber,
  fearlessLockedCount,
  previewChampion,
  t,
  onChangeSeriesFormat,
  onToggleAiSim,
  onCycleAiSpeed,
  onToggleTimer,
  onUndo,
  onReset,
  onAutoPick,
  onSaveDraft,
  onOpenSummary,
}: DraftHeaderProps) {
  const bluePct = blueWinrate !== null ? Math.round(blueWinrate * 1000) / 10 : 50
  const redPct = redWinrate !== null ? Math.round(redWinrate * 1000) / 10 : 50

  const phaseTitle = currentStep
    ? `${currentStep.phase === 'ban' ? t.banLabel : t.pickLabel} · ${
        currentStep.side === 'blue' ? t.blueLabel : t.redLabel
      }`
    : t.draftComplete

  const deltaLabel =
    winrateDelta !== null && Math.abs(winrateDelta) >= 0.001
      ? `${winrateDelta > 0 ? '+' : ''}${(winrateDelta * 100).toFixed(1)}%`
      : null

  return (
    <header className="draft-header">
      <div className="header-top">
        <div className="header-left">
          <div className="mode-switcher" role="group">
            <button
              className={`mode-btn ${mode === 'solo' ? 'active' : ''}`}
              onClick={() => onModeChange('solo')}
            >
              <User size={13} />
              <span>{t.modeSolo}</span>
            </button>
            <button
              className={`mode-btn ${mode === 'vs_ai_blue' ? 'active' : ''}`}
              onClick={() => onModeChange('vs_ai_blue')}
            >
              <Bot size={13} />
              <span>{t.modeBlueAi}</span>
            </button>
            <button
              className={`mode-btn ${mode === 'vs_ai_red' ? 'active' : ''}`}
              onClick={() => onModeChange('vs_ai_red')}
            >
              <Bot size={13} />
              <span>{t.modeRedAi}</span>
            </button>
            <button
              className={`mode-btn ${mode === 'ai_vs_ai' ? 'active' : ''}`}
              onClick={() => onModeChange('ai_vs_ai')}
            >
              <Cpu size={13} />
              <span>{t.modeAiVsAi}</span>
            </button>
          </div>

          {mode !== 'ai_vs_ai' && (
            <button
              className={`timer-toggle-btn ${timerEnabled ? 'active' : ''}`}
              onClick={onToggleTimer}
              title={timerEnabled ? t.timerOnTitle : t.timerOffTitle}
            >
              <Timer size={13} />
              <span>{t.timerLabel}</span>
            </button>
          )}

          <div className="series-switcher" role="group" aria-label="Fearless Series">
            {(['bo1', 'bo3', 'bo5'] as SeriesFormat[]).map((fmt) => (
              <button
                key={fmt}
                className={`series-btn ${seriesFormat === fmt ? 'active' : ''}`}
                onClick={() => onChangeSeriesFormat(fmt)}
              >
                {fmt.toUpperCase()}
              </button>
            ))}
            {seriesFormat !== 'bo1' && (
              <span className="series-game-tag" title={`${fearlessLockedCount} ${t.fearlessLockedLabel}`}>
                G{seriesGameNumber}
                {fearlessLockedCount > 0 && (
                  <>
                    {' · '}
                    <ShieldBan size={10} />
                    {fearlessLockedCount}
                  </>
                )}
              </span>
            )}
          </div>
        </div>

        <div className={`turn-banner ${currentStep ? currentStep.side : 'done'} ${currentStep?.phase ?? ''}`}>
          <span className="turn-pulse-dot" />
          <span className="turn-step">
            {currentStep ? `${currentStepIndex + 1}/20` : '20/20'}
          </span>
          <span className="turn-title">
            {mode === 'ai_vs_ai' && currentStep && !aiSimRunning
              ? t.aiPaused
              : isAiTurn
                ? t.aiThinking
                : phaseTitle}
          </span>
          {timerEnabled && currentStep && !isAiTurn && (
            <span className={`turn-timer-badge ${secondsLeft <= 7 ? 'urgent' : ''}`}>
              <svg className="timer-ring-svg" viewBox="0 0 20 20" aria-hidden="true">
                <circle className="timer-ring-track" cx="10" cy="10" r="8" />
                <circle
                  className="timer-ring-fill"
                  cx="10"
                  cy="10"
                  r="8"
                  strokeDasharray="50.26"
                  strokeDashoffset={50.26 * (1 - secondsLeft / 30)}
                />
              </svg>
              <span>{secondsLeft}s</span>
            </span>
          )}
          {deltaLabel && (
            <span className={`delta-chip ${winrateDelta! >= 0 ? 'pos' : 'neg'}`}>
              {deltaLabel}
            </span>
          )}
        </div>

        <div className="header-actions">
          <button
            className="btn btn-ghost"
            onClick={onUndo}
            disabled={!canUndo}
            title={t.undoTitle}
          >
            <Undo2 size={14} />
            <span>{t.undo}</span>
          </button>
          {mode === 'ai_vs_ai' && currentStep ? (
            <>
              <button
                className="btn btn-ghost"
                onClick={onCycleAiSpeed}
                title={t.aiSpeedTitle}
              >
                <span>{(aiDelayMs / 1000).toFixed(1)}s</span>
              </button>
              <button className="btn btn-primary" onClick={onToggleAiSim}>
                {aiSimRunning ? <Pause size={14} /> : <Play size={14} />}
                <span>{aiSimRunning ? t.pause : t.play}</span>
              </button>
            </>
          ) : (
            <button
              className="btn btn-primary"
              onClick={onAutoPick}
              disabled={!canAutoPick || isPredicting}
              title={t.autoAiTitle}
            >
              <Sparkles size={14} />
              <span>{t.autoAi}</span>
            </button>
          )}
          <button
            className="btn btn-ghost"
            onClick={onSaveDraft}
            disabled={currentStepIndex === 0}
            title={t.saveTitle}
          >
            <BookmarkPlus size={14} />
            <span>{t.save}</span>
          </button>
          <button
            className="btn btn-ghost"
            onClick={onOpenSummary}
            disabled={currentStepIndex === 0}
            title={t.summary}
          >
            <FileText size={14} />
            <span>{t.summary}</span>
          </button>
          <button className="btn btn-ghost" onClick={onReset} title={t.resetTitle}>
            <RotateCcw size={14} />
            <span>{t.reset}</span>
          </button>
        </div>
      </div>

      {/* Live Tug-of-War Winrate Gauge */}
      <div className="winrate-bar-wrap">
        <div className="wr-side-readout blue">
          <span className="wr-side-tag">{t.blueLabel}</span>
          <strong className="wr-pct-num">{bluePct.toFixed(1)}%</strong>
        </div>
        <div className="winrate-track">
          <div className="winrate-fill-blue" style={{ width: `${bluePct}%` }} />
          <div className="winrate-tick t25" />
          <div className="winrate-midline" />
          <div className="winrate-tick t75" />
          <div className="winrate-clash-node" style={{ left: `${bluePct}%` }} />
        </div>
        <div className="wr-side-readout red">
          <strong className="wr-pct-num">{redPct.toFixed(1)}%</strong>
          <span className="wr-side-tag">{t.redLabel}</span>
        </div>
      </div>

      {/* 20-step Broadcast Timeline */}
      <div className="timeline">
        {DRAFT_SEQUENCE.map((s) => {
          const status =
            s.step < currentStepIndex
              ? 'done'
              : s.step === currentStepIndex
                ? 'active'
                : 'upcoming'
          const champ = getSlotChampion(draft, s)
          const ghost = status === 'active' && !champ ? previewChampion : null

          return (
            <div
              key={s.step}
              className={`timeline-dot ${s.side} ${s.phase} ${status} ${
                s.step === 6 || s.step === 12 || s.step === 16 ? 'phase-start' : ''
              } ${ghost ? 'previewing' : ''}`}
              title={`${s.step + 1}. ${s.label}${champ ? ` — ${champ.name}` : ''}`}
            >
              <span className="tl-step-num">{s.step + 1}</span>
              {champ ? (
                <>
                  <img src={champ.image_url} alt={champ.name} />
                  {s.phase === 'ban' && <span className="tl-ban-tag">BAN</span>}
                </>
              ) : ghost ? (
                <img src={ghost.image_url} alt={ghost.name} className="tl-ghost-img" />
              ) : (
                <span className="tl-empty-code">{s.phase === 'ban' ? 'B' : 'P'}</span>
              )}
            </div>
          )
        })}
      </div>
    </header>
  )
}
