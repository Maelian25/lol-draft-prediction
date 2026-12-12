import { RotateCcw, Sparkles, Undo2 } from 'lucide-react'
import { DRAFT_SEQUENCE, type DraftStep } from '../types/draft'

interface DraftHeaderProps {
  currentStepIndex: number
  currentStep: DraftStep | null
  blueWinrate: number | null
  redWinrate: number | null
  canUndo: boolean
  canAutoPick: boolean
  isPredicting: boolean
  onUndo: () => void
  onReset: () => void
  onAutoPick: () => void
}

export function DraftHeader({
  currentStepIndex,
  currentStep,
  blueWinrate,
  redWinrate,
  canUndo,
  canAutoPick,
  isPredicting,
  onUndo,
  onReset,
  onAutoPick,
}: DraftHeaderProps) {
  const bluePct = blueWinrate !== null ? Math.round(blueWinrate * 1000) / 10 : 50
  const redPct = redWinrate !== null ? Math.round(redWinrate * 1000) / 10 : 50

  const phaseTitle = currentStep
    ? `${currentStep.phase === 'ban' ? 'PHASE DE BAN' : 'PHASE DE PICK'} • ${
        currentStep.side === 'blue' ? 'BLUE SIDE' : 'RED SIDE'
      }`
    : 'DRAFT TERMINÉE'

  return (
    <header className="draft-header">
      <div className="header-top">
        <div className="brand">
          <span className="brand-badge">SOLO DRAFT</span>
          <h1>CHAMPION SELECT</h1>
        </div>

        <div className={`turn-banner ${currentStep ? currentStep.side : 'done'}`}>
          <span className="turn-step">
            {currentStep ? `STEP ${currentStepIndex + 1} / 20` : '20 / 20'}
          </span>
          <span className="turn-title">{phaseTitle}</span>
        </div>

        <div className="header-actions">
          <button
            className="btn btn-ghost"
            onClick={onUndo}
            disabled={!canUndo}
            title="Annuler la dernière action"
          >
            <Undo2 size={16} />
            Undo
          </button>
          <button
            className="btn btn-gold"
            onClick={onAutoPick}
            disabled={!canAutoPick || isPredicting}
            title="Laisser l'IA choisir le Top 1 pour ce tour"
          >
            <Sparkles size={16} />
            Auto IA
          </button>
          <button
            className="btn btn-danger-ghost"
            onClick={onReset}
            title="Recommencer la draft"
          >
            <RotateCcw size={16} />
            Reset
          </button>
        </div>
      </div>

      {/* Winrate prediction bar */}
      <div className="winrate-bar-wrap">
        <span className="wr-label blue">BLUE {bluePct.toFixed(1)}%</span>
        <div className="winrate-track">
          <div
            className="winrate-fill-blue"
            style={{ width: `${bluePct}%` }}
          />
        </div>
        <span className="wr-label red">{redPct.toFixed(1)}% RED</span>
      </div>

      {/* 20-step timeline */}
      <div className="timeline">
        {DRAFT_SEQUENCE.map((s) => {
          const status =
            s.step < currentStepIndex
              ? 'done'
              : s.step === currentStepIndex
                ? 'active'
                : 'upcoming'
          return (
            <div
              key={s.step}
              className={`timeline-dot ${s.side} ${s.phase} ${status}`}
              title={`${s.step + 1}. ${s.label}`}
            >
              <span>{s.phase === 'ban' ? 'B' : 'P'}</span>
            </div>
          )
        })}
      </div>
    </header>
  )
}
