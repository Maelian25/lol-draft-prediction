import { AnimatePresence, motion } from 'motion/react'
import {
  ArrowLeft,
  Clock,
  Cpu,
  Gauge,
  GitCompare,
  Layers,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Swords,
  Users,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { DraftBoard } from '../components/draft/DraftBoard'
import { useDraft } from '../context/DraftContext'
import type { DraftMode, SeriesFormat } from '../types/draft'
import { shortModelLabel } from '../utils/draftAnalytics'

const SERIES_OPTIONS: { value: SeriesFormat; label: string }[] = [
  { value: 'bo1', label: 'Bo1' },
  { value: 'bo3', label: 'Bo3 Fearless' },
  { value: 'bo5', label: 'Bo5 Fearless' },
]

function SegmentedGroup<T extends string | number>({
  ariaLabel,
  layoutId,
  value,
  options,
  onChange,
}: {
  ariaLabel: string
  layoutId: string
  value: T
  options: { value: T; label: string; title?: string }[]
  onChange: (val: T) => void
}) {
  return (
    <div className="seg-group" role="tablist" aria-label={ariaLabel}>
      {options.map((opt) => {
        const active = value === opt.value
        return (
          <button
            key={String(opt.value)}
            type="button"
            role="tab"
            aria-selected={active}
            className={`seg-btn ${active ? 'active' : ''}`}
            onClick={() => onChange(opt.value)}
            title={opt.title}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                className="seg-pill-bg"
                transition={{ type: 'spring', stiffness: 460, damping: 34 }}
              />
            )}
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}

export function ArenaPage() {
  const {
    lang,
    t,
    mode,
    setMode,
    seriesFormat,
    changeSeriesFormat,
    fearlessHistory,
    fearlessLockedIds,
    nextFearlessGame,
    timerEnabled,
    setTimerEnabled,
    aiDelayMs,
    cycleAiSpeed,
    aiSimRunning,
    setAiSimRunning,
    models,
    selectedModelId,
    setSelectedModelId,
    compareMode,
    setCompareMode,
    draft,
    currentStep,
    handleReset,
    arenaStarted,
    setArenaStarted,
  } = useDraft()

  const [friendPreviewOpen, setFriendPreviewOpen] = useState(false)

  useEffect(() => () => setArenaStarted(false), [setArenaStarted])

  const modeCards: {
    id: DraftMode
    title: string
    desc: string
    icon: typeof Layers
    accent?: 'blue' | 'red'
  }[] = [
    { id: 'solo', title: t.modeSolo, desc: t.arenaSoloDesc, icon: Layers },
    { id: 'vs_ai_blue', title: t.modeBlueAi, desc: t.arenaBlueAiDesc, icon: Swords, accent: 'blue' },
    { id: 'vs_ai_red', title: t.modeRedAi, desc: t.arenaRedAiDesc, icon: Swords, accent: 'red' },
    { id: 'ai_vs_ai', title: t.modeAiVsAi, desc: t.arenaSimDesc, icon: Cpu },
  ]

  const activeModeLabel = modeCards.find((m) => m.id === mode)?.title ?? t.modeSolo

  const handleLaunch = (fresh: boolean) => {
    if (fresh && draft.step > 0) handleReset()
    if (mode === 'ai_vs_ai') setAiSimRunning(true)
    setArenaStarted(true)
  }

  return (
    <div className="page-frame compact-top arena-shell">
      <AnimatePresence mode="wait">
        {!arenaStarted ? (
          <motion.div
            key="arena-setup"
            className="arena-setup"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
          >
            <header className="page-header">
              <div>
                <h1 className="page-title">{t.arenaTitle}</h1>
                <p className="page-desc">{t.arenaSub}</p>
              </div>
            </header>

            <div className="arena-modes-grid">
              {modeCards.map((card) => {
                const Icon = card.icon
                const isSelected = mode === card.id
                return (
                  <button
                    key={card.id}
                    type="button"
                    className={`arena-mode-card ${isSelected ? 'is-selected' : ''}`}
                    onClick={() => {
                      setMode(card.id)
                      setFriendPreviewOpen(false)
                    }}
                  >
                    <div className="arena-mode-top">
                      <span
                        className={`arena-mode-icon ${
                          !isSelected && card.accent ? card.accent : ''
                        }`}
                      >
                        <Icon size={18} />
                      </span>
                      {isSelected && (
                        <span className="pill gold">
                          {lang === 'fr' ? 'Actif' : 'Active'}
                        </span>
                      )}
                    </div>
                    <h2 className="arena-mode-title">{card.title}</h2>
                    <p className="arena-mode-desc">{card.desc}</p>
                  </button>
                )
              })}

              <button
                type="button"
                className="arena-mode-card is-preview"
                onClick={() => setFriendPreviewOpen((v) => !v)}
                aria-expanded={friendPreviewOpen}
              >
                <div className="arena-mode-top">
                  <span className="arena-mode-icon">
                    <Users size={18} />
                  </span>
                  <span className="pill gold">{t.comingSoon}</span>
                </div>
                <h2 className="arena-mode-title">{t.arenaFriendTitle}</h2>
                <p className="arena-mode-desc">{t.arenaFriendDesc}</p>
              </button>
            </div>

            <AnimatePresence>
              {friendPreviewOpen && (
                <motion.div
                  key="friend-preview-note"
                  className="arena-friend-note"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                  style={{ overflow: 'hidden' }}
                >
                  <span>{t.arenaFriendDesc}</span>
                  <span className="pill gold">{t.comingSoon}</span>
                </motion.div>
              )}
            </AnimatePresence>

            <div className="arena-config-card">
              <div className="arena-config-items">
                <div className="arena-cfg-group">
                  <span className="arena-cfg-label">{t.arenaSeriesLabel}</span>
                  <SegmentedGroup
                    ariaLabel={t.arenaSeriesLabel}
                    layoutId="arena-series-pill"
                    value={seriesFormat}
                    options={SERIES_OPTIONS}
                    onChange={changeSeriesFormat}
                  />
                </div>

                {models.length > 0 && (
                  <div className="arena-cfg-group">
                    <span className="arena-cfg-label">{t.arenaModelLabel}</span>
                    <SegmentedGroup
                      ariaLabel={t.arenaModelLabel}
                      layoutId="arena-model-pill"
                      value={selectedModelId}
                      options={models.map((m) => ({
                        value: m.id,
                        label: shortModelLabel(m.label),
                        title: m.label,
                      }))}
                      onChange={setSelectedModelId}
                    />
                  </div>
                )}

                <div className="arena-cfg-group">
                  <span className="arena-cfg-label">{t.arenaClockLabel}</span>
                  <button
                    type="button"
                    className={`arena-toggle-btn ${timerEnabled ? 'is-on' : ''}`}
                    onClick={() => setTimerEnabled(!timerEnabled)}
                    aria-pressed={timerEnabled}
                  >
                    <Clock size={14} />
                    <span>{timerEnabled ? 'ON · 30s' : 'OFF'}</span>
                  </button>
                </div>

                <div className="arena-cfg-group">
                  <span className="arena-cfg-label">{t.arenaSpeedLabel}</span>
                  <button
                    type="button"
                    className="arena-toggle-btn"
                    onClick={cycleAiSpeed}
                    title={t.aiSpeedTitle}
                  >
                    <Gauge size={14} />
                    <span>{(aiDelayMs / 1000).toFixed(1)}s</span>
                  </button>
                </div>

                {models.length >= 2 && (
                  <div className="arena-cfg-group">
                    <span className="arena-cfg-label">{t.arenaCompareLabel}</span>
                    <button
                      type="button"
                      className={`arena-toggle-btn ${compareMode ? 'is-on' : ''}`}
                      onClick={() => setCompareMode(!compareMode)}
                      aria-pressed={compareMode}
                    >
                      <GitCompare size={14} />
                      <span>{t.compare}</span>
                    </button>
                  </div>
                )}
              </div>

              <div className="arena-cta-row">
                {draft.step > 0 && (
                  <button
                    type="button"
                    className="btn btn-lg"
                    onClick={() => handleLaunch(false)}
                  >
                    <span>{draft.step}/20</span>
                    <span>→</span>
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary btn-lg"
                  onClick={() => handleLaunch(true)}
                >
                  <Play size={16} />
                  <span>{t.arenaStart}</span>
                </button>
              </div>
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="arena-live"
            className="arena-shell"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="arena-live-bar">
              <div className="arena-live-left">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setArenaStarted(false)}
                >
                  <ArrowLeft size={14} />
                  <span>{t.arenaBackSetup}</span>
                </button>
                <span className="pill gold">{activeModeLabel}</span>
              </div>

              {seriesFormat !== 'bo1' && (
                <div className="arena-live-mid">
                  <span className="pill blue">
                    {seriesFormat.toUpperCase()} · G{fearlessHistory.length + 1}
                  </span>
                  <span className="pill">
                    {fearlessLockedIds.size} {t.fearlessLockedLabel}
                  </span>
                  {!currentStep && (
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={nextFearlessGame}
                    >
                      <SkipForward size={13} />
                      <span>{t.fearlessNextGame}</span>
                    </button>
                  )}
                  {fearlessHistory.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      onClick={() => changeSeriesFormat(seriesFormat)}
                      title={t.fearlessResetSeries}
                    >
                      <RotateCcw size={13} />
                    </button>
                  )}
                </div>
              )}

              <div className="arena-live-right">
                <button
                  type="button"
                  className={`btn btn-sm draft-action-btn ${timerEnabled ? 'is-active' : ''}`}
                  onClick={() => setTimerEnabled(!timerEnabled)}
                  title={timerEnabled ? t.timerOnTitle : t.timerOffTitle}
                >
                  <Clock size={13} />
                  <span>30s</span>
                </button>

                {models.length >= 2 && (
                  <button
                    type="button"
                    className={`btn btn-sm draft-action-btn ${compareMode ? 'is-active' : ''}`}
                    onClick={() => setCompareMode(!compareMode)}
                    title={t.compareTitle}
                  >
                    <GitCompare size={13} />
                    <span>{t.compare}</span>
                  </button>
                )}

                {mode === 'ai_vs_ai' && (
                  <>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={cycleAiSpeed}
                      title={t.aiSpeedTitle}
                    >
                      <Gauge size={13} />
                      <span>{(aiDelayMs / 1000).toFixed(1)}s</span>
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${aiSimRunning ? 'btn-primary' : ''}`}
                      onClick={() => setAiSimRunning(!aiSimRunning)}
                    >
                      {aiSimRunning ? <Pause size={13} /> : <Play size={13} />}
                      <span>{aiSimRunning ? t.pause : t.play}</span>
                    </button>
                  </>
                )}
              </div>
            </div>

            <DraftBoard variant="arena" />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
