import { Check, Copy, Download, FastForward, Link2, Pause, Play, RotateCcw, Trophy, X } from 'lucide-react'
import { motion } from 'motion/react'
import { useEffect, useMemo, useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import {
  DRAFT_SEQUENCE,
  ROLE_LABELS,
  type DraftState,
  type PredictionResponse,
  type SeriesFormat,
  type WinratePoint,
} from '../types/draft'
import { RoleIcon } from './RoleIcon'
import { WinrateChart } from './WinrateChart'

interface DraftSummaryModalProps {
  draft: DraftState
  prediction: PredictionResponse | null
  winrateHistory: WinratePoint[]
  seriesFormat: SeriesFormat
  seriesGameNumber: number
  t: TranslationDict
  onClose: () => void
  onReset: () => void
  onNextFearlessGame: () => void
}

export function DraftSummaryModal({
  draft,
  prediction,
  winrateHistory,
  seriesFormat,
  seriesGameNumber,
  t,
  onClose,
  onReset,
  onNextFearlessGame,
}: DraftSummaryModalProps) {
  const [copied, setCopied] = useState(false)
  const [linkCopied, setLinkCopied] = useState(false)
  const maxStep = Math.max(1, winrateHistory.length)
  const [replayStep, setReplayStep] = useState(maxStep)
  const [isReplaying, setIsReplaying] = useState(false)

  useEffect(() => {
    setReplayStep(winrateHistory.length)
  }, [winrateHistory.length])

  useEffect(() => {
    if (!isReplaying) return
    if (replayStep >= maxStep) {
      setIsReplaying(false)
      return
    }
    const timer = window.setTimeout(() => {
      setReplayStep((s) => Math.min(maxStep, s + 1))
    }, 520)
    return () => window.clearTimeout(timer)
  }, [isReplaying, replayStep, maxStep])

  const displayed = useMemo(() => {
    if (winrateHistory.length === 0 || replayStep >= winrateHistory.length) {
      return {
        bluePicks: draft.bluePicks,
        redPicks: draft.redPicks,
        timeline: winrateHistory,
      }
    }
    const bluePicks = draft.bluePicks.map((p, i) => {
      const seq = DRAFT_SEQUENCE.find(
        (d) => d.side === 'blue' && d.phase === 'pick' && d.slotIndex === i
      )
      return seq && seq.step < replayStep ? p : { champion: null, role: null }
    })
    const redPicks = draft.redPicks.map((p, i) => {
      const seq = DRAFT_SEQUENCE.find(
        (d) => d.side === 'red' && d.phase === 'pick' && d.slotIndex === i
      )
      return seq && seq.step < replayStep ? p : { champion: null, role: null }
    })
    return {
      bluePicks,
      redPicks,
      timeline: winrateHistory.slice(0, replayStep),
    }
  }, [draft, winrateHistory, replayStep])

  const activePoint = displayed.timeline[displayed.timeline.length - 1]
  const blueWr = activePoint ? activePoint.blueWinrate : (prediction?.blue_winrate ?? 0.5)
  const redWr = 1 - blueWr
  const winner = blueWr >= 0.5 ? t.blueTeam : t.redTeam

  const maxGames = seriesFormat === 'bo5' ? 5 : seriesFormat === 'bo3' ? 3 : 1
  const canNextFearless =
    seriesFormat !== 'bo1' && seriesGameNumber < maxGames && draft.step >= 20

  const buildMarkdownSummary = () => {
    const fmtPicks = (picks: DraftState['bluePicks']) =>
      picks
        .map((p, i) =>
          p.champion
            ? `- ${p.role !== null ? ROLE_LABELS[p.role] : `P${i + 1}`}: **${p.champion.name}**`
            : `- P${i + 1}: —`
        )
        .join('\n')

    const fmtBans = (bans: DraftState['blueBans']) =>
      bans.map((b) => b?.name ?? '—').join(', ')

    return [
      `# LoL Draft Summary (${(blueWr * 100).toFixed(1)}% ${t.blueLabel} vs ${(redWr * 100).toFixed(1)}% ${t.redLabel})`,
      `${t.advantage}: **${winner}**`,
      '',
      `## ${t.blueTeam}`,
      `${t.bans}: ${fmtBans(draft.blueBans)}`,
      fmtPicks(draft.bluePicks),
      '',
      `## ${t.redTeam}`,
      `${t.bans}: ${fmtBans(draft.redBans)}`,
      fmtPicks(draft.redPicks),
    ].join('\n')
  }

  const handleCopy = async () => {
    await navigator.clipboard.writeText(buildMarkdownSummary())
    setCopied(true)
    setTimeout(() => setCopied(false), 1800)
  }

  const handleCopyShareLink = async () => {
    const compact = {
      s: draft.step,
      bb: draft.blueBans.map((c) => c?.id ?? null),
      rb: draft.redBans.map((c) => c?.id ?? null),
      bp: draft.bluePicks.map((p) => (p.champion ? [p.champion.id, p.role] : null)),
      rp: draft.redPicks.map((p) => (p.champion ? [p.champion.id, p.role] : null)),
    }
    const encoded = btoa(JSON.stringify(compact))
    const url = `${window.location.origin}${window.location.pathname}#draft=${encoded}`
    window.history.replaceState(null, '', `#draft=${encoded}`)
    await navigator.clipboard.writeText(url)
    setLinkCopied(true)
    setTimeout(() => setLinkCopied(false), 1800)
  }

  const handleDownloadJson = () => {
    const payload = {
      blue_winrate: blueWr,
      red_winrate: redWr,
      blue_bans: draft.blueBans.map((b) => b?.name ?? null),
      red_bans: draft.redBans.map((b) => b?.name ?? null),
      blue_picks: draft.bluePicks.map((p) => ({
        champion: p.champion?.name ?? null,
        role: p.role !== null ? ROLE_LABELS[p.role] : null,
      })),
      red_picks: draft.redPicks.map((p) => ({
        champion: p.champion?.name ?? null,
        role: p.role !== null ? ROLE_LABELS[p.role] : null,
      })),
      winrate_timeline: winrateHistory.map((pt) => ({
        step: pt.step,
        label: pt.label,
        blue_winrate: pt.blueWinrate,
        champion: pt.champion?.name ?? null,
      })),
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'lol-draft-summary.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <motion.div
      className="modal-backdrop"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.16 }}
      onClick={onClose}
    >
      <motion.div
        className="modal-card"
        initial={{ opacity: 0, y: 16, scale: 0.97 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={{ opacity: 0, y: 12, scale: 0.97 }}
        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <Trophy size={22} className="gold-txt" />
            <div>
              <h2>
                {t.advantage} :{' '}
                <span className={blueWr >= 0.5 ? 'blue-txt' : 'red-txt'}>{winner}</span>
              </h2>
              <p className="modal-sub">{t.postDraftAnalysis}</p>
            </div>
          </div>

          <button
            type="button"
            className="btn btn-icon btn-ghost"
            onClick={onClose}
            aria-label={t.closeDrawer}
          >
            <X size={18} />
          </button>
        </div>

        {winrateHistory.length > 1 && (
          <div className="replay-bar">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                if (replayStep >= maxStep) setReplayStep(1)
                setIsReplaying((v) => !v)
              }}
            >
              {isReplaying ? <Pause size={13} /> : <Play size={13} />}
              <span>{t.replayTitle}</span>
            </button>
            <input
              type="range"
              min={1}
              max={maxStep}
              value={replayStep}
              onChange={(e) => {
                setIsReplaying(false)
                setReplayStep(Number(e.target.value))
              }}
              className="replay-slider"
            />
            <span className="replay-step-lbl">
              {replayStep}/{maxStep}
            </span>
          </div>
        )}

        <div className="summary-wr-hero">
          <span className="blue-txt">
            {(blueWr * 100).toFixed(1)}% {t.blueLabel}
          </span>
          <div className="wr-bar-track lg">
            <div className="wr-bar-blue" style={{ width: `${blueWr * 100}%` }} />
            <div className="wr-bar-mid" />
          </div>
          <span className="red-txt">
            {(redWr * 100).toFixed(1)}% {t.redLabel}
          </span>
        </div>

        <div className="summary-matchup">
          {(
            [
              { key: 'blue', title: t.blueTeam, bans: draft.blueBans, picks: displayed.bluePicks },
              { key: 'red', title: t.redTeam, bans: draft.redBans, picks: displayed.redPicks },
            ] as const
          ).map((team) => (
            <div key={team.key} className="summary-team">
              <div className="summary-team-head">
                <h3 className={team.key === 'blue' ? 'blue-txt' : 'red-txt'}>
                  {team.title}
                </h3>
                <div className="summary-bans-strip">
                  {team.bans.map((b, idx) => (
                    <span
                      key={idx}
                      className="summary-ban-chip"
                      title={b?.name ?? `Ban ${idx + 1}`}
                    >
                      {b ? <img src={b.image_url} alt={b.name} /> : '·'}
                    </span>
                  ))}
                </div>
              </div>
              {team.picks.map((slot, i) => (
                <div key={i} className="summary-pick-row">
                  {slot.champion && (
                    <div className="summary-row-splash" aria-hidden="true">
                      <img src={slot.champion.splash_url} alt="" />
                    </div>
                  )}
                  {slot.champion && (
                    <img
                      src={slot.champion.image_url}
                      alt={slot.champion.name}
                      className="summary-pick-avatar"
                    />
                  )}
                  <span className="summary-pick-name">{slot.champion?.name ?? '—'}</span>
                  {slot.role !== null && (
                    <span className="summary-role-badge">
                      <RoleIcon role={slot.role} size={11} />
                      {ROLE_LABELS[slot.role]}
                    </span>
                  )}
                </div>
              ))}
            </div>
          ))}
        </div>

        <WinrateChart points={displayed.timeline} t={t} height={150} />

        <div className="modal-actions">
          <div className="modal-actions-left">
            <button type="button" className="btn" onClick={handleCopyShareLink}>
              {linkCopied ? <Check size={14} /> : <Link2 size={14} />}
              <span>{linkCopied ? t.copied : t.copyShareLink}</span>
            </button>
            <button type="button" className="btn" onClick={handleCopy}>
              {copied ? <Check size={14} /> : <Copy size={14} />}
              <span>{copied ? t.copied : t.copyMarkdown}</span>
            </button>
            <button type="button" className="btn" onClick={handleDownloadJson}>
              <Download size={14} />
              <span>{t.exportJson}</span>
            </button>
          </div>

          {canNextFearless ? (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                onClose()
                onNextFearlessGame()
              }}
            >
              <FastForward size={14} />
              <span>{t.fearlessNextGame}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                onClose()
                onReset()
              }}
            >
              <RotateCcw size={14} />
              <span>{t.newDraft}</span>
            </button>
          )}
        </div>
      </motion.div>
    </motion.div>
  )
}
