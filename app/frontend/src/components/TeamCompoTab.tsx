import { AlertTriangle, CheckCircle2, Shield } from 'lucide-react'
import { useMemo } from 'react'
import type { TranslationDict } from '../i18n/translations'
import type { DraftScores, DraftState, WinratePoint } from '../types/draft'
import { analyzeTeamProfile } from '../utils/draftAnalytics'

const CLASSES = ['Fighter', 'Tank', 'Mage', 'Assassin', 'Marksman', 'Support']
const SHORT_CLS: Record<string, string> = {
  Fighter: 'FGT',
  Tank: 'TNK',
  Mage: 'MGE',
  Assassin: 'ASN',
  Marksman: 'MRK',
  Support: 'SUP',
}

interface TeamCompoTabProps {
  draft: DraftState
  winrateHistory: WinratePoint[]
  draftScores?: DraftScores
  t: TranslationDict
}

export function TeamCompoTab({
  draft,
  winrateHistory,
  draftScores,
  t,
}: TeamCompoTabProps) {
  const bluePicks = draft.bluePicks.filter((p) => p.champion !== null)
  const redPicks = draft.redPicks.filter((p) => p.champion !== null)

  const blueProfile = useMemo(
    () => analyzeTeamProfile(draft.bluePicks, t),
    [draft.bluePicks, t]
  )
  const redProfile = useMemo(
    () => analyzeTeamProfile(draft.redPicks, t),
    [draft.redPicks, t]
  )

  if (bluePicks.length === 0 && redPicks.length === 0) {
    return <div className="wr-chart-empty">{t.compoEmpty}</div>
  }

  const countTags = (picks: DraftState['bluePicks']) => {
    const map = new Map<string, number>()
    for (const slot of picks) {
      if (!slot.champion) continue
      for (const tg of slot.champion.tags) {
        map.set(tg, (map.get(tg) ?? 0) + 1)
      }
    }
    return map
  }

  const blueTags = countTags(draft.bluePicks)
  const redTags = countTags(draft.redPicks)

  // Radar geometry (6 axes)
  const cx = 110
  const cy = 86
  const maxR = 58
  const maxTagCount = 3.5

  const polarPoint = (axisIdx: number, radius: number) => {
    const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI) / CLASSES.length
    return {
      x: cx + Math.cos(angle) * radius,
      y: cy + Math.sin(angle) * radius,
    }
  }

  const buildPolygon = (tags: Map<string, number>) =>
    CLASSES.map((cls, i) => {
      const val = Math.min(maxTagCount, tags.get(cls) ?? 0)
      const r = 6 + (val / maxTagCount) * (maxR - 6)
      const pt = polarPoint(i, r)
      return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`
    }).join(' ')

  const buildRing = (ratio: number) =>
    CLASSES.map((_, i) => {
      const pt = polarPoint(i, maxR * ratio)
      return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`
    }).join(' ')

  // Find pick with largest single-step blue winrate delta
  let bestSwing: { label: string; delta: number } | null = null
  for (let i = 1; i < winrateHistory.length; i++) {
    const delta = winrateHistory[i].blueWinrate - winrateHistory[i - 1].blueWinrate
    if (!bestSwing || Math.abs(delta) > Math.abs(bestSwing.delta)) {
      bestSwing = { label: winrateHistory[i].label, delta }
    }
  }

  const hasMatrices =
    draftScores &&
    (draftScores.blue_synergy !== null ||
      draftScores.red_synergy !== null ||
      draftScores.counter_score !== null)

  return (
    <div className="compo-tab">
      {/* 6-Axis Tactical Radar */}
      <div className="compo-section radar-card">
        <div className="compo-head">
          <span>{t.compoRadar}</span>
          <span className="compo-legend">
            <span className="blue-txt">{t.blueLabel}</span> ·{' '}
            <span className="red-txt">{t.redLabel}</span>
          </span>
        </div>
        <svg viewBox="0 0 220 172" className="compo-radar-svg">
          {[0.33, 0.66, 1].map((ratio) => (
            <polygon
              key={ratio}
              points={buildRing(ratio)}
              fill="none"
              stroke="var(--chart-grid)"
              strokeWidth="1"
            />
          ))}
          {CLASSES.map((cls, i) => {
            const end = polarPoint(i, maxR)
            const lbl = polarPoint(i, maxR + 15)
            return (
              <g key={cls}>
                <line
                  x1={cx}
                  y1={cy}
                  x2={end.x}
                  y2={end.y}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                />
                <text
                  x={lbl.x}
                  y={lbl.y}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fill="var(--text-muted)"
                  fontSize="8"
                  fontWeight="700"
                >
                  {SHORT_CLS[cls] ?? cls}
                </text>
              </g>
            )
          })}
          {redPicks.length > 0 && (
            <polygon
              points={buildPolygon(redTags)}
              fill="var(--red-dim)"
              stroke="var(--red)"
              strokeWidth="1.6"
            />
          )}
          {bluePicks.length > 0 && (
            <polygon
              points={buildPolygon(blueTags)}
              fill="var(--blue-dim)"
              stroke="var(--blue)"
              strokeWidth="1.6"
            />
          )}
        </svg>
      </div>

      {/* Physical / Magic Damage & Frontline Split */}
      <div className="compo-section">
        <div className="compo-head">
          <span>{t.compoDamageSplit}</span>
          <span className="compo-legend">AD / AP</span>
        </div>

        {[
          { label: t.blueLabel, cls: 'blue-txt', prof: blueProfile },
          { label: t.redLabel, cls: 'red-txt', prof: redProfile },
        ].map(({ label, cls, prof }) => (
          <div key={label} className="compo-dmg-block">
            <div className="dmg-mix-head">
              <strong className={cls}>{label}</strong>
              <span>
                {prof.physicalPct}% AD · {prof.magicPct}% AP · <Shield size={10} />{' '}
                {prof.frontlineCount}
              </span>
            </div>
            <div className="dmg-mix-track">
              <div
                className="dmg-mix-ad"
                style={{ width: `${prof.physicalPct}%` }}
              />
              <div className="dmg-mix-ap" style={{ width: `${prof.magicPct}%` }} />
            </div>
            {prof.alerts.length > 0 && (
              <div className="team-alerts-row">
                {prof.alerts.map((al) => (
                  <span key={al.id} className={`tactical-chip ${al.tone}`}>
                    {al.tone === 'warn' ? (
                      <AlertTriangle size={10} />
                    ) : (
                      <CheckCircle2 size={10} />
                    )}
                    <span>{al.label}</span>
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="compo-section">
        <div className="compo-head">
          <span>{t.compoBalance}</span>
          <span className="compo-legend">
            <span className="blue-txt">{t.blueLabel}</span> /{' '}
            <span className="red-txt">{t.redLabel}</span>
          </span>
        </div>

        <div className="compo-rows">
          {CLASSES.map((cls) => {
            const b = blueTags.get(cls) ?? 0
            const r = redTags.get(cls) ?? 0
            const maxVal = 4
            return (
              <div key={cls} className="compo-row">
                <span className="compo-count blue-txt">{b}</span>
                <div className="compo-split-bar">
                  <div className="split-half left">
                    <div
                      className="split-fill blue"
                      style={{ width: `${Math.min(100, (b / maxVal) * 100)}%` }}
                    />
                  </div>
                  <span className="compo-cls">{cls}</span>
                  <div className="split-half right">
                    <div
                      className="split-fill red"
                      style={{ width: `${Math.min(100, (r / maxVal) * 100)}%` }}
                    />
                  </div>
                </div>
                <span className="compo-count red-txt">{r}</span>
              </div>
            )
          })}
        </div>
      </div>

      {bestSwing && Math.abs(bestSwing.delta) >= 0.001 && (
        <div className="compo-stat-card">
          <span className="compo-stat-label">{t.turningPoint}</span>
          <div className="compo-stat-val">
            <span>{bestSwing.label}</span>
            <strong className={bestSwing.delta >= 0 ? 'blue-txt' : 'red-txt'}>
              {bestSwing.delta > 0 ? '+' : ''}
              {(bestSwing.delta * 100).toFixed(1)}%
            </strong>
          </div>
        </div>
      )}

      {hasMatrices && draftScores && (
        <div className="compo-stat-card">
          <span className="compo-stat-label">{t.synergyMatrixLabel}</span>
          <div className="matrix-grid">
            <div>
              <span>{t.blueSynergy}</span>
              <strong className="blue-txt">
                {((draftScores.blue_synergy ?? 0) * 100).toFixed(1)}%
              </strong>
            </div>
            <div>
              <span>{t.redSynergy}</span>
              <strong className="red-txt">
                {((draftScores.red_synergy ?? 0) * 100).toFixed(1)}%
              </strong>
            </div>
            <div>
              <span>{t.counterEdge}</span>
              <strong>{(draftScores.counter_score ?? 0).toFixed(3)}</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
