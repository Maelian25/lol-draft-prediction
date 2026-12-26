import { motion } from 'motion/react'
import { useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from 'react'
import type { Lang, TranslationDict } from '../i18n/translations'
import type { ModelRunOverview, TrainingPoint } from '../types/models'
import { formatLoss, formatPct } from '../utils/draftAnalytics'

export type CurveMetricKey =
  | 'val_top10'
  | 'val_top5'
  | 'val_top1'
  | 'val_loss'
  | 'val_role_acc'
  | 'val_wr_acc_late'

export interface MetricOption {
  key: CurveMetricKey
  label: string
  hint?: string
  isPercent: boolean
  higherIsBetter: boolean
}

export function shortRunName(name: string): string {
  return name.replace(/^draft_/, '').replace(/_/g, ' ')
}

interface ModelsCurvesPanelProps {
  t: TranslationDict
  lang: Lang
  sortedRuns: ModelRunOverview[]
  visibleRuns: string[]
  activeRunSet: Set<string>
  runColorMap: Map<string, string>
  metric: CurveMetricKey
  metricOptions: MetricOption[]
  onSelectMetric: (key: CurveMetricKey) => void
  onToggleRun: (name: string) => void
}

export function ModelsCurvesPanel({
  t,
  lang,
  sortedRuns,
  visibleRuns,
  activeRunSet,
  runColorMap,
  metric,
  metricOptions,
  onSelectMetric,
  onToggleRun,
}: ModelsCurvesPanelProps) {
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null)
  const svgRef = useRef<SVGSVGElement | null>(null)
  const activeMetricDef = metricOptions.find((o) => o.key === metric) ?? metricOptions[0]

  const displayedRuns = useMemo(
    () => sortedRuns.filter((r) => visibleRuns.includes(r.run_name)),
    [sortedRuns, visibleRuns]
  )

  const chartGeom = useMemo(() => {
    const W = 840
    const H = 300
    const padL = 58
    const padR = 20
    const padT = 18
    const padB = 34
    const innerW = W - padL - padR
    const innerH = H - padT - padB

    let minEpoch = Infinity
    let maxEpoch = -Infinity
    let minVal = Infinity
    let maxVal = -Infinity

    const series: {
      run: ModelRunOverview
      color: string
      points: { epoch: number; val: number }[]
    }[] = []

    for (const run of displayedRuns) {
      const pts: { epoch: number; val: number }[] = []
      for (const p of run.curve) {
        const raw = p[metric as keyof TrainingPoint]
        if (typeof raw === 'number' && Number.isFinite(raw)) {
          pts.push({ epoch: p.epoch, val: raw })
          if (p.epoch < minEpoch) minEpoch = p.epoch
          if (p.epoch > maxEpoch) maxEpoch = p.epoch
          if (raw < minVal) minVal = raw
          if (raw > maxVal) maxVal = raw
        }
      }
      if (pts.length > 0) {
        pts.sort((a, b) => a.epoch - b.epoch)
        series.push({
          run,
          color: runColorMap.get(run.run_name) ?? 'var(--blue)',
          points: pts,
        })
      }
    }

    if (series.length === 0) return null
    if (minEpoch === maxEpoch) {
      minEpoch = Math.max(0, minEpoch - 1)
      maxEpoch += 1
    }

    const spanVal = Math.max(0.002, maxVal - minVal)
    const yMin = minVal - spanVal * 0.14
    const yMax = maxVal + spanVal * 0.14
    const safeMin = activeMetricDef.isPercent ? Math.max(0, yMin) : yMin

    const xOf = (ep: number) => padL + ((ep - minEpoch) / (maxEpoch - minEpoch)) * innerW
    const yOf = (v: number) => padT + innerH - ((v - safeMin) / Math.max(1e-6, yMax - safeMin)) * innerH

    const yTicks = Array.from({ length: 5 }, (_, idx) => {
      const val = safeMin + (yMax - safeMin) * (idx / 4)
      return { val, y: yOf(val) }
    })

    const stepEp = Math.max(1, Math.ceil((maxEpoch - minEpoch) / 8))
    const xTicks: number[] = []
    for (let ep = minEpoch; ep <= maxEpoch; ep += stepEp) xTicks.push(ep)
    if (xTicks[xTicks.length - 1] !== maxEpoch) xTicks.push(maxEpoch)

    const allEpochs = Array.from(
      new Set(series.flatMap((s) => s.points.map((p) => p.epoch)))
    ).sort((a, b) => a - b)

    return { W, H, padL, padR, padT, padB, xOf, yOf, yTicks, xTicks, series, allEpochs }
  }, [displayedRuns, metric, runColorMap, activeMetricDef.isPercent])

  const handleChartMove = (e: ReactMouseEvent<SVGSVGElement>) => {
    if (!chartGeom || !svgRef.current) return
    const rect = svgRef.current.getBoundingClientRect()
    const mx = (e.clientX - rect.left) * (chartGeom.W / rect.width)
    if (mx < chartGeom.padL - 8 || mx > chartGeom.W - chartGeom.padR + 8) {
      setHoverEpoch(null)
      return
    }
    let nearest = chartGeom.allEpochs[0]
    let bestDist = Infinity
    for (const ep of chartGeom.allEpochs) {
      const d = Math.abs(chartGeom.xOf(ep) - mx)
      if (d < bestDist) {
        bestDist = d
        nearest = ep
      }
    }
    setHoverEpoch(nearest)
  }

  const formatMetricVal = (v: number | null | undefined) =>
    activeMetricDef.isPercent ? formatPct(v, 2) : formatLoss(v)

  return (
    <section className="panel md-chart-panel">
      <div className="md-chart-toolbar">
        <div>
          <h2 className="pg-section-title">{t.modelsCurvesTitle}</h2>
          <p className="pg-section-sub">
            {activeMetricDef.hint
              ? `${activeMetricDef.hint} · ${
                  activeMetricDef.higherIsBetter
                    ? lang === 'fr'
                      ? 'plus haut = mieux'
                      : 'higher is better'
                    : lang === 'fr'
                      ? 'plus bas = mieux'
                      : 'lower is better'
                }`
              : sortedRuns.length > 0
                ? `${sortedRuns.length} runs · ${lang === 'fr' ? 'survole la courbe pour inspecter chaque epoch' : 'hover chart to inspect each epoch'}`
                : t.modelsNoRuns}
          </p>
        </div>

        <div className="seg-group md-metric-segs" role="tablist">
          {metricOptions.map((opt) => {
            const isAct = metric === opt.key
            return (
              <button
                key={opt.key}
                type="button"
                role="tab"
                aria-selected={isAct}
                className={`seg-btn ${isAct ? 'active' : ''}`}
                onClick={() => onSelectMetric(opt.key)}
              >
                {isAct && (
                  <motion.span
                    layoutId="md-metric-pill"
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

      {sortedRuns.length === 0 ? (
        <div className="empty-state" style={{ padding: 'var(--sp-8)' }}>
          <p>{t.modelsNoRuns}</p>
        </div>
      ) : (
        <>
          <div className="md-run-chips">
            {sortedRuns.map((run) => {
              const isOn = visibleRuns.includes(run.run_name)
              const color = runColorMap.get(run.run_name) ?? 'var(--blue)'
              const isActiveRun = activeRunSet.has(run.run_name)
              const vals = run.curve
                .map((p) => p[metric as keyof TrainingPoint])
                .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
              const bestVal =
                vals.length > 0
                  ? activeMetricDef.higherIsBetter
                    ? Math.max(...vals)
                    : Math.min(...vals)
                  : null
              return (
                <button
                  key={run.run_name}
                  type="button"
                  className={`md-run-chip ${isOn ? 'active' : ''}`}
                  onClick={() => onToggleRun(run.run_name)}
                  title={run.run_name}
                >
                  <span
                    className="md-swatch"
                    style={{ background: isOn ? color : 'var(--ink-3)', opacity: isOn ? 1 : 0.45 }}
                  />
                  <span>{shortRunName(run.run_name)}</span>
                  {bestVal !== null && (
                    <span className="muted-txt" style={{ fontSize: '0.68rem' }}>
                      {activeMetricDef.isPercent ? formatPct(bestVal, 1) : formatLoss(bestVal)}
                    </span>
                  )}
                  {isActiveRun && (
                    <span className="gold-txt" style={{ fontWeight: 700 }}>
                      ★
                    </span>
                  )}
                </button>
              )
            })}
          </div>

          {chartGeom ? (
            <div className="md-chart-stage">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${chartGeom.W} ${chartGeom.H}`}
                className="md-chart-svg"
                onMouseMove={handleChartMove}
                onMouseLeave={() => setHoverEpoch(null)}
                role="img"
                aria-label={`${t.modelsCurvesTitle} — ${activeMetricDef.label}`}
              >
                {chartGeom.yTicks.map((tk, i) => (
                  <g key={i}>
                    <line
                      x1={chartGeom.padL}
                      y1={tk.y}
                      x2={chartGeom.W - chartGeom.padR}
                      y2={tk.y}
                      stroke="var(--chart-grid)"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={chartGeom.padL - 8}
                      y={tk.y + 4}
                      textAnchor="end"
                      fill="var(--ink-3)"
                      fontSize="11"
                      fontFamily="var(--font-mono)"
                    >
                      {activeMetricDef.isPercent ? `${(tk.val * 100).toFixed(1)}%` : tk.val.toFixed(2)}
                    </text>
                  </g>
                ))}

                {chartGeom.xTicks.map((ep) => (
                  <text
                    key={ep}
                    x={chartGeom.xOf(ep)}
                    y={chartGeom.H - 10}
                    textAnchor="middle"
                    fill="var(--ink-3)"
                    fontSize="11"
                    fontFamily="var(--font-mono)"
                  >
                    E{ep}
                  </text>
                ))}

                {chartGeom.series.map(({ run, color, points }) => {
                  const d = points
                    .map(
                      (p, idx) =>
                        `${idx === 0 ? 'M' : 'L'} ${chartGeom.xOf(p.epoch).toFixed(1)} ${chartGeom.yOf(p.val).toFixed(1)}`
                    )
                    .join(' ')
                  const bestPt = points.reduce((best, cur) =>
                    activeMetricDef.higherIsBetter
                      ? cur.val > best.val
                        ? cur
                        : best
                      : cur.val < best.val
                        ? cur
                        : best
                  )
                  return (
                    <g key={`${run.run_name}-${metric}`}>
                      <motion.path
                        d={d}
                        fill="none"
                        stroke={color}
                        strokeWidth={2.4}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        initial={{ pathLength: 0, opacity: 0.4 }}
                        animate={{ pathLength: 1, opacity: 1 }}
                        transition={{ duration: 0.48, ease: [0.22, 1, 0.36, 1] }}
                      />
                      <circle
                        cx={chartGeom.xOf(bestPt.epoch)}
                        cy={chartGeom.yOf(bestPt.val)}
                        r={3.5}
                        fill="var(--surface)"
                        stroke={color}
                        strokeWidth={2}
                      />
                    </g>
                  )
                })}

                {hoverEpoch !== null && (
                  <g>
                    <line
                      x1={chartGeom.xOf(hoverEpoch)}
                      y1={chartGeom.padT}
                      x2={chartGeom.xOf(hoverEpoch)}
                      y2={chartGeom.H - chartGeom.padB}
                      stroke="var(--ink-3)"
                      strokeWidth="1"
                      strokeDasharray="4 4"
                      opacity="0.7"
                    />
                    {chartGeom.series.map(({ run, color, points }) => {
                      const match = points.find((p) => p.epoch === hoverEpoch)
                      if (!match) return null
                      return (
                        <circle
                          key={run.run_name}
                          cx={chartGeom.xOf(match.epoch)}
                          cy={chartGeom.yOf(match.val)}
                          r={5}
                          fill={color}
                          stroke="var(--bg)"
                          strokeWidth={2}
                        />
                      )
                    })}
                  </g>
                )}
              </svg>

              {hoverEpoch !== null && (
                <div
                  className="md-tooltip"
                  style={chartGeom.xOf(hoverEpoch) > chartGeom.W * 0.62 ? { left: 68 } : { right: 24 }}
                >
                  <div className="md-tooltip-head">
                    Epoch {hoverEpoch} · {activeMetricDef.label}
                  </div>
                  {chartGeom.series.map(({ run, color, points }) => {
                    const pt = points.find((p) => p.epoch === hoverEpoch)
                    return (
                      <div key={run.run_name} className="md-tooltip-row">
                        <span className="md-tooltip-name">
                          <span className="md-swatch" style={{ background: color }} />
                          <span>{shortRunName(run.run_name)}</span>
                        </span>
                        <span className="md-tooltip-val">{pt ? formatMetricVal(pt.val) : '—'}</span>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          ) : (
            <div className="empty-state" style={{ padding: 'var(--sp-6)' }}>
              <p>
                {lang === 'fr'
                  ? 'Aucune donnée disponible pour cette métrique.'
                  : 'No data recorded for this metric.'}
              </p>
            </div>
          )}
        </>
      )}
    </section>
  )
}
