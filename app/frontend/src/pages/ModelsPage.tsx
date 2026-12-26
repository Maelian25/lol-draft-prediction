import { motion } from 'motion/react'
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Crown,
  Database,
  RefreshCw,
} from 'lucide-react'
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
} from 'react'
import { getModelsOverview } from '../api/client'
import { useDraft } from '../context/DraftContext'
import type {
  ModelDetailOverview,
  ModelRunOverview,
  ModelsOverviewResponse,
  TrainingPoint,
} from '../types/models'

type CurveMetricKey =
  | 'val_top10'
  | 'val_top5'
  | 'val_top1'
  | 'val_loss'
  | 'val_role_acc'
  | 'val_wr_acc_late'

interface MetricOption {
  key: CurveMetricKey
  label: string
  isPercent: boolean
  higherIsBetter: boolean
}

const RUN_COLORS = [
  'var(--blue)',
  'var(--gold-solid)',
  'var(--good)',
  'var(--red)',
  '#a78bfa',
  '#38bdf8',
]

function formatParams(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`
  return String(count)
}

function formatPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  return `${(val * 100).toFixed(digits)}%`
}

function formatLoss(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  return val.toFixed(4)
}

function formatDuration(minutes: number | null): string {
  if (minutes === null || !Number.isFinite(minutes)) return '—'
  const wholeMin = Math.floor(minutes)
  const sec = Math.round((minutes - wholeMin) * 60)
  return `${wholeMin}:${String(sec).padStart(2, '0')}`
}

function formatKVValue(v: string | number | boolean | undefined): string {
  if (v === undefined) return '—'
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  return String(v)
}

function shortRunName(name: string): string {
  return name.replace(/^draft_/, '').replace(/_/g, ' ')
}

function mergeSpecKeys(models: ModelDetailOverview[], field: 'architecture' | 'hyperparameters'): string[] {
  const keys: string[] = []
  const seen = new Set<string>()
  for (const m of models) {
    for (const k of Object.keys(m[field] ?? {})) {
      if (!seen.has(k)) {
        seen.add(k)
        keys.push(k)
      }
    }
  }
  return keys
}

export function ModelsPage() {
  const { t, lang } = useDraft()
  const [data, setData] = useState<ModelsOverviewResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [metric, setMetric] = useState<CurveMetricKey>('val_top10')
  const [visibleRuns, setVisibleRuns] = useState<string[]>([])
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null)
  const [runsExpanded, setRunsExpanded] = useState(false)
  const svgRef = useRef<SVGSVGElement | null>(null)

  const metricOptions: MetricOption[] = useMemo(
    () => [
      { key: 'val_top10', label: t.modelsValTop10, isPercent: true, higherIsBetter: true },
      { key: 'val_top5', label: t.modelsValTop5, isPercent: true, higherIsBetter: true },
      { key: 'val_top1', label: t.modelsValTop1, isPercent: true, higherIsBetter: true },
      { key: 'val_loss', label: t.modelsValLoss, isPercent: false, higherIsBetter: false },
      { key: 'val_role_acc', label: t.modelsRoleAcc, isPercent: true, higherIsBetter: true },
      {
        key: 'val_wr_acc_late',
        label: lang === 'fr' ? 'WR tardif Acc' : 'Late WR Acc',
        isPercent: true,
        higherIsBetter: true,
      },
    ],
    [t, lang]
  )

  const activeMetricDef =
    metricOptions.find((o) => o.key === metric) ?? metricOptions[0]

  const fetchOverview = useCallback(() => {
    setLoading(true)
    setError(null)
    getModelsOverview()
      .then((res) => {
        setData(res)
        const defaults: string[] = []
        for (const m of res.models) {
          if (m.active_run && res.runs.some((r) => r.run_name === m.active_run)) {
            if (!defaults.includes(m.active_run)) defaults.push(m.active_run)
          }
        }
        if (defaults.length === 0 && res.runs.length > 0) {
          const sorted = [...res.runs].sort(
            (a, b) => (b.best_val_top10 ?? -1) - (a.best_val_top10 ?? -1)
          )
          const bestOr = sorted.find((r) => r.family === 'oracle')
          const bestGn = sorted.find((r) => r.family === 'graphnet')
          const bestTf = sorted.find((r) => r.family === 'transformer')
          const bestMlp = sorted.find((r) => r.family === 'mlp')
          if (bestOr) defaults.push(bestOr.run_name)
          if (bestGn) defaults.push(bestGn.run_name)
          if (bestTf) defaults.push(bestTf.run_name)
          if (bestMlp) defaults.push(bestMlp.run_name)
          if (defaults.length === 0) defaults.push(sorted[0].run_name)
        }
        setVisibleRuns(defaults)
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        setLoading(false)
      })
  }, [])

  useEffect(() => {
    fetchOverview()
  }, [fetchOverview])

  const sortedRuns = useMemo(() => {
    if (!data) return []
    return [...data.runs].sort(
      (a, b) => (b.best_val_top10 ?? -1) - (a.best_val_top10 ?? -1)
    )
  }, [data])

  const activeRunSet = useMemo(() => {
    const s = new Set<string>()
    for (const m of data?.models ?? []) {
      if (m.active_run) s.add(m.active_run)
    }
    return s
  }, [data])

  const runColorMap = useMemo(() => {
    const map = new Map<string, string>()
    const used = new Set<string>()
    const prioritized = [
      ...sortedRuns.filter((r) => activeRunSet.has(r.run_name)),
      ...sortedRuns.filter((r) => !activeRunSet.has(r.run_name)),
    ]
    for (const run of prioritized) {
      if (run.family === 'oracle' && !used.has('var(--red)')) {
        map.set(run.run_name, 'var(--red)')
        used.add('var(--red)')
      } else if (run.family === 'graphnet' && !used.has('var(--good)')) {
        map.set(run.run_name, 'var(--good)')
        used.add('var(--good)')
      } else if (run.family === 'transformer' && !used.has('var(--blue)')) {
        map.set(run.run_name, 'var(--blue)')
        used.add('var(--blue)')
      } else if (run.family === 'mlp' && !used.has('var(--gold-solid)')) {
        map.set(run.run_name, 'var(--gold-solid)')
        used.add('var(--gold-solid)')
      }
    }
    const fallbackColors = RUN_COLORS.filter((c) => !used.has(c))
    let idx = 0
    for (const run of sortedRuns) {
      if (!map.has(run.run_name)) {
        const palette = fallbackColors.length > 0 ? fallbackColors : RUN_COLORS
        const candidate = palette[idx % palette.length]
        map.set(run.run_name, candidate)
        idx += 1
      }
    }
    return map
  }, [sortedRuns, activeRunSet])

  const leaderModelId = useMemo(() => {
    if (!data || data.models.length < 2) return null
    const ranked = data.models
      .filter((m) => m.best_metrics.val_top10 !== null)
      .sort(
        (a, b) => (b.best_metrics.val_top10 ?? -1) - (a.best_metrics.val_top10 ?? -1)
      )
    if (ranked.length < 2) return ranked[0]?.id ?? null
    if (
      Math.abs(
        (ranked[0].best_metrics.val_top10 ?? 0) -
          (ranked[1].best_metrics.val_top10 ?? 0)
      ) < 1e-6
    ) {
      return null
    }
    return ranked[0].id
  }, [data])

  const toggleRun = (name: string) => {
    setVisibleRuns((cur) => {
      if (cur.includes(name)) {
        if (cur.length === 1) return cur
        return cur.filter((r) => r !== name)
      }
      return [...cur, name]
    })
  }

  const displayedRuns = useMemo(
    () => sortedRuns.filter((r) => visibleRuns.includes(r.run_name)),
    [sortedRuns, visibleRuns]
  )

  // Chart Geometry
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

    if (series.length === 0) {
      return null
    }

    if (minEpoch === maxEpoch) {
      minEpoch = Math.max(0, minEpoch - 1)
      maxEpoch += 1
    }

    const spanVal = Math.max(0.002, maxVal - minVal)
    const yMin = minVal - spanVal * 0.14
    const yMax = maxVal + spanVal * 0.14
    const safeMin = activeMetricDef.isPercent ? Math.max(0, yMin) : yMin

    const xOf = (ep: number) =>
      padL + ((ep - minEpoch) / (maxEpoch - minEpoch)) * innerW
    const yOf = (v: number) =>
      padT + innerH - ((v - safeMin) / Math.max(1e-6, yMax - safeMin)) * innerH

    const yTicks = Array.from({ length: 5 }, (_, idx) => {
      const ratio = idx / 4
      const val = safeMin + (yMax - safeMin) * ratio
      return { val, y: yOf(val) }
    })

    const epochSpan = maxEpoch - minEpoch
    const stepEp = Math.max(1, Math.ceil(epochSpan / 8))
    const xTicks: number[] = []
    for (let ep = minEpoch; ep <= maxEpoch; ep += stepEp) {
      xTicks.push(ep)
    }
    if (xTicks[xTicks.length - 1] !== maxEpoch) xTicks.push(maxEpoch)

    const allEpochs = Array.from(
      new Set(series.flatMap((s) => s.points.map((p) => p.epoch)))
    ).sort((a, b) => a - b)

    return { W, H, padL, padR, padT, padB, innerW, innerH, xOf, yOf, yTicks, xTicks, series, allEpochs }
  }, [displayedRuns, metric, runColorMap, activeMetricDef.isPercent])

  const handleChartMove = (e: ReactMouseEvent<SVGSVGElement>) => {
    if (!chartGeom || !svgRef.current) return
    const rect = svgRef.current.getBoundingClientRect()
    const scaleX = chartGeom.W / rect.width
    const mx = (e.clientX - rect.left) * scaleX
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

  const archKeys = useMemo(
    () => (data ? mergeSpecKeys(data.models, 'architecture') : []),
    [data]
  )
  const hyperKeys = useMemo(
    () => (data ? mergeSpecKeys(data.models, 'hyperparameters') : []),
    [data]
  )

  const regionEntries = useMemo(() => {
    if (!data) return []
    return Object.entries(data.dataset.regions).sort((a, b) => b[1] - a[1])
  }, [data])

  const patchEntries = useMemo(() => {
    if (!data) return []
    return Object.entries(data.dataset.patches).sort((a, b) => b[0].localeCompare(a[0]))
  }, [data])

  const maxRegion = Math.max(1, ...regionEntries.map((r) => r[1]))
  const maxPatch = Math.max(1, ...patchEntries.map((p) => p[1]))

  const shownRuns = runsExpanded ? sortedRuns : sortedRuns.slice(0, 6)

  return (
    <div className="page-frame">
      <header className="page-header">
        <div>
          <h1 className="page-title">{t.modelsTitle}</h1>
          <p className="page-desc">{t.modelsSub}</p>
        </div>

        <div className="pg-header-controls">
          {data && (
            <span className="pill">
              <span className="status-dot" />
              <span className="mono">{data.device.toUpperCase()}</span>
            </span>
          )}
          <button
            type="button"
            className="btn btn-sm"
            onClick={fetchOverview}
            disabled={loading}
          >
            <RefreshCw size={13} />
            <span>{lang === 'fr' ? 'Actualiser' : 'Refresh'}</span>
          </button>
        </div>
      </header>

      {loading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-4)' }}>
          <div className="md-hero-grid">
            <div className="panel pg-skeleton" style={{ height: 248 }} />
            <div className="panel pg-skeleton" style={{ height: 248 }} />
          </div>
          <div className="panel pg-skeleton" style={{ height: 340 }} />
          <div className="md-ds-kpis">
            <div className="pg-skeleton" style={{ height: 84 }} />
            <div className="pg-skeleton" style={{ height: 84 }} />
            <div className="pg-skeleton" style={{ height: 84 }} />
            <div className="pg-skeleton" style={{ height: 84 }} />
          </div>
        </div>
      ) : error || !data ? (
        <div className="panel empty-state">
          <AlertCircle size={24} className="warn-txt" />
          <h3>
            {lang === 'fr'
              ? 'Télémétrie des modèles indisponible'
              : 'Model telemetry unavailable'}
          </h3>
          <p>
            {error ??
              (lang === 'fr'
                ? 'L’endpoint GET /models/overview n’a pas répondu.'
                : 'GET /models/overview did not return data.')}
          </p>
          <button type="button" className="btn btn-sm btn-primary" onClick={fetchOverview}>
            <RefreshCw size={13} />
            <span>{lang === 'fr' ? 'Réessayer' : 'Retry'}</span>
          </button>
        </div>
      ) : (
        <>
          {/* Hero Model Duel Cards */}
          <section className="md-hero-grid" aria-label={t.loadedModels}>
            {data.models.map((model) => {
              const isLeader = leaderModelId === model.id
              return (
                <article
                  key={model.id}
                  className={`md-model-card ${isLeader ? 'leader' : ''}`}
                >
                  <div className="md-model-top">
                    <div style={{ minWidth: 0 }}>
                      <h2 className="md-model-name">{model.name}</h2>
                      <div className="md-model-run">
                        {model.active_run ?? model.weights_source}
                      </div>
                    </div>

                    <div className="md-model-pills">
                      {isLeader && (
                        <span className="pill gold">
                          <Crown size={12} />
                          <span>{lang === 'fr' ? 'En tête' : 'Leader'}</span>
                        </span>
                      )}
                      <span
                        className={`pill ${model.weights_loaded ? 'good' : 'warn'}`}
                      >
                        {model.weights_loaded ? t.trained : t.untrained}
                      </span>
                      <span className="pill mono">{model.weights_source}</span>
                    </div>
                  </div>

                  <div className="md-scoreboard">
                    <div className="md-hero-metric">
                      <span className="pg-kpi-label">{t.modelsValTop10}</span>
                      <strong className="md-hero-num">
                        {formatPct(model.best_metrics.val_top10, 2)}
                      </strong>
                    </div>

                    <div className="md-hero-meta">
                      <span title={`${model.trainable_params.toLocaleString()} params`}>
                        {t.modelsParams}:{' '}
                        <strong className="mono" style={{ color: 'var(--ink)' }}>
                          {formatParams(model.trainable_params)}
                        </strong>
                      </span>
                      <span>
                        {t.modelsBestEpoch}:{' '}
                        <strong className="mono" style={{ color: 'var(--ink)' }}>
                          {model.best_epoch !== null ? `E${model.best_epoch}` : '—'}
                        </strong>
                      </span>
                    </div>
                  </div>

                  <div className="md-sub-metrics">
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">{t.modelsValTop5}</span>
                      <strong>{formatPct(model.best_metrics.val_top5, 2)}</strong>
                    </div>
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">{t.modelsValTop1}</span>
                      <strong>{formatPct(model.best_metrics.val_top1, 2)}</strong>
                    </div>
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">{t.modelsRoleAcc}</span>
                      <strong>{formatPct(model.best_metrics.val_role_acc, 2)}</strong>
                    </div>
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">{t.modelsLateWr}</span>
                      <strong>{formatPct(model.best_metrics.val_wr_acc_late, 2)}</strong>
                    </div>
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">{t.modelsValLoss}</span>
                      <strong>{formatLoss(model.best_metrics.val_loss)}</strong>
                    </div>
                    <div className="md-sub-tile">
                      <span className="pg-kpi-label">Late WR MAE</span>
                      <strong>
                        {model.best_metrics.val_wr_mae_late !== null
                          ? model.best_metrics.val_wr_mae_late.toFixed(4)
                          : '—'}
                      </strong>
                    </div>
                  </div>

                  <div className="md-ckpt-row">
                    <span>
                      {t.modelsCheckpoint}: {model.checkpoint_file ?? '—'}
                    </span>
                    <span>
                      {model.checkpoint_size_mb !== null
                        ? `${model.checkpoint_size_mb.toFixed(1)} MB`
                        : '—'}
                    </span>
                  </div>
                </article>
              )
            })}
          </section>

          {/* Interactive SVG Training Curves */}
          <section className="panel md-chart-panel">
            <div className="md-chart-toolbar">
              <div>
                <h2 className="pg-section-title">{t.modelsCurvesTitle}</h2>
                <p className="pg-section-sub">
                  {sortedRuns.length > 0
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
                      onClick={() => setMetric(opt.key)}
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
                    return (
                      <button
                        key={run.run_name}
                        type="button"
                        className={`md-run-chip ${isOn ? 'active' : ''}`}
                        onClick={() => toggleRun(run.run_name)}
                        title={run.run_name}
                      >
                        <span
                          className="md-swatch"
                          style={{
                            background: isOn ? color : 'var(--ink-3)',
                            opacity: isOn ? 1 : 0.45,
                          }}
                        />
                        <span>{shortRunName(run.run_name)}</span>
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
                      {/* Horizontal grid & Y axis labels */}
                      {chartGeom.yTicks.map((tk, i) => (
                        <g key={i}>
                          <line
                            x1={chartGeom.padL}
                            y1={tk.y}
                            x2={chartGeom.W - chartGeom.padR}
                            y2={tk.y}
                            stroke="var(--chart-grid)"
                            strokeWidth="1"
                          />
                          <text
                            x={chartGeom.padL - 8}
                            y={tk.y + 4}
                            textAnchor="end"
                            fill="var(--ink-3)"
                            fontSize="11"
                            fontFamily="var(--font-mono)"
                          >
                            {activeMetricDef.isPercent
                              ? `${(tk.val * 100).toFixed(1)}%`
                              : tk.val.toFixed(2)}
                          </text>
                        </g>
                      ))}

                      {/* X axis labels */}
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

                      {/* Animated curves */}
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

                      {/* Hover Crosshair */}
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
                        style={
                          chartGeom.xOf(hoverEpoch) > chartGeom.W * 0.62
                            ? { left: 68 }
                            : { right: 24 }
                        }
                      >
                        <div className="md-tooltip-head">
                          Epoch {hoverEpoch} · {activeMetricDef.label}
                        </div>
                        {chartGeom.series.map(({ run, color, points }) => {
                          const pt = points.find((p) => p.epoch === hoverEpoch)
                          return (
                            <div key={run.run_name} className="md-tooltip-row">
                              <span className="md-tooltip-name">
                                <span
                                  className="md-swatch"
                                  style={{ background: color }}
                                />
                                <span>{shortRunName(run.run_name)}</span>
                              </span>
                              <span className="md-tooltip-val">
                                {pt ? formatMetricVal(pt.val) : '—'}
                              </span>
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

          {/* Architecture & Hyperparameters side-by-side */}
          <section className="md-specs-grid">
            <div className="panel">
              <h2 className="pg-section-title">{t.modelsArchTitle}</h2>
              <div style={{ overflowX: 'auto' }}>
                <table className="md-kv-table">
                  <thead>
                    <tr>
                      <th>{lang === 'fr' ? 'Paramètre' : 'Setting'}</th>
                      {data.models.map((m) => (
                        <th key={m.id}>{m.label}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {archKeys.map((k) => (
                      <tr key={k}>
                        <td>{k}</td>
                        {data.models.map((m) => (
                          <td key={m.id} className="val">
                            {formatKVValue(m.architecture[k])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel">
              <h2 className="pg-section-title">{t.modelsHyperTitle}</h2>
              <div style={{ overflowX: 'auto' }}>
                <table className="md-kv-table">
                  <thead>
                    <tr>
                      <th>{lang === 'fr' ? 'Paramètre' : 'Setting'}</th>
                      {data.models.map((m) => (
                        <th key={m.id}>{m.label}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {hyperKeys.map((k) => (
                      <tr key={k}>
                        <td>{k}</td>
                        {data.models.map((m) => (
                          <td key={m.id} className="val">
                            {formatKVValue(m.hyperparameters[k])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* Dataset Snapshot */}
          <section className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-4)' }}>
            <div className="pg-section-head">
              <div>
                <h2 className="pg-section-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                  <Database size={18} className="gold-txt" />
                  <span>{t.modelsDatasetTitle}</span>
                </h2>
                {data.dataset.matches_file && (
                  <p className="pg-section-sub mono" style={{ marginTop: 4 }}>
                    {data.dataset.matches_file}
                  </p>
                )}
              </div>
              <span className={`pill ${data.dataset.available ? 'good' : 'warn'}`}>
                {data.dataset.num_champions}×{data.dataset.num_champions}
              </span>
            </div>

            <div className="md-ds-kpis">
              <div className="md-ds-kpi">
                <span className="pg-kpi-label">{t.modelsMatches}</span>
                <strong className="pg-kpi-value">
                  {data.dataset.total_matches.toLocaleString()}
                </strong>
                {data.dataset.missing_bans_count > 0 && (
                  <small>
                    {data.dataset.missing_bans_count.toLocaleString()} missing bans
                  </small>
                )}
              </div>

              <div className="md-ds-kpi">
                <span className="pg-kpi-label">{t.modelsStates}</span>
                <strong className="pg-kpi-value">
                  {data.dataset.game_states_total.toLocaleString()}
                </strong>
                <small>20 states / match</small>
              </div>

              <div className="md-ds-kpi">
                <span className="pg-kpi-label">{t.modelsAvgDuration}</span>
                <strong className="pg-kpi-value">
                  {formatDuration(data.dataset.avg_duration_min)}
                </strong>
                <small>mm:ss</small>
              </div>

              <div className="md-ds-kpi">
                <span className="pg-kpi-label">{t.modelsSplit}</span>
                <strong className="pg-kpi-value" style={{ fontSize: '1.45rem' }}>
                  {data.dataset.train_states > 0
                    ? `${(data.dataset.train_states / 1000).toFixed(0)}k / ${(data.dataset.val_states / 1000).toFixed(0)}k`
                    : '—'}
                </strong>
                <small>
                  {data.dataset.game_states_total > 0
                    ? `${Math.round((data.dataset.train_states / data.dataset.game_states_total) * 100)}% / ${Math.round((data.dataset.val_states / data.dataset.game_states_total) * 100)}%`
                    : '—'}
                </small>
              </div>
            </div>

            {data.dataset.blue_winrate !== null && data.dataset.red_winrate !== null && (
              <div className="md-ds-baseline">
                <div className="md-baseline-head">
                  <span>{t.modelsSideBaseline}</span>
                  <span className="muted-txt mono" style={{ fontSize: '0.72rem' }}>
                    50 / 50 ref
                  </span>
                </div>
                <div className="md-baseline-nums">
                  <span className="blue-txt">
                    Blue {(data.dataset.blue_winrate * 100).toFixed(2)}%
                  </span>
                  <span className="red-txt">
                    Red {(data.dataset.red_winrate * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="wr-bar-track lg" aria-hidden="true">
                  <div
                    className="wr-bar-blue"
                    style={{ width: `${data.dataset.blue_winrate * 100}%` }}
                  />
                  <span className="wr-bar-mid" />
                </div>
              </div>
            )}

            <div className="md-dist-grid">
              <div>
                <h3 className="pg-section-sub" style={{ fontWeight: 600, color: 'var(--ink-2)' }}>
                  {t.modelsRegions}
                </h3>
                <div className="md-bar-list">
                  {regionEntries.map(([reg, count]) => (
                    <div key={reg} className="md-bar-item">
                      <span className="md-bar-key">{reg}</span>
                      <div className="md-bar-track">
                        <div
                          className="md-bar-fill"
                          style={{ width: `${(count / maxRegion) * 100}%` }}
                        />
                      </div>
                      <span className="md-bar-val">{count.toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h3 className="pg-section-sub" style={{ fontWeight: 600, color: 'var(--ink-2)' }}>
                  {t.modelsPatches}
                </h3>
                <div className="md-bar-list">
                  {patchEntries.map(([patch, count]) => (
                    <div key={patch} className="md-bar-item">
                      <span className="md-bar-key">{patch}</span>
                      <div className="md-bar-track">
                        <div
                          className="md-bar-fill gold"
                          style={{ width: `${(count / maxPatch) * 100}%` }}
                        />
                      </div>
                      <span className="md-bar-val">{count.toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="md-artifacts-row">
              <span className="pg-section-sub" style={{ marginRight: 6 }}>
                {t.modelsArtifacts}:
              </span>
              {(
                [
                  { label: 'Synergy Matrix', ready: data.dataset.synergy_matrix_ready },
                  { label: 'Counter Matrix', ready: data.dataset.counter_matrix_ready },
                  {
                    label: 'Champion Embeddings',
                    ready: data.dataset.champion_embeddings_ready,
                  },
                ] as const
              ).map((art) => (
                <span key={art.label} className={`pill ${art.ready ? 'good' : 'warn'}`}>
                  {art.ready ? <CheckCircle2 size={12} /> : <AlertCircle size={12} />}
                  <span>{art.label}</span>
                </span>
              ))}
            </div>
          </section>

          {/* All Runs Table */}
          {sortedRuns.length > 0 && (
            <section style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}>
              <div className="pg-section-head">
                <h2 className="pg-section-title">{t.modelsAllRuns}</h2>
                {sortedRuns.length > 6 && (
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => setRunsExpanded((v) => !v)}
                  >
                    {runsExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                    <span>
                      {runsExpanded
                        ? lang === 'fr'
                          ? 'Réduire'
                          : 'Collapse'
                        : lang === 'fr'
                          ? `Voir tout (${sortedRuns.length})`
                          : `Show all (${sortedRuns.length})`}
                    </span>
                  </button>
                )}
              </div>

              <div className="md-runs-wrap">
                <table className="md-runs-table">
                  <thead>
                    <tr>
                      <th>Run</th>
                      <th>{lang === 'fr' ? 'Famille' : 'Family'}</th>
                      <th>Epochs</th>
                      <th>Best</th>
                      <th>{t.modelsValTop10}</th>
                      <th>{t.modelsValTop5}</th>
                      <th>{t.modelsValTop1}</th>
                      <th>{t.modelsValLoss}</th>
                      <th>{t.modelsRoleAcc}</th>
                      <th>{lang === 'fr' ? 'Late WR' : 'Late WR'}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shownRuns.map((run) => {
                      const isSel = visibleRuns.includes(run.run_name)
                      const isActiveRun = activeRunSet.has(run.run_name)
                      const color = runColorMap.get(run.run_name) ?? 'var(--blue)'
                      return (
                        <tr
                          key={run.run_name}
                          className={isSel ? 'selected' : ''}
                          onClick={() => toggleRun(run.run_name)}
                        >
                          <td>
                            <span className="md-run-cell">
                              <span
                                className="md-swatch"
                                style={{ background: isSel ? color : 'var(--ink-3)' }}
                              />
                              <span>{run.run_name}</span>
                              {isActiveRun && (
                                <span className="pill gold" style={{ height: 18, fontSize: '0.64rem', padding: '0 6px' }}>
                                  {lang === 'fr' ? 'actif' : 'active'}
                                </span>
                              )}
                            </span>
                          </td>
                          <td>
                            <span
                              className={`pill ${
                                run.family === 'oracle'
                                  ? 'red'
                                  : run.family === 'graphnet'
                                    ? 'good'
                                    : run.family === 'transformer'
                                      ? 'blue'
                                      : run.family === 'mlp'
                                        ? 'gold'
                                        : ''
                              }`}
                            >
                              {run.family}
                            </span>
                          </td>
                          <td className="mono">{run.epochs}</td>
                          <td className="mono">
                            {run.best_epoch !== null ? `E${run.best_epoch}` : '—'}
                          </td>
                          <td className="mono" style={{ color: 'var(--ink)', fontWeight: 600 }}>
                            {formatPct(run.best_val_top10, 2)}
                          </td>
                          <td className="mono">{formatPct(run.best_val_top5, 2)}</td>
                          <td className="mono">{formatPct(run.best_val_top1, 2)}</td>
                          <td className="mono">{formatLoss(run.best_val_loss)}</td>
                          <td className="mono">{formatPct(run.best_val_role_acc, 2)}</td>
                          <td className="mono">{formatPct(run.best_val_wr_acc_late, 2)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}
