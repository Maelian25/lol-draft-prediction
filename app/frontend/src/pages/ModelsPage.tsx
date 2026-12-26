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
  useState,
} from 'react'
import { getModelsOverview } from '../api/client'
import {
  ModelsCurvesPanel,
  type CurveMetricKey,
  type MetricOption,
} from '../components/ModelsCurvesPanel'
import { useDraft } from '../context/DraftContext'
import type {
  ModelDetailOverview,
  ModelsOverviewResponse,
} from '../types/models'
import {
  formatDuration,
  formatKVValue,
  formatLoss,
  formatParams,
  formatPct,
} from '../utils/draftAnalytics'

const FAMILY_COLORS: Record<string, string> = {
  v3: '#a78bfa',
  graphnet: 'var(--good)',
  transformer: 'var(--blue)',
  mlp: 'var(--gold-solid)',
}

const FAMILY_PILLS: Record<string, string> = {
  v3: 'gold',
  graphnet: 'good',
  transformer: 'blue',
  mlp: 'gold',
}

const RUN_COLORS = [
  'var(--blue)',
  'var(--gold-solid)',
  'var(--good)',
  'var(--red)',
  '#a78bfa',
  '#38bdf8',
]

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
  const [runsExpanded, setRunsExpanded] = useState(false)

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
          for (const fam of ['v3', 'graphnet', 'transformer', 'mlp']) {
            const best = sorted.find((r) => r.family === fam)
            if (best && !defaults.includes(best.run_name)) defaults.push(best.run_name)
          }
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
      const preferred = FAMILY_COLORS[run.family]
      if (preferred && !used.has(preferred)) {
        map.set(run.run_name, preferred)
        used.add(preferred)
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

          <ModelsCurvesPanel
            t={t}
            lang={lang}
            sortedRuns={sortedRuns}
            visibleRuns={visibleRuns}
            activeRunSet={activeRunSet}
            runColorMap={runColorMap}
            metric={metric}
            metricOptions={metricOptions}
            onSelectMetric={setMetric}
            onToggleRun={toggleRun}
          />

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
                            <span className={`pill ${FAMILY_PILLS[run.family] ?? ''}`}>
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
