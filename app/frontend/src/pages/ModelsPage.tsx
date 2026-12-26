import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Crown,
  Database,
  RefreshCw,
} from 'lucide-react'
import { motion } from 'motion/react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { getModelsOverview } from '../api/client'
import {
  ModelsCurvesPanel,
  type CurveMetricKey,
  type MetricOption,
} from '../components/ModelsCurvesPanel'
import { useDraft } from '../context/DraftContext'
import type { Lang, TranslationDict } from '../i18n/translations'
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

type ModelsTab = 'curves' | 'specs' | 'dataset'

const FAMILY_COLORS: Record<string, string> = {
  v3: '#a78bfa',
  oracle: '#f472b6',
  graphnet: 'var(--good)',
  transformer: 'var(--blue)',
  mlp: 'var(--gold-solid)',
}

const FAMILY_PILLS: Record<string, string> = {
  v3: 'gold',
  oracle: 'blue',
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

const ARCH_KEY_ORDER = [
  'num_champions',
  'mode',
  'd_model',
  'embed_size',
  'hidden_dim',
  'n_heads',
  'num_layers',
  'num_res_blocks',
  'ffn_dim',
  'step_embed_size',
  'static_dim',
  'meta_dim',
  'edge_types',
  'num_patches',
  'num_regions',
  'num_tiers',
  'dropout',
  'pick_head',
  'winrate_head',
]

const HYPER_KEY_ORDER = [
  'optimizer',
  'scheduler',
  'epochs',
  'batch_size',
  'lr',
  'weight_decay',
  'label_smoothing',
  'any_role_prob',
  'noisy_ban_weight',
  'train_wr',
  'augmentation',
]

const SPEC_LABELS: Record<string, { fr: string; en: string }> = {
  num_champions: { fr: 'Champions', en: 'Champions' },
  mode: { fr: 'Mode d’encodage', en: 'Encoding mode' },
  d_model: { fr: 'd_model', en: 'd_model' },
  embed_size: { fr: 'Embedding dim', en: 'Embedding dim' },
  hidden_dim: { fr: 'Hidden dim', en: 'Hidden dim' },
  n_heads: { fr: 'Têtes d’attention', en: 'Attention heads' },
  num_layers: { fr: 'Couches', en: 'Layers' },
  num_res_blocks: { fr: 'Blocs résiduels', en: 'Residual blocks' },
  ffn_dim: { fr: 'FFN dim', en: 'FFN dim' },
  step_embed_size: { fr: 'Step embedding', en: 'Step embedding' },
  static_dim: { fr: 'Features statiques', en: 'Static features' },
  meta_dim: { fr: 'Features méta', en: 'Meta features' },
  edge_types: { fr: 'Types d’arêtes', en: 'Edge types' },
  num_patches: { fr: 'Patches', en: 'Patches' },
  num_regions: { fr: 'Régions', en: 'Regions' },
  num_tiers: { fr: 'Tiers', en: 'Tiers' },
  dropout: { fr: 'Dropout', en: 'Dropout' },
  pick_head: { fr: 'Tête pick', en: 'Pick head' },
  winrate_head: { fr: 'Tête winrate', en: 'Winrate head' },
  optimizer: { fr: 'Optimiseur', en: 'Optimizer' },
  scheduler: { fr: 'Scheduler', en: 'Scheduler' },
  epochs: { fr: 'Epochs', en: 'Epochs' },
  batch_size: { fr: 'Batch size', en: 'Batch size' },
  lr: { fr: 'Learning rate', en: 'Learning rate' },
  weight_decay: { fr: 'Weight decay', en: 'Weight decay' },
  label_smoothing: { fr: 'Label smoothing', en: 'Label smoothing' },
  any_role_prob: { fr: 'Any-role prob', en: 'Any-role prob' },
  noisy_ban_weight: { fr: 'Poids ban bruité', en: 'Noisy ban weight' },
  train_wr: { fr: 'Train WR head', en: 'Train WR head' },
  augmentation: { fr: 'Augmentation', en: 'Augmentation' },
}

function mergeSpecKeys(
  models: ModelDetailOverview[],
  field: 'architecture' | 'hyperparameters',
  preferredOrder: string[]
): string[] {
  const present = new Set<string>()
  for (const m of models) {
    for (const k of Object.keys(m[field] ?? {})) {
      present.add(k)
    }
  }
  const ordered: string[] = []
  for (const k of preferredOrder) {
    if (present.has(k)) {
      ordered.push(k)
      present.delete(k)
    }
  }
  for (const k of present) {
    ordered.push(k)
  }
  return ordered
}

function formatSpecLabel(key: string, lang: Lang): string {
  return SPEC_LABELS[key]?.[lang] ?? key.replace(/_/g, ' ')
}

interface ModelHeroCardProps {
  model: ModelDetailOverview
  isLeader: boolean
  lang: Lang
  t: TranslationDict
}

function ModelHeroCard({ model, isLeader, lang, t }: ModelHeroCardProps) {
  return (
    <article className={`md-model-card ${isLeader ? 'leader' : ''}`}>
      <div className="md-model-top">
        <div className="md-model-head-row">
          <h2 className="md-model-name">{model.name}</h2>
          {isLeader && (
            <span className="pill gold" style={{ height: 22, padding: '0 8px' }}>
              <Crown size={11} />
              <span>{lang === 'fr' ? 'Top' : 'Leader'}</span>
            </span>
          )}
        </div>
        <div className="md-model-pills">
          <span className={`pill ${FAMILY_PILLS[model.key] ?? ''}`}>{model.key}</span>
          <span className={`pill ${model.weights_loaded ? 'good' : 'warn'}`}>
            {model.weights_loaded ? t.trained : t.untrained}
          </span>
        </div>
      </div>

      <div className="md-scoreboard">
        <div className="md-hero-metric">
          <span className="pg-kpi-label">{t.modelsValTop10}</span>
          <strong className="md-hero-num">
            {formatPct(model.best_metrics.val_top10, 1)}
          </strong>
        </div>

        <div className="md-hero-meta">
          <span title={`${model.trainable_params.toLocaleString()} params`}>
            <strong className="mono" style={{ color: 'var(--ink)' }}>
              {formatParams(model.trainable_params)}
            </strong>{' '}
            params
          </span>
          <span>
            {model.best_epoch !== null ? (
              <strong className="mono" style={{ color: 'var(--ink)' }}>
                E{model.best_epoch}
              </strong>
            ) : (
              '—'
            )}
          </span>
        </div>
      </div>

      <div className="md-sub-metrics">
        <div className="md-sub-tile">
          <span className="pg-kpi-label">Top-5</span>
          <strong>{formatPct(model.best_metrics.val_top5, 1)}</strong>
        </div>
        <div className="md-sub-tile">
          <span className="pg-kpi-label">Top-1</span>
          <strong>{formatPct(model.best_metrics.val_top1, 1)}</strong>
        </div>
        <div className="md-sub-tile">
          <span className="pg-kpi-label">{lang === 'fr' ? 'Rôle' : 'Role'}</span>
          <strong>{formatPct(model.best_metrics.val_role_acc, 1)}</strong>
        </div>
      </div>

      <div className="md-ckpt-row">
        <span>
          Late WR:{' '}
          <strong style={{ color: 'var(--ink)' }}>
            {formatPct(model.best_metrics.val_wr_acc_late, 1)}
          </strong>
        </span>
        <span>
          Loss:{' '}
          <strong style={{ color: 'var(--ink)' }}>
            {formatLoss(model.best_metrics.val_loss)}
          </strong>
        </span>
      </div>
    </article>
  )
}

interface SpecComparisonTableProps {
  title: string
  keys: string[]
  models: ModelDetailOverview[]
  field: 'architecture' | 'hyperparameters'
  settingLabel: string
  lang: Lang
}

function SpecComparisonTable({
  title,
  keys,
  models,
  field,
  settingLabel,
  lang,
}: SpecComparisonTableProps) {
  return (
    <div className="panel">
      <h2 className="pg-section-title">{title}</h2>
      <div style={{ overflowX: 'auto' }}>
        <table className="md-kv-table">
          <thead>
            <tr>
              <th>{settingLabel}</th>
              {models.map((m) => (
                <th key={m.id}>{m.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k}>
                <td className="md-kv-key">{formatSpecLabel(k, lang)}</td>
                {models.map((m) => {
                  const raw = m[field]?.[k]
                  return (
                    <td key={m.id} className={raw === undefined ? 'val muted' : 'val'}>
                      {formatKVValue(raw)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

interface DistributionBarsProps {
  title: string
  entries: [string, number][]
  fillClass?: string
}

function DistributionBars({ title, entries, fillClass = '' }: DistributionBarsProps) {
  const maxCount = Math.max(1, ...entries.map((e) => e[1]))
  return (
    <div>
      <h3 className="pg-section-sub" style={{ fontWeight: 600, color: 'var(--ink-2)' }}>
        {title}
      </h3>
      <div className="md-bar-list">
        {entries.map(([key, count]) => (
          <div key={key} className="md-bar-item">
            <span className="md-bar-key">{key}</span>
            <div className="md-bar-track">
              <div
                className={`md-bar-fill ${fillClass}`}
                style={{ width: `${(count / maxCount) * 100}%` }}
              />
            </div>
            <span className="md-bar-val">{count.toLocaleString()}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export function ModelsPage() {
  const { t, lang } = useDraft()
  const [data, setData] = useState<ModelsOverviewResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [tab, setTab] = useState<ModelsTab>('curves')
  const [metric, setMetric] = useState<CurveMetricKey>('val_top10')
  const [visibleRuns, setVisibleRuns] = useState<string[]>([])
  const [runsExpanded, setRunsExpanded] = useState(false)

  const metricOptions: MetricOption[] = useMemo(
    () => [
      {
        key: 'val_top10',
        label: lang === 'fr' ? 'Top 10 picks' : 'Top 10 picks',
        hint:
          lang === 'fr'
            ? 'Part des vrais picks trouvés dans les 10 suggestions'
            : 'Share of real picks found in the top 10 suggestions',
        isPercent: true,
        higherIsBetter: true,
      },
      {
        key: 'val_top5',
        label: lang === 'fr' ? 'Top 5 picks' : 'Top 5 picks',
        hint:
          lang === 'fr'
            ? 'Part des vrais picks trouvés dans les 5 premières suggestions'
            : 'Share of real picks found in the top 5 suggestions',
        isPercent: true,
        higherIsBetter: true,
      },
      {
        key: 'val_top1',
        label: lang === 'fr' ? 'Exact (#1)' : 'Exact (#1)',
        hint:
          lang === 'fr'
            ? 'Fréquence où la 1re suggestion est exactement le bon pick'
            : 'How often the #1 suggestion is the exact pick',
        isPercent: true,
        higherIsBetter: true,
      },
      {
        key: 'val_role_acc',
        label: lang === 'fr' ? 'Bon rôle' : 'Right role',
        hint:
          lang === 'fr'
            ? 'Précision sur le rôle prédit (Top, Jungle, Mid, ADC, Sup)'
            : 'Accuracy on predicted role (Top, Jungle, Mid, ADC, Sup)',
        isPercent: true,
        higherIsBetter: true,
      },
      {
        key: 'val_wr_acc_late',
        label: lang === 'fr' ? 'Pronostic victoire' : 'Win prediction',
        hint:
          lang === 'fr'
            ? 'Taux de bonne prédiction du vainqueur en fin de draft'
            : 'Winner prediction accuracy in late draft',
        isPercent: true,
        higherIsBetter: true,
      },
      {
        key: 'val_loss',
        label: lang === 'fr' ? 'Erreur (Loss)' : 'Error (Loss)',
        hint:
          lang === 'fr'
            ? 'Écart global du modèle pendant la validation'
            : 'Overall validation error of the model',
        isPercent: false,
        higherIsBetter: false,
      },
    ],
    [lang]
  )

  const pageTabs: { key: ModelsTab; label: string }[] = useMemo(
    () => [
      { key: 'curves', label: t.modelsTabCurves },
      { key: 'specs', label: t.modelsTabSpecs },
      { key: 'dataset', label: t.modelsTabDataset },
    ],
    [t]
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
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    fetchOverview()
  }, [fetchOverview])

  const sortedRuns = useMemo(
    () =>
      data
        ? [...data.runs].sort((a, b) => (b.best_val_top10 ?? -1) - (a.best_val_top10 ?? -1))
        : [],
    [data]
  )

  const activeRunSet = useMemo(() => {
    const s = new Set<string>()
    for (const m of data?.models ?? []) if (m.active_run) s.add(m.active_run)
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
        map.set(run.run_name, palette[idx % palette.length])
        idx += 1
      }
    }
    return map
  }, [sortedRuns, activeRunSet])

  const leaderModelId = useMemo(() => {
    if (!data || data.models.length < 2) return null
    const ranked = data.models
      .filter((m) => m.best_metrics.val_top10 !== null)
      .sort((a, b) => (b.best_metrics.val_top10 ?? -1) - (a.best_metrics.val_top10 ?? -1))
    if (ranked.length < 2) return ranked[0]?.id ?? null
    if (
      Math.abs(
        (ranked[0].best_metrics.val_top10 ?? 0) - (ranked[1].best_metrics.val_top10 ?? 0)
      ) < 1e-6
    ) {
      return null
    }
    return ranked[0].id
  }, [data])

  const toggleRun = (name: string) => {
    setVisibleRuns((cur) => {
      if (cur.includes(name)) return cur.length === 1 ? cur : cur.filter((r) => r !== name)
      return [...cur, name]
    })
  }

  const archKeys = useMemo(
    () => (data ? mergeSpecKeys(data.models, 'architecture', ARCH_KEY_ORDER) : []),
    [data]
  )
  const hyperKeys = useMemo(
    () => (data ? mergeSpecKeys(data.models, 'hyperparameters', HYPER_KEY_ORDER) : []),
    [data]
  )
  const regionEntries = useMemo(
    () => (data ? Object.entries(data.dataset.regions).sort((a, b) => b[1] - a[1]) : []),
    [data]
  )
  const patchEntries = useMemo(
    () =>
      data ? Object.entries(data.dataset.patches).sort((a, b) => b[0].localeCompare(a[0])) : [],
    [data]
  )

  const activeOnlyRuns = useMemo(
    () => sortedRuns.filter((r) => activeRunSet.has(r.run_name)),
    [sortedRuns, activeRunSet]
  )
  const shownRuns = runsExpanded
    ? sortedRuns
    : activeOnlyRuns.length > 0
      ? activeOnlyRuns
      : sortedRuns.slice(0, 4)

  const settingLabel = lang === 'fr' ? 'Paramètre' : 'Setting'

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
              <span className="mono">
                {data.models.length} {lang === 'fr' ? 'modèles' : 'models'} · {data.device.toUpperCase()}
              </span>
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
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="panel pg-skeleton" style={{ height: 210 }} />
            ))}
          </div>
          <div className="panel pg-skeleton" style={{ height: 320 }} />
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
          <section className="md-hero-grid" aria-label={t.loadedModels}>
            {data.models.map((model) => (
              <ModelHeroCard
                key={model.id}
                model={model}
                isLeader={leaderModelId === model.id}
                lang={lang}
                t={t}
              />
            ))}
          </section>

          <div className="md-tabs-bar">
            <div className="seg-group" role="tablist" aria-label={t.modelsTitle}>
              {pageTabs.map((item) => {
                const isAct = tab === item.key
                return (
                  <button
                    key={item.key}
                    type="button"
                    role="tab"
                    aria-selected={isAct}
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => setTab(item.key)}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="md-page-tab-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{item.label}</span>
                  </button>
                )
              })}
            </div>
          </div>

          {tab === 'curves' && (
            <div className="md-tab-stack">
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

              {sortedRuns.length > 0 && (
                <section style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}>
                  <div className="pg-section-head">
                    <h2 className="pg-section-title">{t.modelsAllRuns}</h2>
                    {sortedRuns.length > activeOnlyRuns.length && (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={() => setRunsExpanded((v) => !v)}
                      >
                        {runsExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                        <span>
                          {runsExpanded
                            ? t.modelsActiveOnly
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
                          <th>Late WR</th>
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
                                    <span
                                      className="pill gold"
                                      style={{ height: 18, fontSize: '0.64rem', padding: '0 6px' }}
                                    >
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
            </div>
          )}

          {tab === 'specs' && (
            <div className="md-tab-stack">
              <section className="md-specs-grid">
                <SpecComparisonTable
                  title={t.modelsArchTitle}
                  keys={archKeys}
                  models={data.models}
                  field="architecture"
                  settingLabel={settingLabel}
                  lang={lang}
                />
                <SpecComparisonTable
                  title={t.modelsHyperTitle}
                  keys={hyperKeys}
                  models={data.models}
                  field="hyperparameters"
                  settingLabel={settingLabel}
                  lang={lang}
                />
              </section>

              <section className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}>
                <h2 className="pg-section-title">{t.modelsRuntimeTitle}</h2>
                <div style={{ overflowX: 'auto' }}>
                  <table className="md-runs-table">
                    <thead>
                      <tr>
                        <th>{lang === 'fr' ? 'Modèle' : 'Model'}</th>
                        <th>{t.modelsActiveRun}</th>
                        <th>{t.modelsCheckpoint}</th>
                        <th>{lang === 'fr' ? 'Taille' : 'Size'}</th>
                        <th>{t.modelsParams}</th>
                        <th>{t.modelsBestEpoch}</th>
                        <th>{t.sourceLabel}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.models.map((m) => (
                        <tr key={m.id} style={{ cursor: 'default' }}>
                          <td style={{ color: 'var(--ink)', fontWeight: 600 }}>{m.name}</td>
                          <td className="mono">{m.active_run ?? '—'}</td>
                          <td className="mono">{m.checkpoint_file ?? '—'}</td>
                          <td className="mono">
                            {m.checkpoint_size_mb !== null
                              ? `${m.checkpoint_size_mb.toFixed(1)} MB`
                              : '—'}
                          </td>
                          <td className="mono">{m.trainable_params.toLocaleString()}</td>
                          <td className="mono">
                            {m.best_epoch !== null ? `E${m.best_epoch}` : '—'}
                          </td>
                          <td>
                            <span className={`pill ${m.weights_loaded ? 'good' : 'warn'}`}>
                              {m.weights_source}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          )}

          {tab === 'dataset' && (
            <section
              className="panel"
              style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-4)' }}
            >
              <div className="pg-section-head">
                <div>
                  <h2
                    className="pg-section-title"
                    style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}
                  >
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
                <DistributionBars title={t.modelsRegions} entries={regionEntries} />
                <DistributionBars
                  title={t.modelsPatches}
                  entries={patchEntries}
                  fillClass="gold"
                />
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
          )}
        </>
      )}
    </div>
  )
}
