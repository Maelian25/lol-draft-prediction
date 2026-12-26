import { AnimatePresence, motion } from 'motion/react'
import { FastForward, Loader2, Sparkles } from 'lucide-react'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionMetaEntry,
  type DraftStep,
  type ModelInfo,
  type PredictionResponse,
  type RoleIndex,
} from '../../types/draft'
import type { TranslationDict } from '../../i18n/translations'
import { shortModelLabel } from '../../utils/draftAnalytics'
import { RoleIcon } from '../RoleIcon'

const ROLES_LIST: RoleIndex[] = [0, 1, 2, 3, 4]

interface RecommendationItem {
  champion: Champion
  rank: number
  prob: number
}

interface AdvisorRailProps {
  t: TranslationDict
  currentStep: DraftStep | null
  stepCount: number
  isAiTurn: boolean
  isPredicting: boolean
  models: ModelInfo[]
  selectedModelId: number
  onSelectModel: (id: number) => void
  showCompare: boolean
  prediction: PredictionResponse | null
  comparePrediction: PredictionResponse | null
  activeModel: ModelInfo | undefined
  otherModel: ModelInfo | undefined
  top5Recommendations: RecommendationItem[]
  maxRecProb: number
  usedChampionIds: Set<number>
  championsById: Map<number, Champion>
  championsMeta: Record<string, ChampionMetaEntry>
  onCommitChampion: (champ: Champion) => void
  onHoverChampion: (champ: Champion | null) => void
  onSkipBans: () => void
}

export function AdvisorRail({
  t,
  currentStep,
  stepCount,
  isAiTurn,
  isPredicting,
  models,
  selectedModelId,
  onSelectModel,
  showCompare,
  prediction,
  comparePrediction,
  activeModel,
  otherModel,
  top5Recommendations,
  maxRecProb,
  usedChampionIds,
  championsById,
  championsMeta,
  onCommitChampion,
  onHoverChampion,
  onSkipBans,
}: AdvisorRailProps) {
  const renderCompareColumn = (label: string, res: PredictionResponse) => {
    const items: { champion: Champion; prob: number }[] = []
    for (const r of res.recommendations ?? []) {
      if (usedChampionIds.has(r.champion_id)) continue
      const c = championsById.get(r.champion_id)
      if (!c) continue
      items.push({ champion: c, prob: r.probability })
      if (items.length === 4) break
    }
    return (
      <div className="ai-compare-col">
        <div className="ai-compare-col-title">{shortModelLabel(label)}</div>
        {items.map((item, idx) => (
          <button
            key={item.champion.id}
            type="button"
            className={`ai-compare-item ${idx === 0 ? 'is-top1' : ''}`}
            disabled={!currentStep || isAiTurn}
            onClick={() => onCommitChampion(item.champion)}
            onMouseEnter={() => onHoverChampion(item.champion)}
            onMouseLeave={() => onHoverChampion(null)}
          >
            <img src={item.champion.image_url} alt={item.champion.name} />
            <div className="ai-compare-info">
              <span className="ai-compare-name">{item.champion.name}</span>
              <span className="ai-compare-pct">
                #{idx + 1} · {(item.prob * 100).toFixed(1)}%
              </span>
            </div>
          </button>
        ))}
      </div>
    )
  }

  return (
    <aside className="ai-rail" aria-label={t.aiAdvisor}>
      <div className="ai-rail-top-row">
        <div className="ai-rail-head">
          <div className="ai-rail-title-wrap">
            <Sparkles size={15} className="gold-txt" />
            <h2 className="ai-rail-title">
              {!currentStep
                ? t.aiAdvisor
                : currentStep.phase === 'ban'
                  ? t.suggestedBans
                  : t.suggestedPicks}
            </h2>
          </div>
          {isPredicting && <Loader2 size={14} className="spin-icon muted-txt" />}
        </div>

        {models.length > 0 && (
          <div className="seg-group ai-model-switch" role="tablist" aria-label={t.arenaModelLabel}>
            {models.map((m) => {
              const active = m.id === selectedModelId
              return (
                <button
                  key={m.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  className={`seg-btn ${active ? 'active' : ''}`}
                  onClick={() => onSelectModel(m.id)}
                >
                  {active && (
                    <motion.span
                      layoutId="ai-model-switch"
                      className="seg-pill-bg"
                      transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                    />
                  )}
                  {shortModelLabel(m.label)}
                </button>
              )
            })}
          </div>
        )}
      </div>

      {!currentStep ? (
        <div className="ai-rail-empty">{t.advisorDone}</div>
      ) : showCompare && prediction && comparePrediction && activeModel && otherModel ? (
        <div className="ai-compare-grid">
          {renderCompareColumn(activeModel.label, prediction)}
          {renderCompareColumn(otherModel.label, comparePrediction)}
        </div>
      ) : (
        <div className="ai-rec-list">
          <AnimatePresence mode="popLayout" initial={false}>
            {top5Recommendations.map(({ champion, rank, prob }) => {
              const barPct = maxRecProb > 0 ? Math.max(8, (prob / maxRecProb) * 100) : 50
              const metaRole = championsMeta[String(champion.id)]?.primary_role
              const displayRole =
                metaRole !== null && metaRole !== undefined
                  ? metaRole
                  : rank === 1 && prediction
                    ? prediction.top_roles
                    : null
              return (
                <motion.button
                  key={champion.id}
                  layout
                  type="button"
                  className={`ai-rec-card ${rank === 1 ? 'is-top1' : ''}`}
                  disabled={!currentStep || isAiTurn}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.96 }}
                  transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                  onClick={() => onCommitChampion(champion)}
                  onMouseEnter={() => onHoverChampion(champion)}
                  onMouseLeave={() => onHoverChampion(null)}
                >
                  <span className="ai-rec-rank">#{rank}</span>
                  <img src={champion.image_url} alt={champion.name} className="ai-rec-avatar" />
                  <div className="ai-rec-body">
                    <div className="ai-rec-top-row">
                      <span className="ai-rec-name">{champion.name}</span>
                      {prob > 0 && (
                        <span className="ai-rec-prob">{(prob * 100).toFixed(1)}%</span>
                      )}
                    </div>
                    <div className="ai-rec-bar-track">
                      <div className="ai-rec-bar-fill" style={{ width: `${barPct}%` }} />
                    </div>
                    {currentStep.phase === 'pick' && displayRole !== null && (
                      <span className="ai-rec-role-pill">
                        <RoleIcon role={displayRole} size={10} />
                        {ROLE_LABELS[displayRole]}
                      </span>
                    )}
                  </div>
                </motion.button>
              )
            })}
          </AnimatePresence>
        </div>
      )}

      {currentStep?.phase === 'pick' && prediction?.role_probabilities && (
        <div className="ai-roles-box">
          <span className="ai-roles-head">{t.predictedRole}</span>
          <div className="ai-roles-list">
            {ROLES_LIST.map((r) => {
              const pct = (prediction.role_probabilities[r] ?? 0) * 100
              const isTop = prediction.top_roles === r
              return (
                <div key={r} className={`ai-role-row ${isTop ? 'is-top' : ''}`}>
                  <span className="ai-role-label">
                    <RoleIcon role={r} size={11} />
                    {ROLE_LABELS[r].slice(0, 3)}
                  </span>
                  <div className="ai-role-track">
                    <div
                      className={`ai-role-fill ${currentStep.side === 'red' ? 'red' : ''}`}
                      style={{ width: `${Math.min(100, pct)}%` }}
                    />
                  </div>
                  <span className="ai-role-pct">{pct.toFixed(0)}%</span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {stepCount < 6 && !isAiTurn && (
        <button
          type="button"
          className="btn btn-sm btn-ghost ai-skip-bans-btn"
          onClick={onSkipBans}
        >
          <FastForward size={13} />
          <span>{t.cmdSkipBans}</span>
        </button>
      )}
    </aside>
  )
}
