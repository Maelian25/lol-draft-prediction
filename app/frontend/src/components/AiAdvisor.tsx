import { AlertTriangle, Brain, Cpu, GitCompare, Layers, TrendingUp } from 'lucide-react'
import { useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import {
  ROLE_LABELS,
  type Champion,
  type DraftState,
  type DraftStep,
  type ModelInfo,
  type PredictionResponse,
  type RoleIndex,
  type WinratePoint,
} from '../types/draft'
import { RoleIcon } from './RoleIcon'
import { TeamCompoTab } from './TeamCompoTab'
import { WinrateChart } from './WinrateChart'

interface AiAdvisorProps {
  models: ModelInfo[]
  selectedModelId: number
  onSelectModel: (id: number) => void
  compareMode: boolean
  onToggleCompare: () => void
  prediction: PredictionResponse | null
  comparePrediction: PredictionResponse | null
  isLoading: boolean
  error: string | null
  championsById: Map<number, Champion>
  draft: DraftState
  currentStep: DraftStep | null
  winrateHistory: WinratePoint[]
  isAiTurn: boolean
  t: TranslationDict
  onApplyRecommendation: (champ: Champion) => void
}

export function AiAdvisor({
  models,
  selectedModelId,
  onSelectModel,
  compareMode,
  onToggleCompare,
  prediction,
  comparePrediction,
  isLoading,
  error,
  championsById,
  draft,
  currentStep,
  winrateHistory,
  isAiTurn,
  t,
  onApplyRecommendation,
}: AiAdvisorProps) {
  const [activeTab, setActiveTab] = useState<'recs' | 'chart' | 'compo'>('recs')
  const activeModel = models.find((m) => m.id === selectedModelId)
  const otherModel = models.find((m) => m.id !== selectedModelId)

  return (
    <aside className="ai-advisor">
      <div className="advisor-header">
        <div className="advisor-title">
          <Brain size={15} />
          <h3>{t.aiAdvisor}</h3>
        </div>

        {models.length > 1 && (
          <button
            className={`compare-btn ${compareMode ? 'active' : ''}`}
            onClick={onToggleCompare}
            title={t.compareTitle}
          >
            <GitCompare size={12} />
            <span>{t.compare}</span>
          </button>
        )}
      </div>

      <div className="advisor-model-row">
        <select
          className="model-select"
          value={selectedModelId}
          onChange={(e) => onSelectModel(Number(e.target.value))}
          aria-label="Model"
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>

        {activeModel && (
          <span
            className={`weights-pill ${activeModel.weights_loaded ? 'trained' : 'fallback'}`}
            title={activeModel.weights_source}
          >
            {activeModel.weights_loaded ? (
              <>
                <Cpu size={12} />
                <span>{t.trained}</span>
              </>
            ) : (
              <>
                <AlertTriangle size={12} />
                <span>{t.untrained}</span>
              </>
            )}
          </span>
        )}
      </div>

      <div className="advisor-tabs three">
        <button
          className={`adv-tab ${activeTab === 'recs' ? 'active' : ''}`}
          onClick={() => setActiveTab('recs')}
        >
          <Brain size={12} />
          <span>{t.suggestionsTab}</span>
        </button>
        <button
          className={`adv-tab ${activeTab === 'chart' ? 'active' : ''}`}
          onClick={() => setActiveTab('chart')}
        >
          <TrendingUp size={12} />
          <span>{t.winrateTab}</span>
        </button>
        <button
          className={`adv-tab ${activeTab === 'compo' ? 'active' : ''}`}
          onClick={() => setActiveTab('compo')}
        >
          <Layers size={12} />
          <span>{t.compoTab}</span>
        </button>
      </div>

      {error && <div className="advisor-error">{error}</div>}

      {activeTab === 'chart' ? (
        <WinrateChart points={winrateHistory} t={t} height={175} />
      ) : activeTab === 'compo' ? (
        <TeamCompoTab
          draft={draft}
          winrateHistory={winrateHistory}
          draftScores={prediction?.draft_scores}
          t={t}
        />
      ) : !currentStep ? (
        <div className="advisor-done">{t.advisorDone}</div>
      ) : (
        <>
          <div className="advisor-subtitle">
            <span>
              {currentStep.phase === 'ban' ? t.suggestedBans : t.suggestedPicks} (
              {currentStep.side === 'blue' ? t.blueLabel : t.redLabel})
            </span>
            {isLoading && <span className="loading-dot">{t.calculating}</span>}
          </div>

          {compareMode && otherModel && comparePrediction ? (
            <div className="compare-stack">
              {[
                { label: activeModel?.label ?? 'Model 1', data: prediction },
                { label: otherModel.label, data: comparePrediction },
              ].map((col, colIdx) => (
                <div key={colIdx} className="compare-block">
                  <div className="compare-block-head">
                    <span>{col.label}</span>
                    <strong>
                      {((col.data?.blue_winrate ?? 0.5) * 100).toFixed(1)}% {t.blueLabel}
                    </strong>
                  </div>
                  <div className="compare-list">
                    {col.data?.recommendations.slice(0, 4).map((rec, idx) => {
                      const champ = championsById.get(rec.champion_id)
                      if (!champ) return null
                      return (
                        <button
                          key={rec.champion_id}
                          className="rec-item compact"
                          disabled={isAiTurn}
                          onClick={() => onApplyRecommendation(champ)}
                        >
                          <span className="rec-rank">{idx + 1}</span>
                          <img src={champ.image_url} alt={champ.name} />
                          <span className="rec-name">{champ.name}</span>
                          <span className="rec-pct">{(rec.probability * 100).toFixed(1)}%</span>
                        </button>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="rec-list">
              {prediction?.recommendations.map((rec, idx) => {
                const champ = championsById.get(rec.champion_id)
                if (!champ) return null
                const pct = (rec.probability * 100).toFixed(1)

                return (
                  <button
                    key={rec.champion_id}
                    className={`rec-item ${idx < 3 ? `podium-${idx + 1}` : ''}`}
                    disabled={isAiTurn}
                    onClick={() => onApplyRecommendation(champ)}
                  >
                    <span className="rec-rank">#{idx + 1}</span>
                    <img src={champ.image_url} alt={champ.name} />
                    <div className="rec-info">
                      <div className="rec-name-row">
                        <span className="rec-name">{champ.name}</span>
                        <span className="rec-pct">{pct}%</span>
                      </div>
                      <div className="rec-bar">
                        <div
                          className={`rec-bar-fill ${currentStep.side}`}
                          style={{
                            width: `${Math.min(100, Math.max(4, rec.probability * 100 * 3))}%`,
                          }}
                        />
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          )}

          {currentStep.phase === 'pick' && prediction && !compareMode && (
            <div className="role-probs">
              <div className="advisor-subtitle">{t.predictedRole}</div>
              <div className="role-bars">
                {prediction.role_probabilities.map((p, idx) => {
                  const roleIdx = idx as RoleIndex
                  const isTop = prediction.top_roles === roleIdx
                  return (
                    <div key={roleIdx} className={`role-bar-row ${isTop ? 'top' : ''}`}>
                      <span className="role-bar-label">
                        <RoleIcon role={roleIdx} size={11} />
                        <span>{ROLE_LABELS[roleIdx]}</span>
                      </span>
                      <div className="role-bar-track">
                        <div
                          className="role-bar-fill"
                          style={{ width: `${Math.round(p * 100)}%` }}
                        />
                      </div>
                      <span className="role-bar-val">{Math.round(p * 100)}%</span>
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </>
      )}
    </aside>
  )
}
