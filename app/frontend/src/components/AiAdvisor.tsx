import { AlertTriangle, Brain, Cpu } from 'lucide-react'
import {
  ROLE_LABELS,
  type Champion,
  type DraftStep,
  type ModelInfo,
  type PredictionResponse,
  type RoleIndex,
} from '../types/draft'

interface AiAdvisorProps {
  models: ModelInfo[]
  selectedModelId: number
  onSelectModel: (id: number) => void
  prediction: PredictionResponse | null
  isLoading: boolean
  error: string | null
  championsById: Map<number, Champion>
  currentStep: DraftStep | null
  onApplyRecommendation: (champ: Champion) => void
}

export function AiAdvisor({
  models,
  selectedModelId,
  onSelectModel,
  prediction,
  isLoading,
  error,
  championsById,
  currentStep,
  onApplyRecommendation,
}: AiAdvisorProps) {
  const activeModel = models.find((m) => m.id === selectedModelId)

  return (
    <aside className="ai-advisor">
      <div className="advisor-header">
        <div className="advisor-title">
          <Brain size={18} />
          <h3>IA DRAFT ADVISOR</h3>
        </div>

        <select
          className="model-select"
          value={selectedModelId}
          onChange={(e) => onSelectModel(Number(e.target.value))}
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
      </div>

      {activeModel && (
        <div
          className={`weights-badge ${activeModel.weights_loaded ? 'trained' : 'fallback'}`}
        >
          {activeModel.weights_loaded ? (
            <>
              <Cpu size={14} />
              <span>Poids entraînés ({activeModel.weights_source})</span>
            </>
          ) : (
            <>
              <AlertTriangle size={14} />
              <span>Mode dégradé : poids non entraînés (regénérer les .pth)</span>
            </>
          )}
        </div>
      )}

      {error && <div className="advisor-error">{error}</div>}

      {!currentStep ? (
        <div className="advisor-done">
          Draft complète ! Analyse finale des winrates affichée en haut.
        </div>
      ) : (
        <>
          <div className="advisor-subtitle">
            {currentStep.phase === 'ban'
              ? `Top bans suggérés (${currentStep.side.toUpperCase()})`
              : `Top picks suggérés (${currentStep.side.toUpperCase()})`}
            {isLoading && <span className="loading-dot"> • Calcul...</span>}
          </div>

          <div className="rec-list">
            {prediction?.recommendations.map((rec, idx) => {
              const champ = championsById.get(rec.champion_id)
              if (!champ) return null
              const pct = (rec.probability * 100).toFixed(1)

              return (
                <button
                  key={rec.champion_id}
                  className="rec-item"
                  onClick={() => onApplyRecommendation(champ)}
                  title={`Appliquer ${champ.name}`}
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

          {currentStep.phase === 'pick' && prediction && (
            <div className="role-probs">
              <div className="advisor-subtitle">Rôle prédit pour ce pick</div>
              <div className="role-bars">
                {prediction.role_probabilities.map((p, idx) => {
                  const roleIdx = idx as RoleIndex
                  const isTop = prediction.top_roles === roleIdx
                  return (
                    <div
                      key={roleIdx}
                      className={`role-bar-row ${isTop ? 'top' : ''}`}
                    >
                      <span className="role-bar-label">{ROLE_LABELS[roleIdx]}</span>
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
