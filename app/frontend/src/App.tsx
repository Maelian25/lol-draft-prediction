import { useCallback, useEffect, useMemo, useState } from 'react'
import { getChampions, getModels, predictDraft } from './api/client'
import { AiAdvisor } from './components/AiAdvisor'
import { ChampionGrid } from './components/ChampionGrid'
import { DraftHeader } from './components/DraftHeader'
import { TeamPanel } from './components/TeamPanel'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type DraftState,
  type ModelInfo,
  type PickSlot,
  type PredictionResponse,
  type RoleIndex,
  type Side,
} from './types/draft'

function createInitialDraft(): DraftState {
  return {
    step: 0,
    blueBans: Array(5).fill(null),
    redBans: Array(5).fill(null),
    bluePicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
    redPicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
  }
}

function computeAvailableRoles(picks: PickSlot[]): number[] {
  const avail = [1, 1, 1, 1, 1]
  for (const slot of picks) {
    if (slot.champion && slot.role !== null) {
      avail[slot.role] = 0
    }
  }
  return avail
}

function pickFirstAvailableRole(
  preferred: RoleIndex | undefined,
  available: number[]
): RoleIndex {
  if (preferred !== undefined && available[preferred] === 1) {
    return preferred
  }
  const idx = available.findIndex((v) => v === 1)
  return (idx >= 0 ? idx : 0) as RoleIndex
}

export function App() {
  const [champions, setChampions] = useState<Champion[]>([])
  const [models, setModels] = useState<ModelInfo[]>([])
  const [selectedModelId, setSelectedModelId] = useState<number>(2) // Transformer by default

  const [draft, setDraft] = useState<DraftState>(createInitialDraft)
  const [history, setHistory] = useState<DraftState[]>([])
  const [selectedChampion, setSelectedChampion] = useState<Champion | null>(null)

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [isPredicting, setIsPredicting] = useState(false)
  const [bootError, setBootError] = useState<string | null>(null)
  const [predictError, setPredictError] = useState<string | null>(null)

  // Initial load of champions and models
  useEffect(() => {
    let cancelled = false
    Promise.all([getChampions(), getModels()])
      .then(([champsRes, modelsRes]) => {
        if (cancelled) return
        setChampions(champsRes.champions)
        setModels(modelsRes)
        if (modelsRes.length > 0 && !modelsRes.some((m) => m.id === selectedModelId)) {
          setSelectedModelId(modelsRes[0].id)
        }
      })
      .catch((err) => {
        if (cancelled) return
        setBootError(
          `Impossible de contacter le backend FastAPI (${err instanceof Error ? err.message : String(err)}).`
        )
      })
    return () => {
      cancelled = true
    }
  }, [])

  const championsById = useMemo(() => {
    const map = new Map<number, Champion>()
    for (const c of champions) {
      map.set(c.id, c)
    }
    return map
  }, [champions])

  const usedChampionIds = useMemo(() => {
    const ids = new Set<number>()
    for (const c of draft.blueBans) if (c) ids.add(c.id)
    for (const c of draft.redBans) if (c) ids.add(c.id)
    for (const p of draft.bluePicks) if (p.champion) ids.add(p.champion.id)
    for (const p of draft.redPicks) if (p.champion) ids.add(p.champion.id)
    return ids
  }, [draft])

  const blueRolesAvailable = useMemo(
    () => computeAvailableRoles(draft.bluePicks),
    [draft.bluePicks]
  )
  const redRolesAvailable = useMemo(
    () => computeAvailableRoles(draft.redPicks),
    [draft.redPicks]
  )

  const currentStep =
    draft.step < DRAFT_SEQUENCE.length ? DRAFT_SEQUENCE[draft.step] : null

  // Fetch prediction whenever draft state or model changes
  useEffect(() => {
    if (models.length === 0) return

    const stepForApi = currentStep ? currentStep.step : 19
    const nextPhase = currentStep ? (currentStep.phase === 'pick' ? 1 : 0) : 1
    const nextSide = currentStep ? (currentStep.side === 'blue' ? 1 : 0) : 0

    let cancelled = false
    setIsPredicting(true)
    setPredictError(null)

    predictDraft({
      model_id: selectedModelId,
      current_blue_picks: draft.bluePicks.map((p) =>
        p.champion ? String(p.champion.id) : 'PAD'
      ),
      current_blue_bans: draft.blueBans.map((c) => (c ? String(c.id) : 'PAD')),
      current_red_picks: draft.redPicks.map((p) =>
        p.champion ? String(p.champion.id) : 'PAD'
      ),
      current_red_bans: draft.redBans.map((c) => (c ? String(c.id) : 'PAD')),
      blue_roles_available: blueRolesAvailable,
      red_roles_available: redRolesAvailable,
      step: stepForApi,
      next_phase: nextPhase,
      next_side: nextSide,
    })
      .then((res) => {
        if (!cancelled) setPrediction(res)
      })
      .catch((err) => {
        if (!cancelled) {
          setPredictError(err instanceof Error ? err.message : String(err))
        }
      })
      .finally(() => {
        if (!cancelled) setIsPredicting(false)
      })

    return () => {
      cancelled = true
    }
  }, [draft, selectedModelId, models.length, blueRolesAvailable, redRolesAvailable, currentStep])

  const commitChampion = useCallback(
    (champOverride?: Champion) => {
      const champ = champOverride ?? selectedChampion
      if (!champ || !currentStep || usedChampionIds.has(champ.id)) return

      setHistory((prev) => [...prev, draft])

      setDraft((prev) => {
        const next: DraftState = {
          step: prev.step + 1,
          blueBans: [...prev.blueBans],
          redBans: [...prev.redBans],
          bluePicks: prev.bluePicks.map((p) => ({ ...p })),
          redPicks: prev.redPicks.map((p) => ({ ...p })),
        }

        if (currentStep.phase === 'ban') {
          if (currentStep.side === 'blue') {
            next.blueBans[currentStep.slotIndex] = champ
          } else {
            next.redBans[currentStep.slotIndex] = champ
          }
        } else {
          if (currentStep.side === 'blue') {
            const avail = computeAvailableRoles(prev.bluePicks)
            const role = pickFirstAvailableRole(prediction?.top_roles, avail)
            next.bluePicks[currentStep.slotIndex] = { champion: champ, role }
          } else {
            const avail = computeAvailableRoles(prev.redPicks)
            const role = pickFirstAvailableRole(prediction?.top_roles, avail)
            next.redPicks[currentStep.slotIndex] = { champion: champ, role }
          }
        }

        return next
      })

      setSelectedChampion(null)
    },
    [selectedChampion, currentStep, usedChampionIds, draft, prediction]
  )

  const handleUndo = useCallback(() => {
    setHistory((prev) => {
      if (prev.length === 0) return prev
      const last = prev[prev.length - 1]
      setDraft(last)
      setSelectedChampion(null)
      return prev.slice(0, -1)
    })
  }, [])

  const handleReset = useCallback(() => {
    setDraft(createInitialDraft())
    setHistory([])
    setSelectedChampion(null)
  }, [])

  const handleAutoPick = useCallback(() => {
    if (!currentStep || !prediction || prediction.top_champions.length === 0) return
    for (const cid of prediction.top_champions) {
      if (!usedChampionIds.has(cid)) {
        const champ = championsById.get(cid)
        if (champ) {
          commitChampion(champ)
          return
        }
      }
    }
  }, [currentStep, prediction, usedChampionIds, championsById, commitChampion])

  const handleRoleChange = useCallback(
    (side: Side, slotIndex: number, role: RoleIndex) => {
      setDraft((prev) => {
        const key = side === 'blue' ? 'bluePicks' : 'redPicks'
        const updated = prev[key].map((p, i) => (i === slotIndex ? { ...p, role } : p))
        return { ...prev, [key]: updated }
      })
    },
    []
  )

  if (bootError) {
    return (
      <div className="boot-error">
        <h2>Backend indisponible</h2>
        <p>{bootError}</p>
        <code>.venv/bin/uvicorn app.backend.app:fastapi_app --reload --port 8000</code>
      </div>
    )
  }

  return (
    <div className="app-shell">
      <DraftHeader
        currentStepIndex={draft.step}
        currentStep={currentStep}
        blueWinrate={prediction?.blue_winrate ?? null}
        redWinrate={prediction?.red_winrate ?? null}
        canUndo={history.length > 0}
        canAutoPick={Boolean(currentStep && prediction?.top_champions.length)}
        isPredicting={isPredicting}
        onUndo={handleUndo}
        onReset={handleReset}
        onAutoPick={handleAutoPick}
      />

      <main className="draft-workspace">
        <TeamPanel
          side="blue"
          bans={draft.blueBans}
          picks={draft.bluePicks}
          currentStep={currentStep}
          availableRoles={blueRolesAvailable}
          onRoleChange={(idx, role) => handleRoleChange('blue', idx, role)}
        />

        <ChampionGrid
          champions={champions}
          usedChampionIds={usedChampionIds}
          selectedChampion={selectedChampion}
          currentStep={currentStep}
          onSelectChampion={setSelectedChampion}
          onLockChampion={commitChampion}
        />

        <div className="right-column">
          <TeamPanel
            side="red"
            bans={draft.redBans}
            picks={draft.redPicks}
            currentStep={currentStep}
            availableRoles={redRolesAvailable}
            onRoleChange={(idx, role) => handleRoleChange('red', idx, role)}
          />

          <AiAdvisor
            models={models}
            selectedModelId={selectedModelId}
            onSelectModel={setSelectedModelId}
            prediction={prediction}
            isLoading={isPredicting}
            error={predictError}
            championsById={championsById}
            currentStep={currentStep}
            onApplyRecommendation={commitChampion}
          />
        </div>
      </main>
    </div>
  )
}

export default App
