import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { getChampions, getChampionsMeta, getHealth, getModels, predictDraft } from '../api/client'
import { TRANSLATIONS, type Lang, type TranslationDict } from '../i18n/translations'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type ChampionMetaEntry,
  type DraftMode,
  type DraftState,
  type DraftStep,
  type FearlessGameRecord,
  type ModelInfo,
  type PickSlot,
  type PredictionResponse,
  type RoleIndex,
  type SavedDraft,
  type SeriesFormat,
  type Side,
  type WinratePoint,
} from '../types/draft'

export type Theme = 'light' | 'dark'

const STORAGE_KEY = 'lol_draft_history_v1'
const LANG_KEY = 'lol_draft_lang_v1'
const THEME_KEY = 'lol_draft_theme_v2'
const MODEL_KEY = 'lol_draft_model_v1'
export const AI_SPEED_OPTIONS = [900, 1600, 2600] as const
export const TURN_DURATION_SEC = 30

function createInitialDraft(): DraftState {
  return {
    step: 0,
    blueBans: Array(5).fill(null),
    redBans: Array(5).fill(null),
    bluePicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
    redPicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
  }
}

function loadInitialTheme(): Theme {
  try {
    return localStorage.getItem(THEME_KEY) === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

function loadInitialLang(): Lang {
  try {
    return localStorage.getItem(LANG_KEY) === 'en' ? 'en' : 'fr'
  } catch {
    return 'fr'
  }
}

function loadInitialModelId(): number {
  try {
    const raw = Number(localStorage.getItem(MODEL_KEY))
    return Number.isFinite(raw) && raw >= 1 ? raw : 4
  } catch {
    return 4
  }
}

function loadSavedDrafts(): SavedDraft[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? (JSON.parse(raw) as SavedDraft[]) : []
  } catch {
    return []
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

export function pickBestRoleForChampion(
  champId: number,
  available: number[],
  metaMap: Record<string, ChampionMetaEntry>,
  preferred?: RoleIndex,
  explicitOverride?: RoleIndex
): RoleIndex {
  if (explicitOverride !== undefined) return explicitOverride
  const entry = metaMap[String(champId)]
  if (entry && entry.role_distribution.length === 5) {
    let bestRole: RoleIndex | null = null
    let bestShare = -1
    for (let i = 0; i < 5; i++) {
      if (available[i] === 1 && entry.role_distribution[i] > bestShare) {
        bestShare = entry.role_distribution[i]
        bestRole = i as RoleIndex
      }
    }
    if (bestRole !== null && bestShare > 0.02) return bestRole
    if (entry.primary_role !== null && available[entry.primary_role] === 1) {
      return entry.primary_role
    }
  }
  return pickFirstAvailableRole(preferred, available)
}

interface DraftContextValue {
  lang: Lang
  setLang: (lang: Lang) => void
  t: TranslationDict
  theme: Theme
  toggleTheme: () => void

  champions: Champion[]
  championsById: Map<number, Champion>
  championsMeta: Record<string, ChampionMetaEntry>
  ddragonVersion: string
  models: ModelInfo[]
  device: string
  selectedModelId: number
  setSelectedModelId: (id: number) => void
  targetRole: RoleIndex | null
  setTargetRole: (r: RoleIndex | null) => void
  compareMode: boolean
  setCompareMode: (v: boolean) => void

  mode: DraftMode
  setMode: (mode: DraftMode) => void
  aiSimRunning: boolean
  setAiSimRunning: (v: boolean) => void
  aiDelayMs: number
  cycleAiSpeed: () => void
  timerEnabled: boolean
  setTimerEnabled: (v: boolean) => void
  secondsLeft: number
  seriesFormat: SeriesFormat
  fearlessHistory: FearlessGameRecord[]
  fearlessLockedIds: Set<number>
  changeSeriesFormat: (fmt: SeriesFormat) => void
  nextFearlessGame: () => void

  draft: DraftState
  currentStep: DraftStep | null
  usedChampionIds: Set<number>
  blueRolesAvailable: number[]
  redRolesAvailable: number[]
  isAiTurn: boolean
  winrateHistory: WinratePoint[]
  winrateDelta: number | null
  canUndo: boolean

  selectedChampion: Champion | null
  setSelectedChampion: (c: Champion | null) => void
  hoveredChampion: Champion | null
  setHoveredChampion: (c: Champion | null) => void
  previewChampion: Champion | null

  prediction: PredictionResponse | null
  comparePrediction: PredictionResponse | null
  isPredicting: boolean
  predictError: string | null
  bootError: string | null

  commitChampion: (
    champOverride?: Champion,
    source?: SavedDraft['source'],
    roleOverride?: RoleIndex
  ) => void
  handleAutoPick: () => void
  handleSkipBans: () => void
  handleUndo: () => void
  handleReset: () => void
  handleRoleChange: (side: Side, slotIndex: number, newRole: RoleIndex) => void

  savedDrafts: SavedDraft[]
  saveDraftSnapshot: (source?: SavedDraft['source']) => void
  loadSavedDraft: (saved: SavedDraft) => void
  deleteSavedDraft: (id: string) => void
  clearSavedDrafts: () => void

  showSummary: boolean
  setShowSummary: (v: boolean) => void
  cmdOpen: boolean
  setCmdOpen: (v: boolean) => void
  activeSurface: 'live' | 'arena'
  setActiveSurface: (s: 'live' | 'arena') => void
  toastMessage: string | null
}

const DraftContext = createContext<DraftContextValue | null>(null)

export function DraftProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(loadInitialLang)
  const t = TRANSLATIONS[lang]
  const [theme, setTheme] = useState<Theme>(loadInitialTheme)
  const [activeSurface, setActiveSurface] = useState<'live' | 'arena'>('live')

  const [champions, setChampions] = useState<Champion[]>([])
  const [championsMeta, setChampionsMeta] = useState<Record<string, ChampionMetaEntry>>({})
  const [ddragonVersion, setDdragonVersion] = useState('')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [device, setDevice] = useState('cpu')
  const [selectedModelId, setSelectedModelId] = useState<number>(loadInitialModelId)
  const [targetRole, setTargetRole] = useState<RoleIndex | null>(null)
  const [compareMode, setCompareMode] = useState(false)

  const [mode, setModeState] = useState<DraftMode>('solo')
  const [aiSimRunning, setAiSimRunning] = useState(true)
  const [aiDelayMs, setAiDelayMs] = useState<number>(1600)
  const [timerEnabled, setTimerEnabled] = useState(false)
  const [secondsLeft, setSecondsLeft] = useState(TURN_DURATION_SEC)
  const [skipBansQueued, setSkipBansQueued] = useState(false)

  const [seriesFormat, setSeriesFormat] = useState<SeriesFormat>('bo1')
  const [fearlessHistory, setFearlessHistory] = useState<FearlessGameRecord[]>([])

  const [draft, setDraft] = useState<DraftState>(createInitialDraft)
  const [history, setHistory] = useState<
    { draft: DraftState; winrateHistory: WinratePoint[] }[]
  >([])
  const [winrateHistory, setWinrateHistory] = useState<WinratePoint[]>([])
  const [savedDrafts, setSavedDrafts] = useState<SavedDraft[]>(loadSavedDrafts)

  const [selectedChampion, setSelectedChampion] = useState<Champion | null>(null)
  const [hoveredChampion, setHoveredChampion] = useState<Champion | null>(null)
  const [showSummary, setShowSummary] = useState(false)
  const [cmdOpen, setCmdOpen] = useState(false)
  const [hashHydrated, setHashHydrated] = useState(false)
  const [toastMessage, setToastMessage] = useState<string | null>(null)

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [comparePrediction, setComparePrediction] =
    useState<PredictionResponse | null>(null)
  const [isPredicting, setIsPredicting] = useState(false)
  const [bootError, setBootError] = useState<string | null>(null)
  const [predictError, setPredictError] = useState<string | null>(null)

  const flashToast = useCallback((msg: string) => {
    setToastMessage(msg)
    window.setTimeout(() => {
      setToastMessage((cur) => (cur === msg ? null : cur))
    }, 2000)
  }, [])

  const setMode = useCallback((next: DraftMode) => {
    setModeState(next)
    if (next === 'ai_vs_ai') setAiSimRunning(true)
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme((th) => (th === 'light' ? 'dark' : 'light'))
  }, [])

  const cycleAiSpeed = useCallback(() => {
    setAiDelayMs((cur) => {
      const idx = AI_SPEED_OPTIONS.indexOf(cur as (typeof AI_SPEED_OPTIONS)[number])
      return AI_SPEED_OPTIONS[(idx + 1) % AI_SPEED_OPTIONS.length]
    })
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(LANG_KEY, lang)
    } catch {
      // ignore
    }
  }, [lang])

  useEffect(() => {
    try {
      localStorage.setItem(MODEL_KEY, String(selectedModelId))
    } catch {
      // ignore
    }
  }, [selectedModelId])

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try {
      localStorage.setItem(THEME_KEY, theme)
    } catch {
      // ignore
    }
  }, [theme])

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(savedDrafts.slice(0, 50)))
    } catch {
      // ignore
    }
  }, [savedDrafts])

  useEffect(() => {
    let cancelled = false
    Promise.all([getModels(), getHealth()])
      .then(([modelsRes, healthRes]) => {
        if (cancelled) return
        setModels(modelsRes)
        setDevice(healthRes.device)
        if (modelsRes.length > 0 && !modelsRes.some((m) => m.id === selectedModelId)) {
          setSelectedModelId(modelsRes[0].id)
        }
      })
      .catch((err) => {
        if (cancelled) return
        setBootError(
          `${t.backendUnavailableSub} (${err instanceof Error ? err.message : String(err)}).`
        )
      })
    getChampionsMeta('ALL')
      .then((res) => {
        if (!cancelled) setChampionsMeta(res.champions ?? {})
      })
      .catch(() => {
        // Meta optional for role priors; falls back to model prediction
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    getChampions(lang === 'fr' ? 'fr_FR' : 'en_US')
      .then((champsRes) => {
        if (cancelled) return
        setChampions(champsRes.champions)
        setDdragonVersion(champsRes.version)
      })
      .catch((err) => {
        if (cancelled) return
        setBootError(
          `${t.backendUnavailableSub} (${err instanceof Error ? err.message : String(err)}).`
        )
      })
    return () => {
      cancelled = true
    }
  }, [lang])

  const championsById = useMemo(() => {
    const map = new Map<number, Champion>()
    for (const c of champions) map.set(c.id, c)
    return map
  }, [champions])

  useEffect(() => {
    if (hashHydrated || championsById.size === 0) return
    setHashHydrated(true)
    const hash = window.location.hash
    if (!hash.startsWith('#draft=')) return
    try {
      const payload = JSON.parse(atob(hash.slice(7)))
      const mapChamp = (id: number | null) => (id ? championsById.get(id) ?? null : null)
      const mapPick = (entry: [number, RoleIndex] | null): PickSlot =>
        entry
          ? { champion: championsById.get(entry[0]) ?? null, role: entry[1] }
          : { champion: null, role: null }
      setDraft({
        step: Number(payload.s ?? 0),
        blueBans: (payload.bb ?? []).map(mapChamp),
        redBans: (payload.rb ?? []).map(mapChamp),
        bluePicks: (payload.bp ?? []).map(mapPick),
        redPicks: (payload.rp ?? []).map(mapPick),
      })
    } catch {
      // ignore malformed hash
    }
  }, [hashHydrated, championsById])

  const fearlessLockedIds = useMemo(() => {
    const ids = new Set<number>()
    if (activeSurface !== 'arena' || seriesFormat === 'bo1') return ids
    for (const g of fearlessHistory) {
      for (const id of g.bluePickIds) ids.add(id)
      for (const id of g.redPickIds) ids.add(id)
    }
    return ids
  }, [activeSurface, seriesFormat, fearlessHistory])

  const usedChampionIds = useMemo(() => {
    const ids = new Set<number>(fearlessLockedIds)
    for (const c of draft.blueBans) if (c) ids.add(c.id)
    for (const c of draft.redBans) if (c) ids.add(c.id)
    for (const p of draft.bluePicks) if (p.champion) ids.add(p.champion.id)
    for (const p of draft.redPicks) if (p.champion) ids.add(p.champion.id)
    return ids
  }, [draft, fearlessLockedIds])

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

  const effectiveMode: DraftMode = activeSurface === 'live' ? 'solo' : mode

  const isAiTurn = useMemo(() => {
    if (!currentStep) return false
    if (effectiveMode === 'ai_vs_ai') return aiSimRunning
    if (effectiveMode === 'vs_ai_blue') return currentStep.side === 'red'
    if (effectiveMode === 'vs_ai_red') return currentStep.side === 'blue'
    return false
  }, [currentStep, effectiveMode, aiSimRunning])

  useEffect(() => {
    if (models.length === 0) return

    const stepForApi = currentStep ? currentStep.step : 19
    const nextPhase = currentStep ? (currentStep.phase === 'pick' ? 1 : 0) : 1
    const nextSide = currentStep ? (currentStep.side === 'blue' ? 1 : 0) : 0

    const basePayload = {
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
      target_role: currentStep?.phase === 'pick' ? targetRole : null,
    }

    let cancelled = false
    setIsPredicting(true)
    setPredictError(null)

    const shouldCompare = activeSurface === 'arena' && compareMode
    const otherModel = shouldCompare
      ? models.find((m) => m.id !== selectedModelId)
      : undefined

    const reqMain = predictDraft({ ...basePayload, model_id: selectedModelId })
    const reqCompare = otherModel
      ? predictDraft({ ...basePayload, model_id: otherModel.id })
      : Promise.resolve(null)

    Promise.all([reqMain, reqCompare])
      .then(([mainRes, compRes]) => {
        if (cancelled) return
        const filterRecs = (res: PredictionResponse | null): PredictionResponse | null => {
          if (!res || fearlessLockedIds.size === 0) return res
          return {
            ...res,
            top_champions: res.top_champions.filter((id) => !fearlessLockedIds.has(id)),
            recommendations: res.recommendations.filter(
              (r) => !fearlessLockedIds.has(r.champion_id)
            ),
          }
        }
        setPrediction(filterRecs(mainRes))
        setComparePrediction(filterRecs(compRes))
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
  }, [
    draft,
    selectedModelId,
    targetRole,
    compareMode,
    activeSurface,
    models,
    blueRolesAvailable,
    redRolesAvailable,
    currentStep,
    fearlessLockedIds,
  ])

  const persistSnapshot = useCallback(
    (
      targetDraft: DraftState,
      targetHistory: WinratePoint[],
      blueWr: number,
      sourceOverride?: SavedDraft['source']
    ) => {
      const activeModel = models.find((m) => m.id === selectedModelId)
      const inferredSource: SavedDraft['source'] =
        sourceOverride ??
        (activeSurface === 'live'
          ? 'live'
          : mode === 'ai_vs_ai'
            ? 'arena_sim'
            : mode === 'solo'
              ? 'live'
              : 'arena_ai')

      const result: SavedDraft['result'] =
        blueWr >= 0.505 ? 'blue_win' : blueWr <= 0.495 ? 'red_win' : 'even'

      const entry: SavedDraft = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        createdAt: new Date().toISOString(),
        modelLabel: activeModel?.label ?? `Model ${selectedModelId}`,
        blueWinrate: blueWr,
        source: inferredSource,
        result,
        draft: targetDraft,
        winrateHistory: targetHistory,
      }
      setSavedDrafts((prev) => [entry, ...prev])
      flashToast(t.savedToast)
    },
    [models, selectedModelId, activeSurface, mode, flashToast, t.savedToast]
  )

  const saveDraftSnapshot = useCallback(
    (source?: SavedDraft['source']) => {
      persistSnapshot(draft, winrateHistory, prediction?.blue_winrate ?? 0.5, source)
    },
    [persistSnapshot, draft, winrateHistory, prediction]
  )

  const commitChampion = useCallback(
    (
      champOverride?: Champion,
      source?: SavedDraft['source'],
      roleOverride?: RoleIndex
    ) => {
      const champ = champOverride ?? selectedChampion
      if (!champ || !currentStep || usedChampionIds.has(champ.id)) return

      const currentBlueWr = prediction?.blue_winrate ?? 0.5
      const nextPoint: WinratePoint = {
        step: currentStep.step + 1,
        label: `${currentStep.label} (${champ.name})`,
        blueWinrate: currentBlueWr,
        champion: champ,
        side: currentStep.side,
        phase: currentStep.phase,
      }

      const nextWinrateHistory = [...winrateHistory, nextPoint]
      const nextStepIdx = draft.step + 1
      const nextDraft: DraftState = {
        step: nextStepIdx,
        blueBans: [...draft.blueBans],
        redBans: [...draft.redBans],
        bluePicks: draft.bluePicks.map((p) => ({ ...p })),
        redPicks: draft.redPicks.map((p) => ({ ...p })),
      }

      if (currentStep.phase === 'ban') {
        if (currentStep.side === 'blue') {
          nextDraft.blueBans[currentStep.slotIndex] = champ
        } else {
          nextDraft.redBans[currentStep.slotIndex] = champ
        }
      } else {
        if (currentStep.side === 'blue') {
          const avail = computeAvailableRoles(draft.bluePicks)
          const role = pickBestRoleForChampion(
            champ.id,
            avail,
            championsMeta,
            prediction?.top_roles,
            roleOverride
          )
          nextDraft.bluePicks[currentStep.slotIndex] = { champion: champ, role }
        } else {
          const avail = computeAvailableRoles(draft.redPicks)
          const role = pickBestRoleForChampion(
            champ.id,
            avail,
            championsMeta,
            prediction?.top_roles,
            roleOverride
          )
          nextDraft.redPicks[currentStep.slotIndex] = { champion: champ, role }
        }
      }

      setHistory((prev) => [...prev, { draft, winrateHistory }])
      setWinrateHistory(nextWinrateHistory)
      setDraft(nextDraft)
      setSelectedChampion(null)
      setHoveredChampion(null)

      if (nextStepIdx >= DRAFT_SEQUENCE.length) {
        persistSnapshot(nextDraft, nextWinrateHistory, currentBlueWr, source)
        setShowSummary(true)
      }
    },
    [
      selectedChampion,
      currentStep,
      usedChampionIds,
      draft,
      winrateHistory,
      prediction,
      championsMeta,
      persistSnapshot,
    ]
  )

  const handleAutoPick = useCallback(() => {
    if (!currentStep) return
    if (prediction && prediction.top_champions.length > 0) {
      for (const cid of prediction.top_champions) {
        if (!usedChampionIds.has(cid)) {
          const champ = championsById.get(cid)
          if (champ) {
            commitChampion(champ)
            return
          }
        }
      }
    }
    const fallback = champions.find((c) => !usedChampionIds.has(c.id))
    if (fallback) commitChampion(fallback)
  }, [currentStep, prediction, usedChampionIds, championsById, champions, commitChampion])

  const handleSkipBans = useCallback(() => {
    if (draft.step < 6) setSkipBansQueued(true)
  }, [draft.step])

  // Automated AI turn execution
  useEffect(() => {
    if (!currentStep || isPredicting || !prediction) return
    if (skipBansQueued) {
      if (draft.step < 6) {
        const timer = window.setTimeout(() => handleAutoPick(), 200)
        return () => window.clearTimeout(timer)
      }
      setSkipBansQueued(false)
    }
    if (!isAiTurn) return
    const delay = effectiveMode === 'ai_vs_ai' ? aiDelayMs : 800
    const timer = window.setTimeout(() => handleAutoPick(), delay)
    return () => window.clearTimeout(timer)
  }, [
    currentStep,
    isPredicting,
    prediction,
    skipBansQueued,
    draft.step,
    isAiTurn,
    effectiveMode,
    aiDelayMs,
    handleAutoPick,
  ])

  const activeTimer = activeSurface === 'arena' && timerEnabled

  useEffect(() => {
    setSecondsLeft(TURN_DURATION_SEC)
  }, [draft.step, activeTimer, effectiveMode])

  useEffect(() => {
    if (!activeTimer || !currentStep || isAiTurn) return
    const interval = window.setInterval(() => {
      setSecondsLeft((prev) => (prev > 0 ? prev - 1 : 0))
    }, 1000)
    return () => window.clearInterval(interval)
  }, [activeTimer, currentStep, isAiTurn])

  useEffect(() => {
    if (!activeTimer || secondsLeft > 0 || !currentStep || isAiTurn) return
    if (selectedChampion && !usedChampionIds.has(selectedChampion.id)) {
      commitChampion(selectedChampion)
      return
    }
    handleAutoPick()
  }, [
    activeTimer,
    secondsLeft,
    currentStep,
    isAiTurn,
    selectedChampion,
    usedChampionIds,
    commitChampion,
    handleAutoPick,
  ])

  const handleUndo = useCallback(() => {
    setSkipBansQueued(false)
    setAiSimRunning(false)
    setHistory((prev) => {
      if (prev.length === 0) return prev
      let targetIdx = prev.length - 1
      if (
        activeSurface === 'arena' &&
        (mode === 'vs_ai_blue' || mode === 'vs_ai_red')
      ) {
        const aiSide: Side = mode === 'vs_ai_blue' ? 'red' : 'blue'
        while (
          targetIdx > 0 &&
          DRAFT_SEQUENCE[prev[targetIdx].draft.step]?.side === aiSide
        ) {
          targetIdx -= 1
        }
      }
      const target = prev[targetIdx]
      setDraft(target.draft)
      setWinrateHistory(target.winrateHistory)
      setSelectedChampion(null)
      setShowSummary(false)
      return prev.slice(0, targetIdx)
    })
  }, [activeSurface, mode])

  const handleReset = useCallback(() => {
    setSkipBansQueued(false)
    setDraft(createInitialDraft())
    setHistory([])
    setWinrateHistory([])
    setSelectedChampion(null)
    setHoveredChampion(null)
    setShowSummary(false)
    if (window.location.hash.startsWith('#draft=')) {
      window.history.replaceState(null, '', window.location.pathname)
    }
  }, [])

  const nextFearlessGame = useCallback(() => {
    const record: FearlessGameRecord = {
      gameNumber: fearlessHistory.length + 1,
      bluePickIds: draft.bluePicks
        .map((p) => p.champion?.id)
        .filter((id): id is number => id !== undefined),
      redPickIds: draft.redPicks
        .map((p) => p.champion?.id)
        .filter((id): id is number => id !== undefined),
      blueWinrate: prediction?.blue_winrate ?? 0.5,
    }
    setFearlessHistory((prev) => [...prev, record])
    handleReset()
  }, [fearlessHistory.length, draft.bluePicks, draft.redPicks, prediction, handleReset])

  const changeSeriesFormat = useCallback(
    (fmt: SeriesFormat) => {
      setSeriesFormat(fmt)
      setFearlessHistory([])
      handleReset()
    },
    [handleReset]
  )

  const handleRoleChange = useCallback(
    (side: Side, slotIndex: number, newRole: RoleIndex) => {
      setDraft((prev) => {
        const key = side === 'blue' ? 'bluePicks' : 'redPicks'
        const currentRole = prev[key][slotIndex].role
        const existingIdx = prev[key].findIndex(
          (p, i) => i !== slotIndex && p.champion !== null && p.role === newRole
        )
        const updated = prev[key].map((p, i) => {
          if (i === slotIndex) return { ...p, role: newRole }
          if (i === existingIdx && currentRole !== null) return { ...p, role: currentRole }
          return p
        })
        return { ...prev, [key]: updated }
      })
    },
    []
  )

  const loadSavedDraft = useCallback((saved: SavedDraft) => {
    setDraft(saved.draft)
    setWinrateHistory(saved.winrateHistory)
    setHistory([])
    setSelectedChampion(null)
    setShowSummary(false)
  }, [])

  const deleteSavedDraft = useCallback((id: string) => {
    setSavedDrafts((prev) => prev.filter((item) => item.id !== id))
  }, [])

  const clearSavedDrafts = useCallback(() => {
    setSavedDrafts([])
  }, [])

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((v) => !v)
        return
      }
      if (cmdOpen) return
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        handleUndo()
        return
      }
      if (e.key === 'Escape') {
        if (showSummary) setShowSummary(false)
        else setSelectedChampion(null)
        return
      }
      if (
        e.key === 'Enter' &&
        selectedChampion &&
        currentStep &&
        !isAiTurn &&
        document.activeElement?.tagName !== 'BUTTON' &&
        document.activeElement?.tagName !== 'INPUT'
      ) {
        e.preventDefault()
        commitChampion()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    cmdOpen,
    handleUndo,
    showSummary,
    selectedChampion,
    currentStep,
    isAiTurn,
    commitChampion,
  ])

  const winrateDelta = useMemo(() => {
    if (winrateHistory.length === 0 || !prediction) return null
    return prediction.blue_winrate - winrateHistory[winrateHistory.length - 1].blueWinrate
  }, [winrateHistory, prediction])

  const previewChampion = useMemo(() => {
    if (!currentStep || isAiTurn) return null
    const candidate = hoveredChampion ?? selectedChampion
    if (!candidate || usedChampionIds.has(candidate.id)) return null
    return candidate
  }, [currentStep, isAiTurn, hoveredChampion, selectedChampion, usedChampionIds])

  const value: DraftContextValue = {
    lang,
    setLang,
    t,
    theme,
    toggleTheme,
    champions,
    championsById,
    championsMeta,
    ddragonVersion,
    models,
    device,
    selectedModelId,
    setSelectedModelId,
    targetRole,
    setTargetRole,
    compareMode,
    setCompareMode,
    mode,
    setMode,
    aiSimRunning,
    setAiSimRunning,
    aiDelayMs,
    cycleAiSpeed,
    timerEnabled,
    setTimerEnabled,
    secondsLeft,
    seriesFormat,
    fearlessHistory,
    fearlessLockedIds,
    changeSeriesFormat,
    nextFearlessGame,
    draft,
    currentStep,
    usedChampionIds,
    blueRolesAvailable,
    redRolesAvailable,
    isAiTurn,
    winrateHistory,
    winrateDelta,
    canUndo: history.length > 0,
    selectedChampion,
    setSelectedChampion,
    hoveredChampion,
    setHoveredChampion,
    previewChampion,
    prediction,
    comparePrediction,
    isPredicting,
    predictError,
    bootError,
    commitChampion,
    handleAutoPick,
    handleSkipBans,
    handleUndo,
    handleReset,
    handleRoleChange,
    savedDrafts,
    saveDraftSnapshot,
    loadSavedDraft,
    deleteSavedDraft,
    clearSavedDrafts,
    showSummary,
    setShowSummary,
    cmdOpen,
    setCmdOpen,
    activeSurface,
    setActiveSurface,
    toastMessage,
  }

  return <DraftContext.Provider value={value}>{children}</DraftContext.Provider>
}

export function useDraft() {
  const ctx = useContext(DraftContext)
  if (!ctx) throw new Error('useDraft must be used inside DraftProvider')
  return ctx
}
