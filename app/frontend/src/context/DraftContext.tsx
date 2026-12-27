import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import {
  clearDrafts,
  createDraft,
  deleteDraft,
  getChampions,
  getChampionsMeta,
  getHealth,
  getModels,
  importDrafts,
  listDrafts,
  predictDraft,
  updatePreferences,
} from '../api/client'
import { TRANSLATIONS, type Lang, type TranslationDict } from '../i18n/translations'
import type { ImportDraftsResponse, NormalizedSavedDraft } from '../types/auth'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type ChampionMetaEntry,
  type DraftMode,
  type DraftState,
  type DraftStep,
  type FearlessGameRecord,
  type ModelInfo,
  type PredictionResponse,
  type RoleIndex,
  type SavedDraft,
  type SeriesFormat,
  type Side,
  type WinratePoint,
} from '../types/draft'
import {
  applyDraftCommit,
  buildSavedDraftEntry,
  computeAvailableRoles,
  createInitialDraft,
  filterFearlessPrediction,
  hydrateDraftFromHash,
  pickBestRoleForChampion,
  swapOrAssignRole,
} from '../utils/draftAnalytics'
import { dehydrateDraft, hydrateDraft } from '../utils/draftCodec'
import { useAuth } from './AuthContext'

export { pickBestRoleForChampion }
export type Theme = 'light' | 'dark'

const STORAGE_KEY = 'lol_draft_history_v1'
const LANG_KEY = 'lol_draft_lang_v1'
const THEME_KEY = 'lol_draft_theme_v2'
const MODEL_KEY = 'lol_draft_model_v1'
const IMPORT_BATCH_SIZE = 50
export const AI_SPEED_OPTIONS = [900, 1600, 2600] as const
export const TURN_DURATION_SEC = 30

function readStorage<T>(key: string, parse: (raw: string | null) => T, fallback: T): T {
  try {
    return parse(localStorage.getItem(key))
  } catch {
    return fallback
  }
}

function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    // storage unavailable
  }
}

function removeStorage(key: string): void {
  try {
    localStorage.removeItem(key)
  } catch {
    // storage unavailable
  }
}

function readLocalLang(): Lang {
  return readStorage(LANG_KEY, (r) => (r === 'en' ? 'en' : 'fr'), 'fr')
}

function readLocalTheme(): Theme {
  return readStorage(THEME_KEY, (r) => (r === 'light' ? 'light' : 'dark'), 'dark')
}

function readLocalModelId(): number {
  return readStorage(
    MODEL_KEY,
    (r) => {
      const n = Number(r)
      return Number.isFinite(n) && n >= 1 ? n : 4
    },
    4
  )
}

function readLocalDrafts(): SavedDraft[] {
  return readStorage(
    STORAGE_KEY,
    (r) => {
      if (!r) return []
      const parsed: unknown = JSON.parse(r)
      return Array.isArray(parsed) ? (parsed as SavedDraft[]) : []
    },
    []
  )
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
  activeRoleFilter: RoleIndex | 'all'
  setActiveRoleFilter: (role: RoleIndex | 'all') => void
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
  isCurrentDraftSaved: boolean
  saveDraftSnapshot: (source?: SavedDraft['source']) => void
  loadSavedDraft: (saved: SavedDraft) => void
  deleteSavedDraft: (id: string) => void
  clearSavedDrafts: () => void
  localDraftCount: number
  importLocalDrafts: () => Promise<ImportDraftsResponse | null>
  isAccountSynced: boolean

  showSummary: boolean
  setShowSummary: (v: boolean) => void
  cmdOpen: boolean
  setCmdOpen: (v: boolean) => void
  activeSurface: 'live' | 'arena'
  setActiveSurface: (s: 'live' | 'arena') => void
  arenaStarted: boolean
  setArenaStarted: (v: boolean) => void
  toastMessage: string | null
}

const DraftContext = createContext<DraftContextValue | null>(null)

export function DraftProvider({ children }: { children: ReactNode }) {
  const {
    user,
    preferences: authPreferences,
    setPreferences: setAuthPreferences,
  } = useAuth()

  const [lang, setLangState] = useState<Lang>(readLocalLang)
  const t = TRANSLATIONS[lang]
  const langRef = useRef<Lang>(lang)
  langRef.current = lang
  const userIdRef = useRef<string | null>(user?.id ?? null)
  userIdRef.current = user?.id ?? null
  const prefSeqRef = useRef({ lang: 0, theme: 0, model: 0 })
  const importingRef = useRef(false)

  const [theme, setThemeState] = useState<Theme>(readLocalTheme)
  const [activeSurface, setActiveSurface] = useState<'live' | 'arena'>('live')
  const [arenaStarted, setArenaStarted] = useState(false)

  const [champions, setChampions] = useState<Champion[]>([])
  const [championsMeta, setChampionsMeta] = useState<Record<string, ChampionMetaEntry>>({})
  const [ddragonVersion, setDdragonVersion] = useState('')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [device, setDevice] = useState('cpu')
  const [selectedModelId, setSelectedModelIdState] = useState<number>(readLocalModelId)
  const [compareMode, setCompareMode] = useState(false)

  const [mode, setModeState] = useState<DraftMode>('solo')
  const [aiSimRunning, setAiSimRunning] = useState(false)
  const [aiDelayMs, setAiDelayMs] = useState<number>(1600)
  const [timerEnabled, setTimerEnabled] = useState(false)
  const [secondsLeft, setSecondsLeft] = useState(TURN_DURATION_SEC)
  const [skipBansQueued, setSkipBansQueued] = useState(false)
  const [activeRoleFilter, setActiveRoleFilter] = useState<RoleIndex | 'all'>('all')

  const [seriesFormat, setSeriesFormat] = useState<SeriesFormat>('bo1')
  const [fearlessHistory, setFearlessHistory] = useState<FearlessGameRecord[]>([])

  const [draft, setDraft] = useState<DraftState>(createInitialDraft)
  const [history, setHistory] = useState<
    { draft: DraftState; winrateHistory: WinratePoint[] }[]
  >([])
  const [winrateHistory, setWinrateHistory] = useState<WinratePoint[]>([])
  const [localDrafts, setLocalDrafts] = useState<SavedDraft[]>(readLocalDrafts)
  const [serverDrafts, setServerDrafts] = useState<NormalizedSavedDraft[]>([])

  const [selectedChampion, setSelectedChampion] = useState<Champion | null>(null)
  const [hoveredChampion, setHoveredChampion] = useState<Champion | null>(null)
  const [showSummary, setShowSummary] = useState(false)
  const [cmdOpen, setCmdOpen] = useState(false)
  const [hashHydrated, setHashHydrated] = useState(false)
  const [toastMessage, setToastMessage] = useState<string | null>(null)
  const [lastSavedSignature, setLastSavedSignature] = useState<string | null>(null)
  const lastSavedSignatureRef = useRef<string | null>(null)
  lastSavedSignatureRef.current = lastSavedSignature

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
    }, 2600)
  }, [])

  const setMode = useCallback((next: DraftMode) => {
    setModeState(next)
    if (next !== 'ai_vs_ai') setAiSimRunning(false)
  }, [])

  const setLang = useCallback(
    (next: Lang) => {
      if (next === lang) return
      const prevLang = lang
      setLangState(next)
      const capturedUserId = user?.id ?? null
      if (capturedUserId) {
        const seq = ++prefSeqRef.current.lang
        updatePreferences({ lang: next })
          .then((updated) => {
            if (userIdRef.current !== capturedUserId) return
            setAuthPreferences(updated)
          })
          .catch(() => {
            if (userIdRef.current !== capturedUserId) return
            if (prefSeqRef.current.lang === seq) {
              setLangState(prevLang)
            }
            flashToast(TRANSLATIONS[prevLang].accountSyncError)
          })
      } else {
        writeStorage(LANG_KEY, next)
      }
    },
    [lang, user?.id, setAuthPreferences, flashToast]
  )

  const toggleTheme = useCallback(() => {
    const prevTheme = theme
    const next: Theme = prevTheme === 'light' ? 'dark' : 'light'
    setThemeState(next)
    const capturedUserId = user?.id ?? null
    if (capturedUserId) {
      const seq = ++prefSeqRef.current.theme
      updatePreferences({ theme: next })
        .then((updated) => {
          if (userIdRef.current !== capturedUserId) return
          setAuthPreferences(updated)
        })
        .catch(() => {
          if (userIdRef.current !== capturedUserId) return
          if (prefSeqRef.current.theme === seq) {
            setThemeState(prevTheme)
          }
          flashToast(TRANSLATIONS[langRef.current].accountSyncError)
        })
    } else {
      writeStorage(THEME_KEY, next)
    }
  }, [theme, user?.id, setAuthPreferences, flashToast])

  const setSelectedModelId = useCallback(
    (next: number) => {
      if (next === selectedModelId) return
      const prevModelId = selectedModelId
      setSelectedModelIdState(next)
      const capturedUserId = user?.id ?? null
      if (capturedUserId) {
        const seq = ++prefSeqRef.current.model
        updatePreferences({ selected_model_id: next })
          .then((updated) => {
            if (userIdRef.current !== capturedUserId) return
            setAuthPreferences(updated)
          })
          .catch(() => {
            if (userIdRef.current !== capturedUserId) return
            if (prefSeqRef.current.model === seq) {
              setSelectedModelIdState(prevModelId)
            }
            flashToast(TRANSLATIONS[langRef.current].accountSyncError)
          })
      } else {
        writeStorage(MODEL_KEY, String(next))
      }
    },
    [selectedModelId, user?.id, setAuthPreferences, flashToast]
  )

  const cycleAiSpeed = useCallback(() => {
    setAiDelayMs((cur) => {
      const idx = AI_SPEED_OPTIONS.indexOf(cur as (typeof AI_SPEED_OPTIONS)[number])
      return AI_SPEED_OPTIONS[(idx + 1) % AI_SPEED_OPTIONS.length]
    })
  }, [])

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  const prevUserIdRef = useRef<string | null>(null)
  useEffect(() => {
    const currentUserId = user?.id ?? null
    const prevUserId = prevUserIdRef.current
    if (currentUserId === prevUserId) return
    prevUserIdRef.current = currentUserId

    if (currentUserId) {
      if (authPreferences) {
        setLangState(authPreferences.lang)
        setThemeState(authPreferences.theme)
        setSelectedModelIdState(authPreferences.selected_model_id)
      }
    } else {
      setLangState(readLocalLang())
      setThemeState(readLocalTheme())
      setSelectedModelIdState(readLocalModelId())
      setLocalDrafts(readLocalDrafts())
    }
  }, [user?.id, authPreferences])

  useEffect(() => {
    const capturedUserId = user?.id ?? null
    if (!capturedUserId) {
      setServerDrafts([])
      return
    }
    let cancelled = false
    listDrafts({ limit: 200 })
      .then((res) => {
        if (cancelled || userIdRef.current !== capturedUserId) return
        setServerDrafts(res.items)
      })
      .catch(() => {
        if (cancelled || userIdRef.current !== capturedUserId) return
        flashToast(TRANSLATIONS[langRef.current].accountSyncError)
      })
    return () => {
      cancelled = true
    }
  }, [user?.id, flashToast])

  useEffect(() => {
    let cancelled = false
    Promise.all([getModels(), getHealth()])
      .then(([modelsRes, healthRes]) => {
        if (cancelled) return
        setModels(modelsRes)
        setDevice(healthRes.device)
        setSelectedModelIdState((cur) => {
          if (modelsRes.length === 0 || modelsRes.some((m) => m.id === cur)) return cur
          const v3 = modelsRes.find((m) => m.id === 4 || m.key === 'v3')
          return (v3 ?? modelsRes[0]).id
        })
      })
      .catch((err) => {
        if (!cancelled) {
          setBootError(
            `${t.backendUnavailableSub} (${err instanceof Error ? err.message : String(err)}).`
          )
        }
      })
    getChampionsMeta('ALL')
      .then((res) => {
        if (!cancelled) setChampionsMeta(res.champions ?? {})
      })
      .catch(() => {
        // Optional meta prior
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
        if (!cancelled) {
          setBootError(
            `${t.backendUnavailableSub} (${err instanceof Error ? err.message : String(err)}).`
          )
        }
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
    const hydrated = hydrateDraftFromHash(window.location.hash, championsById)
    if (hydrated) setDraft(hydrated)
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
  const arenaLive = activeSurface === 'arena' && arenaStarted
  const effectiveMode: DraftMode = arenaLive ? mode : 'solo'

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
    const sideAvailRoles =
      currentStep?.side === 'red' ? redRolesAvailable : blueRolesAvailable
    const targetRole =
      currentStep?.phase === 'pick' &&
      activeRoleFilter !== 'all' &&
      sideAvailRoles[activeRoleFilter] === 1
        ? activeRoleFilter
        : null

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
      blue_pick_roles: draft.bluePicks.map((p) => (p.champion ? p.role : null)),
      red_pick_roles: draft.redPicks.map((p) => (p.champion ? p.role : null)),
      target_role: targetRole,
      step: stepForApi,
      next_phase: nextPhase,
      next_side: nextSide,
    }

    let cancelled = false
    setIsPredicting(true)
    setPredictError(null)

    const shouldCompare = activeSurface === 'arena' && compareMode
    const otherModel = shouldCompare
      ? models.find((m) => m.id !== selectedModelId)
      : undefined

    Promise.all([
      predictDraft({ ...basePayload, model_id: selectedModelId }),
      otherModel ? predictDraft({ ...basePayload, model_id: otherModel.id }) : Promise.resolve(null),
    ])
      .then(([mainRes, compRes]) => {
        if (cancelled) return
        setPrediction(filterFearlessPrediction(mainRes, fearlessLockedIds))
        setComparePrediction(filterFearlessPrediction(compRes, fearlessLockedIds))
      })
      .catch((err) => {
        if (!cancelled) setPredictError(err instanceof Error ? err.message : String(err))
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
    compareMode,
    activeSurface,
    models,
    blueRolesAvailable,
    redRolesAvailable,
    activeRoleFilter,
    currentStep,
    fearlessLockedIds,
  ])

  const hydratedServerDrafts = useMemo(
    () => serverDrafts.map((dto) => hydrateDraft(dto, championsById)),
    [serverDrafts, championsById]
  )

  const savedDrafts = user ? hydratedServerDrafts : localDrafts
  const localDraftCount = localDrafts.length
  const isAccountSynced = Boolean(user)

  const draftSignature = useMemo(() => {
    const bBans = draft.blueBans.map((c) => c?.id ?? 0).join(',')
    const rBans = draft.redBans.map((c) => c?.id ?? 0).join(',')
    const bPicks = draft.bluePicks.map((p) => p.champion?.id ?? 0).join(',')
    const rPicks = draft.redPicks.map((p) => p.champion?.id ?? 0).join(',')
    return `${draft.step}|${bBans}|${rBans}|${bPicks}|${rPicks}`
  }, [draft])

  const isCurrentDraftSaved =
    lastSavedSignature !== null && lastSavedSignature === draftSignature

  const persistSnapshot = useCallback(
    (
      targetDraft: DraftState,
      targetHistory: WinratePoint[],
      blueWr: number,
      sourceOverride?: SavedDraft['source'],
      toastOverride?: string
    ) => {
      const bBans = targetDraft.blueBans.map((c) => c?.id ?? 0).join(',')
      const rBans = targetDraft.redBans.map((c) => c?.id ?? 0).join(',')
      const bPicks = targetDraft.bluePicks.map((p) => p.champion?.id ?? 0).join(',')
      const rPicks = targetDraft.redPicks.map((p) => p.champion?.id ?? 0).join(',')
      const sig = `${targetDraft.step}|${bBans}|${rBans}|${bPicks}|${rPicks}`
      if (lastSavedSignatureRef.current === sig) return
      lastSavedSignatureRef.current = sig
      setLastSavedSignature(sig)

      const activeModel = models.find((m) => m.id === selectedModelId)
      const entry = buildSavedDraftEntry({
        draft: targetDraft,
        winrateHistory: targetHistory,
        blueWinrate: blueWr,
        modelLabel: activeModel?.label ?? `Model ${selectedModelId}`,
        activeSurface,
        mode,
        sourceOverride,
      })
      const successMsg = toastOverride ?? TRANSLATIONS[langRef.current].savedToast
      const capturedUserId = user?.id ?? null
      if (capturedUserId) {
        createDraft(dehydrateDraft(entry))
          .then((created) => {
            if (userIdRef.current !== capturedUserId) return
            setServerDrafts((prev) => [
              created,
              ...prev.filter((item) => item.id !== created.id),
            ])
            flashToast(successMsg)
          })
          .catch(() => {
            if (userIdRef.current !== capturedUserId) return
            if (lastSavedSignatureRef.current === sig) {
              lastSavedSignatureRef.current = null
              setLastSavedSignature(null)
            }
            flashToast(TRANSLATIONS[langRef.current].accountSyncError)
          })
      } else {
        setLocalDrafts((prev) => {
          const next = [entry, ...prev].slice(0, 50)
          writeStorage(STORAGE_KEY, JSON.stringify(next))
          return next
        })
        flashToast(successMsg)
      }
    },
    [models, selectedModelId, activeSurface, mode, user?.id, flashToast]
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
      const nextWinrateHistory: WinratePoint[] = [
        ...winrateHistory,
        {
          step: currentStep.step + 1,
          label: `${currentStep.label} (${champ.name})`,
          blueWinrate: currentBlueWr,
          champion: champ,
          side: currentStep.side,
          phase: currentStep.phase,
        },
      ]
      const preferredRole =
        activeRoleFilter !== 'all' ? activeRoleFilter : prediction?.top_roles
      const nextDraft = applyDraftCommit(
        draft,
        currentStep,
        champ,
        championsMeta,
        preferredRole,
        roleOverride
      )

      setHistory((prev) => [...prev, { draft, winrateHistory }])
      setWinrateHistory(nextWinrateHistory)
      setDraft(nextDraft)
      setSelectedChampion(null)
      setHoveredChampion(null)

      if (nextDraft.step >= DRAFT_SEQUENCE.length) {
        persistSnapshot(
          nextDraft,
          nextWinrateHistory,
          currentBlueWr,
          source,
          TRANSLATIONS[langRef.current].draftCompleteSavedToast
        )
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
      activeRoleFilter,
      championsMeta,
      persistSnapshot,
    ]
  )

  const handleAutoPick = useCallback(() => {
    if (!currentStep) return
    for (const cid of prediction?.top_champions ?? []) {
      if (!usedChampionIds.has(cid)) {
        const champ = championsById.get(cid)
        if (champ) {
          commitChampion(champ)
          return
        }
      }
    }
    const fallback = champions.find((c) => !usedChampionIds.has(c.id))
    if (fallback) commitChampion(fallback)
  }, [currentStep, prediction, usedChampionIds, championsById, champions, commitChampion])

  const handleSkipBans = useCallback(() => {
    if (draft.step < 6) setSkipBansQueued(true)
  }, [draft.step])

  useEffect(() => {
    if (!currentStep || isPredicting || !prediction) return
    if (skipBansQueued) {
      if (draft.step < 6) {
        const timer = window.setTimeout(handleAutoPick, 200)
        return () => window.clearTimeout(timer)
      }
      setSkipBansQueued(false)
    }
    if (!isAiTurn) return
    const timer = window.setTimeout(
      handleAutoPick,
      effectiveMode === 'ai_vs_ai' ? aiDelayMs : 800
    )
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

  const activeTimer = arenaLive && timerEnabled

  useEffect(() => setSecondsLeft(TURN_DURATION_SEC), [draft.step, activeTimer, effectiveMode])

  useEffect(() => {
    if (!activeTimer || !currentStep || isAiTurn) return
    const interval = window.setInterval(
      () => setSecondsLeft((prev) => (prev > 0 ? prev - 1 : 0)),
      1000
    )
    return () => window.clearInterval(interval)
  }, [activeTimer, currentStep, isAiTurn])

  useEffect(() => {
    if (!activeTimer || secondsLeft > 0 || !currentStep || isAiTurn) return
    if (selectedChampion && !usedChampionIds.has(selectedChampion.id)) {
      commitChampion(selectedChampion)
    } else {
      handleAutoPick()
    }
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
      if (activeSurface === 'arena' && (mode === 'vs_ai_blue' || mode === 'vs_ai_red')) {
        const aiSide: Side = mode === 'vs_ai_blue' ? 'red' : 'blue'
        while (targetIdx > 0 && DRAFT_SEQUENCE[prev[targetIdx].draft.step]?.side === aiSide) {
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
      setDraft((prev) => swapOrAssignRole(prev, side, slotIndex, newRole))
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

  const deleteSavedDraft = useCallback(
    (id: string) => {
      const capturedUserId = user?.id ?? null
      if (capturedUserId) {
        deleteDraft(id)
          .then(() => {
            if (userIdRef.current !== capturedUserId) return
            setServerDrafts((prev) => prev.filter((item) => item.id !== id))
          })
          .catch(() => {
            if (userIdRef.current !== capturedUserId) return
            flashToast(TRANSLATIONS[langRef.current].accountSyncError)
          })
      } else {
        setLocalDrafts((prev) => {
          const next = prev.filter((item) => item.id !== id)
          writeStorage(STORAGE_KEY, JSON.stringify(next))
          return next
        })
      }
    },
    [user?.id, flashToast]
  )

  const clearSavedDrafts = useCallback(() => {
    const capturedUserId = user?.id ?? null
    if (capturedUserId) {
      clearDrafts()
        .then(() => {
          if (userIdRef.current !== capturedUserId) return
          setServerDrafts([])
        })
        .catch(() => {
          if (userIdRef.current !== capturedUserId) return
          flashToast(TRANSLATIONS[langRef.current].accountSyncError)
        })
    } else {
      setLocalDrafts([])
      writeStorage(STORAGE_KEY, JSON.stringify([]))
    }
  }, [user?.id, flashToast])

  const importLocalDrafts = useCallback(async (): Promise<ImportDraftsResponse | null> => {
    const capturedUserId = user?.id ?? null
    if (!capturedUserId || importingRef.current) return null
    const rawLocal = readLocalDrafts()
    if (rawLocal.length === 0) {
      setLocalDrafts([])
      return null
    }

    importingRef.current = true
    let totalImported = 0
    let totalSkipped = 0
    let totalSkippedLimit = 0
    let totalProcessed = 0
    let offset = 0

    try {
      while (offset < rawLocal.length) {
        const batch = rawLocal.slice(offset, offset + IMPORT_BATCH_SIZE)
        const res = await importDrafts(batch.map(dehydrateDraft))
        totalImported += res.imported
        totalSkipped += res.skipped
        totalSkippedLimit += res.skipped_limit
        totalProcessed = res.total
        offset += batch.length
        if (userIdRef.current !== capturedUserId) {
          if (totalSkippedLimit === 0) {
            const remaining = rawLocal.slice(offset)
            if (remaining.length === 0) removeStorage(STORAGE_KEY)
            else writeStorage(STORAGE_KEY, JSON.stringify(remaining))
            setLocalDrafts(remaining)
          }
          return null
        }
      }

      if (totalSkippedLimit === 0) {
        removeStorage(STORAGE_KEY)
        setLocalDrafts([])
      }

      if (totalSkippedLimit === 0 || totalImported > 0) {
        try {
          const refreshed = await listDrafts({ limit: 200 })
          if (userIdRef.current === capturedUserId) {
            setServerDrafts(refreshed.items)
          }
        } catch {
          // Import succeeded; server list will catch up on next refresh
        }
      }

      if (userIdRef.current === capturedUserId) {
        if (totalSkippedLimit > 0) {
          flashToast(
            TRANSLATIONS[langRef.current].accountImportCapReached
              .replace('{imported}', String(totalImported))
              .replace('{skippedLimit}', String(totalSkippedLimit))
          )
        } else {
          flashToast(
            TRANSLATIONS[langRef.current].accountImportSuccess
              .replace('{imported}', String(totalImported))
              .replace('{skipped}', String(totalSkipped))
          )
        }
      }
      return {
        imported: totalImported,
        skipped: totalSkipped,
        skipped_limit: totalSkippedLimit,
        total: totalProcessed,
      }
    } catch {
      if (offset > 0) {
        if (totalSkippedLimit === 0) {
          const remaining = rawLocal.slice(offset)
          writeStorage(STORAGE_KEY, JSON.stringify(remaining))
          setLocalDrafts(remaining)
        }
        if (userIdRef.current === capturedUserId) {
          try {
            const refreshed = await listDrafts({ limit: 200 })
            if (userIdRef.current === capturedUserId) {
              setServerDrafts(refreshed.items)
            }
          } catch {
            // Keep remaining local drafts for safe retry
          }
        }
      }
      if (userIdRef.current === capturedUserId) {
        flashToast(TRANSLATIONS[langRef.current].accountImportError)
      }
      return null
    } finally {
      importingRef.current = false
    }
  }, [user?.id, flashToast])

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
  }, [cmdOpen, handleUndo, showSummary, selectedChampion, currentStep, isAiTurn, commitChampion])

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
    activeRoleFilter,
    setActiveRoleFilter,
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
    isCurrentDraftSaved,
    loadSavedDraft,
    deleteSavedDraft,
    clearSavedDrafts,
    localDraftCount,
    importLocalDrafts,
    isAccountSynced,
    showSummary,
    setShowSummary,
    cmdOpen,
    setCmdOpen,
    activeSurface,
    setActiveSurface,
    arenaStarted,
    setArenaStarted,
    toastMessage,
  }

  return <DraftContext.Provider value={value}>{children}</DraftContext.Provider>
}

export function useDraft() {
  const ctx = useContext(DraftContext)
  if (!ctx) throw new Error('useDraft must be used inside DraftProvider')
  return ctx
}
