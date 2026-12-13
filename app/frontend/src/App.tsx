import { useCallback, useEffect, useMemo, useState } from 'react'
import { getChampions, getHealth, getModels, predictDraft } from './api/client'
import { AiAdvisor } from './components/AiAdvisor'
import { ChampionGrid } from './components/ChampionGrid'
import { ChampionsPage } from './components/ChampionsPage'
import { CommandPalette, type QuickAction } from './components/CommandPalette'
import { DraftHeader } from './components/DraftHeader'
import { DraftSummaryModal } from './components/DraftSummaryModal'
import { HistoryAndModelsPage } from './components/HistoryAndModelsPage'
import { TeamPanel } from './components/TeamPanel'
import { TopNav, type AppPage, type Theme } from './components/TopNav'
import { TRANSLATIONS, type Lang } from './i18n/translations'
import {
  DRAFT_SEQUENCE,
  type Champion,
  type DraftMode,
  type DraftState,
  type FearlessGameRecord,
  type ModelInfo,
  type PickSlot,
  type PredictionResponse,
  type RoleIndex,
  type SavedDraft,
  type SeriesFormat,
  type Side,
  type WinratePoint,
} from './types/draft'

const STORAGE_KEY = 'lol_draft_history_v1'
const LANG_KEY = 'lol_draft_lang_v1'
const THEME_KEY = 'lol_draft_theme_v2'
const AI_SPEED_OPTIONS = [1000, 1800, 3000] as const
const TURN_DURATION_SEC = 30

function loadInitialTheme(): Theme {
  try {
    const stored = localStorage.getItem(THEME_KEY)
    return stored === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

function createInitialDraft(): DraftState {
  return {
    step: 0,
    blueBans: Array(5).fill(null),
    redBans: Array(5).fill(null),
    bluePicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
    redPicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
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

function loadInitialLang(): Lang {
  try {
    const stored = localStorage.getItem(LANG_KEY)
    return stored === 'en' ? 'en' : 'fr'
  } catch {
    return 'fr'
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
  const [lang, setLang] = useState<Lang>(loadInitialLang)
  const t = TRANSLATIONS[lang]
  const [theme, setTheme] = useState<Theme>(loadInitialTheme)

  const [activePage, setActivePage] = useState<AppPage>('draft')

  const [champions, setChampions] = useState<Champion[]>([])
  const [ddragonVersion, setDdragonVersion] = useState('')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [device, setDevice] = useState('cpu')
  const [selectedModelId, setSelectedModelId] = useState<number>(2)
  const [compareMode, setCompareMode] = useState(false)
  const [mode, setMode] = useState<DraftMode>('solo')
  const [aiSimRunning, setAiSimRunning] = useState(true)
  const [aiDelayMs, setAiDelayMs] = useState<number>(1800)
  const [timerEnabled, setTimerEnabled] = useState(false)
  const [secondsLeft, setSecondsLeft] = useState(TURN_DURATION_SEC)
  const [skipBansQueued, setSkipBansQueued] = useState(false)

  // Fearless Draft Series state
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

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [comparePrediction, setComparePrediction] =
    useState<PredictionResponse | null>(null)
  const [isPredicting, setIsPredicting] = useState(false)
  const [bootError, setBootError] = useState<string | null>(null)
  const [predictError, setPredictError] = useState<string | null>(null)

  useEffect(() => {
    try {
      localStorage.setItem(LANG_KEY, lang)
    } catch {
      // ignore
    }
  }, [lang])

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
      localStorage.setItem(STORAGE_KEY, JSON.stringify(savedDrafts.slice(0, 30)))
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
    if (seriesFormat === 'bo1') return ids
    for (const g of fearlessHistory) {
      for (const id of g.bluePickIds) ids.add(id)
      for (const id of g.redPickIds) ids.add(id)
    }
    return ids
  }, [seriesFormat, fearlessHistory])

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

  const isAiTurn = useMemo(() => {
    if (!currentStep) return false
    if (mode === 'ai_vs_ai') return aiSimRunning
    if (mode === 'vs_ai_blue') return currentStep.side === 'red'
    if (mode === 'vs_ai_red') return currentStep.side === 'blue'
    return false
  }, [currentStep, mode, aiSimRunning])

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
    }

    let cancelled = false
    setIsPredicting(true)
    setPredictError(null)

    const otherModel = compareMode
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
    compareMode,
    models,
    blueRolesAvailable,
    redRolesAvailable,
    currentStep,
    fearlessLockedIds,
  ])

  const saveDraftSnapshot = useCallback(
    (targetDraft: DraftState, targetHistory: WinratePoint[], blueWr: number) => {
      const activeModel = models.find((m) => m.id === selectedModelId)
      const entry: SavedDraft = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        createdAt: new Date().toISOString(),
        modelLabel: activeModel?.label ?? `Model ${selectedModelId}`,
        blueWinrate: blueWr,
        draft: targetDraft,
        winrateHistory: targetHistory,
      }
      setSavedDrafts((prev) => [entry, ...prev])
    },
    [models, selectedModelId]
  )

  const commitChampion = useCallback(
    (champOverride?: Champion) => {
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
          const role = pickFirstAvailableRole(prediction?.top_roles, avail)
          nextDraft.bluePicks[currentStep.slotIndex] = { champion: champ, role }
        } else {
          const avail = computeAvailableRoles(draft.redPicks)
          const role = pickFirstAvailableRole(prediction?.top_roles, avail)
          nextDraft.redPicks[currentStep.slotIndex] = { champion: champ, role }
        }
      }

      setHistory((prev) => [...prev, { draft, winrateHistory }])
      setWinrateHistory(nextWinrateHistory)
      setDraft(nextDraft)
      setSelectedChampion(null)
      setHoveredChampion(null)

      if (nextStepIdx >= DRAFT_SEQUENCE.length) {
        saveDraftSnapshot(nextDraft, nextWinrateHistory, currentBlueWr)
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
      saveDraftSnapshot,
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

  // Automated AI turn execution
  useEffect(() => {
    if (activePage !== 'draft' || !currentStep || isPredicting || !prediction) return
    if (skipBansQueued) {
      if (draft.step < 6) {
        const timer = window.setTimeout(() => handleAutoPick(), 220)
        return () => window.clearTimeout(timer)
      }
      setSkipBansQueued(false)
    }
    if (!isAiTurn) return
    const delay = mode === 'ai_vs_ai' ? aiDelayMs : 850
    const timer = window.setTimeout(() => {
      handleAutoPick()
    }, delay)
    return () => window.clearTimeout(timer)
  }, [
    activePage,
    currentStep,
    isPredicting,
    prediction,
    skipBansQueued,
    draft.step,
    isAiTurn,
    mode,
    aiDelayMs,
    handleAutoPick,
  ])

  useEffect(() => {
    setSecondsLeft(TURN_DURATION_SEC)
  }, [draft.step, timerEnabled, mode])

  useEffect(() => {
    if (!timerEnabled || activePage !== 'draft' || !currentStep || isAiTurn) {
      return
    }
    const interval = window.setInterval(() => {
      setSecondsLeft((prev) => (prev > 0 ? prev - 1 : 0))
    }, 1000)
    return () => window.clearInterval(interval)
  }, [timerEnabled, activePage, currentStep, isAiTurn])

  useEffect(() => {
    if (
      !timerEnabled ||
      secondsLeft > 0 ||
      activePage !== 'draft' ||
      !currentStep ||
      isAiTurn
    ) {
      return
    }
    if (selectedChampion && !usedChampionIds.has(selectedChampion.id)) {
      commitChampion(selectedChampion)
      return
    }
    handleAutoPick()
  }, [
    timerEnabled,
    secondsLeft,
    activePage,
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
      if (mode === 'vs_ai_blue' || mode === 'vs_ai_red') {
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
  }, [mode])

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

  const handleNextFearlessGame = useCallback(() => {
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

  const handleChangeSeriesFormat = useCallback(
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

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((v) => !v)
        return
      }
      if (cmdOpen) return
      if (activePage !== 'draft') return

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
        document.activeElement?.tagName !== 'BUTTON'
      ) {
        e.preventDefault()
        commitChampion()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    cmdOpen,
    activePage,
    handleUndo,
    showSummary,
    selectedChampion,
    currentStep,
    isAiTurn,
    commitChampion,
  ])

  const winrateDelta = useMemo(() => {
    if (winrateHistory.length === 0 || !prediction) return null
    const prevWr = winrateHistory[winrateHistory.length - 1].blueWinrate
    return prediction.blue_winrate - prevWr
  }, [winrateHistory, prediction])

  const activeModel = models.find((m) => m.id === selectedModelId)
  const modelsReadyLabel = activeModel
    ? `${activeModel.label} · ${activeModel.weights_loaded ? t.trained : t.fallbackMode}`
    : t.loading

  const previewChampion = useMemo(() => {
    if (!currentStep || isAiTurn) return null
    const candidate = hoveredChampion ?? selectedChampion
    if (!candidate || usedChampionIds.has(candidate.id)) return null
    return candidate
  }, [currentStep, isAiTurn, hoveredChampion, selectedChampion, usedChampionIds])

  const quickActions: QuickAction[] = useMemo(
    () => [
      {
        id: 'auto-ai',
        label: t.autoAi,
        disabled: !currentStep || isAiTurn,
        onTrigger: () => {
          setActivePage('draft')
          handleAutoPick()
        },
      },
      {
        id: 'skip-bans',
        label: t.cmdSkipBans,
        disabled: draft.step >= 6,
        onTrigger: () => {
          setActivePage('draft')
          setSkipBansQueued(true)
        },
      },
      {
        id: 'ai-vs-ai',
        label: t.modeAiVsAi,
        onTrigger: () => {
          setActivePage('draft')
          setMode('ai_vs_ai')
          setAiSimRunning(true)
        },
      },
      {
        id: 'toggle-timer',
        label: t.cmdToggleTimer,
        onTrigger: () => {
          setActivePage('draft')
          setTimerEnabled((v) => !v)
        },
      },
      {
        id: 'switch-model',
        label: t.cmdSwitchModel,
        disabled: models.length < 2,
        onTrigger: () => {
          const other = models.find((m) => m.id !== selectedModelId)
          if (other) setSelectedModelId(other.id)
        },
      },
      {
        id: 'switch-lang',
        label: t.cmdSwitchLang,
        onTrigger: () => setLang((l) => (l === 'fr' ? 'en' : 'fr')),
      },
      {
        id: 'switch-theme',
        label: t.cmdSwitchTheme,
        onTrigger: () => setTheme((th) => (th === 'light' ? 'dark' : 'light')),
      },
      {
        id: 'nav-champions',
        label: t.navChampions,
        onTrigger: () => setActivePage('champions'),
      },
      {
        id: 'nav-history',
        label: t.navHistory,
        onTrigger: () => setActivePage('history'),
      },
      {
        id: 'reset',
        label: t.reset,
        onTrigger: () => {
          setActivePage('draft')
          handleReset()
        },
      },
    ],
    [t, currentStep, isAiTurn, draft.step, models, selectedModelId, handleAutoPick, handleReset]
  )

  if (bootError) {
    return (
      <div className="boot-error">
        <h2>{t.backendUnavailable}</h2>
        <p>{bootError}</p>
        <code>.venv/bin/uvicorn app.backend.app:fastapi_app --reload --port 8000</code>
      </div>
    )
  }

  return (
    <div
      className="app-shell"
      data-turn={currentStep ? currentStep.side : 'done'}
      data-phase={currentStep ? currentStep.phase : 'done'}
    >
      <TopNav
        activePage={activePage}
        onNavigate={setActivePage}
        lang={lang}
        onChangeLang={setLang}
        theme={theme}
        onToggleTheme={() => setTheme((th) => (th === 'light' ? 'dark' : 'light'))}
        t={t}
        championsCount={champions.length}
        savedDraftsCount={savedDrafts.length}
        modelsReadyLabel={modelsReadyLabel}
        onOpenCommands={() => setCmdOpen(true)}
      />

      {activePage === 'draft' && (
        <div className="draft-page-body">
          <DraftHeader
            draft={draft}
            currentStepIndex={draft.step}
            currentStep={currentStep}
            mode={mode}
            onModeChange={(nextMode) => {
              setMode(nextMode)
              if (nextMode === 'ai_vs_ai') setAiSimRunning(true)
            }}
            blueWinrate={prediction?.blue_winrate ?? null}
            redWinrate={prediction?.red_winrate ?? null}
            winrateDelta={winrateDelta}
            canUndo={history.length > 0}
            canAutoPick={Boolean(currentStep && prediction?.top_champions.length && !isAiTurn)}
            isPredicting={isPredicting}
            isAiTurn={isAiTurn}
            aiSimRunning={aiSimRunning}
            aiDelayMs={aiDelayMs}
            timerEnabled={timerEnabled}
            secondsLeft={secondsLeft}
            seriesFormat={seriesFormat}
            seriesGameNumber={fearlessHistory.length + 1}
            fearlessLockedCount={fearlessLockedIds.size}
            previewChampion={previewChampion}
            t={t}
            onChangeSeriesFormat={handleChangeSeriesFormat}
            onToggleAiSim={() => setAiSimRunning((v) => !v)}
            onCycleAiSpeed={() =>
              setAiDelayMs((cur) => {
                const idx = AI_SPEED_OPTIONS.indexOf(
                  cur as (typeof AI_SPEED_OPTIONS)[number]
                )
                return AI_SPEED_OPTIONS[(idx + 1) % AI_SPEED_OPTIONS.length]
              })
            }
            onToggleTimer={() => setTimerEnabled((v) => !v)}
            onUndo={handleUndo}
            onReset={handleReset}
            onAutoPick={handleAutoPick}
            onSaveDraft={() =>
              saveDraftSnapshot(draft, winrateHistory, prediction?.blue_winrate ?? 0.5)
            }
            onOpenSummary={() => setShowSummary(true)}
          />

          <main className="draft-workspace">
            <TeamPanel
              side="blue"
              bans={draft.blueBans}
              picks={draft.bluePicks}
              currentStep={currentStep}
              availableRoles={blueRolesAvailable}
              isHumanSide={mode !== 'vs_ai_red' && mode !== 'ai_vs_ai'}
              previewChampion={previewChampion}
              t={t}
              onRoleChange={(idx, role) => handleRoleChange('blue', idx, role)}
            />

            <ChampionGrid
              champions={champions}
              usedChampionIds={usedChampionIds}
              fearlessLockedIds={fearlessLockedIds}
              selectedChampion={selectedChampion}
              currentStep={currentStep}
              recommendations={prediction?.recommendations ?? []}
              isAiTurn={isAiTurn}
              t={t}
              onSelectChampion={setSelectedChampion}
              onHoverChampion={setHoveredChampion}
              onLockChampion={commitChampion}
            />

            <TeamPanel
              side="red"
              bans={draft.redBans}
              picks={draft.redPicks}
              currentStep={currentStep}
              availableRoles={redRolesAvailable}
              isHumanSide={mode !== 'vs_ai_blue' && mode !== 'ai_vs_ai'}
              previewChampion={previewChampion}
              t={t}
              onRoleChange={(idx, role) => handleRoleChange('red', idx, role)}
            />

            <AiAdvisor
              models={models}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
              compareMode={compareMode}
              onToggleCompare={() => setCompareMode((v) => !v)}
              prediction={prediction}
              comparePrediction={comparePrediction}
              isLoading={isPredicting}
              error={predictError}
              championsById={championsById}
              draft={draft}
              currentStep={currentStep}
              winrateHistory={winrateHistory}
              isAiTurn={isAiTurn}
              t={t}
              onApplyRecommendation={commitChampion}
            />
          </main>
        </div>
      )}

      {activePage === 'champions' && (
        <ChampionsPage
          champions={champions}
          ddragonVersion={ddragonVersion}
          t={t}
          onStartDraftWithBanOrPick={(champ) => {
            setSelectedChampion(champ)
            setActivePage('draft')
          }}
        />
      )}

      {activePage === 'history' && (
        <HistoryAndModelsPage
          savedDrafts={savedDrafts}
          models={models}
          device={device}
          lang={lang}
          t={t}
          onLoadDraft={(saved) => {
            setDraft(saved.draft)
            setWinrateHistory(saved.winrateHistory)
            setHistory([])
            setSelectedChampion(null)
            setActivePage('draft')
          }}
          onDeleteDraft={(id) =>
            setSavedDrafts((prev) => prev.filter((item) => item.id !== id))
          }
          onClearHistory={() => setSavedDrafts([])}
        />
      )}

      {showSummary && (
        <DraftSummaryModal
          draft={draft}
          prediction={prediction}
          winrateHistory={winrateHistory}
          seriesFormat={seriesFormat}
          seriesGameNumber={fearlessHistory.length + 1}
          t={t}
          onClose={() => setShowSummary(false)}
          onReset={handleReset}
          onNextFearlessGame={handleNextFearlessGame}
        />
      )}

      <CommandPalette
        isOpen={cmdOpen}
        champions={champions}
        usedChampionIds={usedChampionIds}
        currentStep={currentStep}
        isAiTurn={isAiTurn}
        actions={quickActions}
        t={t}
        onSelectChampion={(c) => {
          setActivePage('draft')
          commitChampion(c)
        }}
        onClose={() => setCmdOpen(false)}
      />
    </div>
  )
}

export default App
