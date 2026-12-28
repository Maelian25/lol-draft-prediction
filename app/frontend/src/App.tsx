import { AnimatePresence, MotionConfig, motion } from 'motion/react'
import { Component, lazy, Suspense, useEffect, useMemo, type ErrorInfo, type ReactNode } from 'react'
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom'
import { CommandPalette, type QuickAction } from './components/CommandPalette'
import { DraftSummaryModal } from './components/DraftSummaryModal'
import { TopNav } from './components/TopNav'
import { AuthProvider } from './context/AuthContext'
import { DraftProvider, useDraft } from './context/DraftContext'

const AccountPage = lazy(() =>
  import('./pages/AccountPage').then((module) => ({ default: module.AccountPage }))
)
const ArenaPage = lazy(() =>
  import('./pages/ArenaPage').then((module) => ({ default: module.ArenaPage }))
)
const ChampionsPage = lazy(() =>
  import('./pages/ChampionsPage').then((module) => ({ default: module.ChampionsPage }))
)
const DraftLivePage = lazy(() =>
  import('./pages/DraftLivePage').then((module) => ({ default: module.DraftLivePage }))
)
const ModelsPage = lazy(() =>
  import('./pages/ModelsPage').then((module) => ({ default: module.ModelsPage }))
)

function RouteLoadingFallback({ label }: { label: string }) {
  return (
    <div className="route-loading" role="status" aria-live="polite">
      <span className="route-loading-spinner" aria-hidden="true" />
      <span className="visually-hidden">{label}</span>
    </div>
  )
}

class RouteErrorBoundary extends Component<
  { children: ReactNode; message: string; retryLabel: string },
  { hasError: boolean }
> {
  state = { hasError: false }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Failed to load route', error, info)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="route-error" role="alert">
          <p>{this.props.message}</p>
          <button className="btn btn-primary" type="button" onClick={() => window.location.reload()}>
            {this.props.retryLabel}
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

const pageVariants = {
  initial: { opacity: 0, y: 10 },
  animate: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.22, ease: [0.22, 1, 0.36, 1] as const },
  },
  exit: {
    opacity: 0,
    y: -6,
    transition: { duration: 0.14, ease: [0.4, 0, 1, 1] as const },
  },
}

function AppRoutesShell() {
  const location = useLocation()
  const navigate = useNavigate()
  const {
    t,
    lang,
    setLang,
    toggleTheme,
    champions,
    usedChampionIds,
    currentStep,
    isAiTurn,
    draft,
    models,
    selectedModelId,
    setSelectedModelId,
    prediction,
    winrateHistory,
    seriesFormat,
    fearlessHistory,
    timerEnabled,
    setTimerEnabled,
    setMode,
    handleAutoPick,
    handleSkipBans,
    handleReset,
    commitChampion,
    showSummary,
    setShowSummary,
    nextFearlessGame,
    cmdOpen,
    setCmdOpen,
    bootError,
    setActiveSurface,
    toastMessage,
  } = useDraft()

  useEffect(() => {
    setActiveSurface(location.pathname.startsWith('/arena') ? 'arena' : 'live')
    window.scrollTo({ top: 0 })
  }, [location.pathname, setActiveSurface])

  const isDraftRoute =
    location.pathname === '/' || location.pathname.startsWith('/arena')

  const quickActions: QuickAction[] = useMemo(
    () => [
      { id: 'go-live', label: t.navSimulator, onTrigger: () => navigate('/') },
      { id: 'go-arena', label: t.navArena, onTrigger: () => navigate('/arena') },
      { id: 'go-champions', label: t.navChampions, onTrigger: () => navigate('/champions') },
      { id: 'go-models', label: t.navModels, onTrigger: () => navigate('/models') },
      { id: 'go-account', label: t.navAccount, onTrigger: () => navigate('/account') },
      {
        id: 'auto-ai',
        label: t.autoAi,
        disabled: !currentStep || isAiTurn,
        onTrigger: () => {
          if (!isDraftRoute) navigate('/')
          handleAutoPick()
        },
      },
      {
        id: 'skip-bans',
        label: t.cmdSkipBans,
        disabled: draft.step >= 6,
        onTrigger: () => {
          if (!isDraftRoute) navigate('/')
          handleSkipBans()
        },
      },
      {
        id: 'ai-vs-ai',
        label: t.modeAiVsAi,
        onTrigger: () => {
          setMode('ai_vs_ai')
          navigate('/arena')
        },
      },
      {
        id: 'toggle-timer',
        label: t.cmdToggleTimer,
        onTrigger: () => {
          setTimerEnabled(!timerEnabled)
          navigate('/arena')
        },
      },
      {
        id: 'switch-model',
        label: t.cmdSwitchModel,
        disabled: models.length < 2,
        onTrigger: () => {
          const idx = models.findIndex((m) => m.id === selectedModelId)
          const next = models[(idx + 1) % models.length]
          if (next) setSelectedModelId(next.id)
        },
      },
      {
        id: 'switch-lang',
        label: t.cmdSwitchLang,
        onTrigger: () => setLang(lang === 'fr' ? 'en' : 'fr'),
      },
      { id: 'switch-theme', label: t.cmdSwitchTheme, onTrigger: toggleTheme },
      { id: 'reset', label: t.reset, onTrigger: handleReset },
    ],
    [
      t,
      navigate,
      currentStep,
      isAiTurn,
      isDraftRoute,
      handleAutoPick,
      draft.step,
      handleSkipBans,
      setMode,
      setTimerEnabled,
      timerEnabled,
      models,
      selectedModelId,
      setSelectedModelId,
      setLang,
      lang,
      toggleTheme,
      handleReset,
    ]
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
      className="app-root"
      data-turn={isDraftRoute && currentStep ? currentStep.side : 'idle'}
    >
      <TopNav />

      <main className="app-main">
        <AnimatePresence mode="wait">
          <motion.div
            key={location.pathname}
            variants={pageVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            style={{ display: 'flex', flexDirection: 'column', flex: 1 }}
          >
            <RouteErrorBoundary
              key={location.pathname}
              message={t.routeLoadError}
              retryLabel={t.routeRetry}
            >
              <Suspense fallback={<RouteLoadingFallback label={t.loading} />}>
                <Routes location={location}>
                  <Route path="/" element={<DraftLivePage />} />
                  <Route path="/arena" element={<ArenaPage />} />
                  <Route path="/champions" element={<ChampionsPage />} />
                  <Route path="/models" element={<ModelsPage />} />
                  <Route path="/account" element={<AccountPage />} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </Suspense>
            </RouteErrorBoundary>
          </motion.div>
        </AnimatePresence>
      </main>

      <AnimatePresence>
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
            onNextFearlessGame={nextFearlessGame}
          />
        )}
      </AnimatePresence>

      <CommandPalette
        isOpen={cmdOpen}
        champions={champions}
        usedChampionIds={usedChampionIds}
        currentStep={currentStep}
        isAiTurn={isAiTurn}
        actions={quickActions}
        t={t}
        onSelectChampion={(c) => {
          if (!isDraftRoute) navigate('/')
          commitChampion(c)
        }}
        onClose={() => setCmdOpen(false)}
      />

      <AnimatePresence>
        {toastMessage && (
          <motion.div
            initial={{ opacity: 0, y: 18, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 10, scale: 0.96 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            style={{
              position: 'fixed',
              bottom: 84,
              right: 20,
              zIndex: 120,
              padding: '10px 16px',
              borderRadius: '10px',
              background: 'var(--surface-3)',
              border: '1px solid var(--gold-border)',
              color: 'var(--ink)',
              fontSize: '0.84rem',
              fontWeight: 600,
              boxShadow: 'var(--shadow-md)',
            }}
            role="status"
          >
            {toastMessage}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <AuthProvider>
          <DraftProvider>
            <AppRoutesShell />
          </DraftProvider>
        </AuthProvider>
      </BrowserRouter>
    </MotionConfig>
  )
}

export default App
