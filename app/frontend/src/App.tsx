import { AnimatePresence, MotionConfig, motion } from 'motion/react'
import { useEffect, useMemo } from 'react'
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
import { DraftProvider, useDraft } from './context/DraftContext'
import { AccountPage } from './pages/AccountPage'
import { ArenaPage } from './pages/ArenaPage'
import { ChampionsPage } from './pages/ChampionsPage'
import { DraftLivePage } from './pages/DraftLivePage'
import { ModelsPage } from './pages/ModelsPage'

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

  // Sync active surface with route so Live stays instant/manual and Arena enables modes/Fearless/clock
  useEffect(() => {
    if (location.pathname.startsWith('/arena')) {
      setActiveSurface('arena')
    } else {
      setActiveSurface('live')
    }
  }, [location.pathname, setActiveSurface])

  const isDraftRoute =
    location.pathname === '/' || location.pathname.startsWith('/arena')

  const quickActions: QuickAction[] = useMemo(
    () => [
      {
        id: 'go-live',
        label: t.navSimulator,
        onTrigger: () => navigate('/'),
      },
      {
        id: 'go-arena',
        label: t.navArena,
        onTrigger: () => navigate('/arena'),
      },
      {
        id: 'go-champions',
        label: t.navChampions,
        onTrigger: () => navigate('/champions'),
      },
      {
        id: 'go-models',
        label: t.navModels,
        onTrigger: () => navigate('/models'),
      },
      {
        id: 'go-account',
        label: t.navAccount,
        onTrigger: () => navigate('/account'),
      },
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
          const other = models.find((m) => m.id !== selectedModelId)
          if (other) setSelectedModelId(other.id)
        },
      },
      {
        id: 'switch-lang',
        label: t.cmdSwitchLang,
        onTrigger: () => setLang(lang === 'fr' ? 'en' : 'fr'),
      },
      {
        id: 'switch-theme',
        label: t.cmdSwitchTheme,
        onTrigger: toggleTheme,
      },
      {
        id: 'reset',
        label: t.reset,
        onTrigger: () => {
          handleReset()
        },
      },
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
            <Routes location={location}>
              <Route path="/" element={<DraftLivePage />} />
              <Route path="/arena" element={<ArenaPage />} />
              <Route path="/champions" element={<ChampionsPage />} />
              <Route path="/models" element={<ModelsPage />} />
              <Route path="/account" element={<AccountPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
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
              zIndex: 90,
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
        <DraftProvider>
          <AppRoutesShell />
        </DraftProvider>
      </BrowserRouter>
    </MotionConfig>
  )
}

export default App
