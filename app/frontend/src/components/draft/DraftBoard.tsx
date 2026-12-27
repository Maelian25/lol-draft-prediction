import { useEffect, useMemo, useState } from 'react'
import { useDraft } from '../../context/DraftContext'
import type { Side } from '../../types/draft'
import {
  analyzeTeamProfile,
  buildAiRankMap,
  extractRecommendations,
} from '../../utils/draftAnalytics'
import { AdvisorRail } from './AdvisorRail'
import { AnalysisDrawer } from './AnalysisDrawer'
import { ChampionPool } from './ChampionPool'
import { DraftTopBar } from './DraftTopBar'
import { TeamColumn } from './TeamColumn'

interface DraftBoardProps {
  variant: 'live' | 'arena'
}

export function DraftBoard({ variant }: DraftBoardProps) {
  const {
    lang,
    t,
    champions,
    championsById,
    championsMeta,
    models,
    selectedModelId,
    setSelectedModelId,
    compareMode,
    mode,
    aiSimRunning,
    setAiSimRunning,
    timerEnabled,
    secondsLeft,
    fearlessLockedIds,
    draft,
    currentStep,
    usedChampionIds,
    blueRolesAvailable,
    redRolesAvailable,
    activeRoleFilter,
    setActiveRoleFilter,
    isAiTurn,
    winrateDelta,
    canUndo,
    selectedChampion,
    setSelectedChampion,
    setHoveredChampion,
    previewChampion,
    prediction,
    comparePrediction,
    isPredicting,
    predictError,
    commitChampion,
    handleAutoPick,
    handleSkipBans,
    handleUndo,
    handleReset,
    handleRoleChange,
    saveDraftSnapshot,
    isCurrentDraftSaved,
    setShowSummary,
  } = useDraft()

  const [openRoleMenu, setOpenRoleMenu] = useState<{ side: Side; idx: number } | null>(null)
  const [timelineOpen, setTimelineOpen] = useState(true)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [blueCollapsed, setBlueCollapsed] = useState(false)
  const [redCollapsed, setRedCollapsed] = useState(false)

  useEffect(() => {
    if (!openRoleMenu) return
    const onPointerDown = (e: MouseEvent) => {
      if (!(e.target as HTMLElement).closest('.role-popover-anchor')) {
        setOpenRoleMenu(null)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenRoleMenu(null)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [openRoleMenu])

  const aiRankMap = useMemo(
    () => buildAiRankMap(prediction, usedChampionIds, 12),
    [prediction, usedChampionIds]
  )
  const top5Recommendations = useMemo(
    () => extractRecommendations(prediction, usedChampionIds, championsById, 5),
    [prediction, usedChampionIds, championsById]
  )
  const blueProfile = useMemo(
    () => analyzeTeamProfile(draft.bluePicks, t),
    [draft.bluePicks, t]
  )
  const redProfile = useMemo(
    () => analyzeTeamProfile(draft.redPicks, t),
    [draft.redPicks, t]
  )

  const activeAvailRoles =
    currentStep?.side === 'red' ? redRolesAvailable : blueRolesAvailable
  const activeModel = models.find((m) => m.id === selectedModelId)
  const otherModel = models.find((m) => m.id !== selectedModelId)
  const showCompare = variant === 'arena' && compareMode && !!comparePrediction && !!otherModel
  const showTimer = variant === 'arena' && timerEnabled && !!currentStep

  const teamIsAi = (side: Side) => {
    if (variant === 'live') return false
    if (mode === 'ai_vs_ai') return true
    if (mode === 'vs_ai_blue') return side === 'red'
    if (mode === 'vs_ai_red') return side === 'blue'
    return false
  }

  const renderTeamColumn = (side: Side) => {
    const isBlue = side === 'blue'
    return (
      <TeamColumn
        side={side}
        picks={isBlue ? draft.bluePicks : draft.redPicks}
        bans={isBlue ? draft.blueBans : draft.redBans}
        profile={isBlue ? blueProfile : redProfile}
        collapsed={isBlue ? blueCollapsed : redCollapsed}
        onToggleCollapsed={() =>
          isBlue ? setBlueCollapsed((v) => !v) : setRedCollapsed((v) => !v)
        }
        isAiControlled={teamIsAi(side)}
        currentStep={currentStep}
        previewChampion={previewChampion}
        openRoleMenu={openRoleMenu}
        setOpenRoleMenu={setOpenRoleMenu}
        championsMeta={championsMeta}
        onRoleChange={handleRoleChange}
        t={t}
      />
    )
  }

  return (
    <div className="draft-board">
      <DraftTopBar
        variant={variant}
        mode={mode}
        draft={draft}
        currentStep={currentStep}
        blueWinrate={prediction?.blue_winrate ?? 0.5}
        winrateDelta={winrateDelta}
        isPredicting={isPredicting}
        isAiTurn={isAiTurn}
        hasPrediction={Boolean(prediction)}
        canUndo={canUndo}
        aiSimRunning={aiSimRunning}
        showTimer={showTimer}
        secondsLeft={secondsLeft}
        timelineOpen={timelineOpen}
        drawerOpen={drawerOpen}
        t={t}
        onToggleAiSim={() => setAiSimRunning(!aiSimRunning)}
        onUndo={handleUndo}
        onAutoPick={handleAutoPick}
        onSaveSnapshot={() => saveDraftSnapshot()}
        isSaved={isCurrentDraftSaved}
        onOpenSummary={() => setShowSummary(true)}
        onToggleDrawer={() => setDrawerOpen((v) => !v)}
        onReset={handleReset}
        onToggleTimeline={() => setTimelineOpen((v) => !v)}
      />

      {predictError && <div className="draft-inline-error">{predictError}</div>}

      <div className="draft-grid">
        {renderTeamColumn('blue')}

        <ChampionPool
          lang={lang}
          t={t}
          champions={champions}
          championsMeta={championsMeta}
          currentStep={currentStep}
          isAiTurn={isAiTurn}
          usedChampionIds={usedChampionIds}
          fearlessLockedIds={fearlessLockedIds}
          activeAvailRoles={activeAvailRoles}
          predictedTopRole={prediction?.top_roles}
          aiRankMap={aiRankMap}
          activeRole={activeRoleFilter}
          onSelectActiveRole={setActiveRoleFilter}
          selectedChampion={selectedChampion}
          onSelectChampion={setSelectedChampion}
          onHoverChampion={setHoveredChampion}
          onCommitChampion={commitChampion}
        />

        {renderTeamColumn('red')}

        <AdvisorRail
          t={t}
          currentStep={currentStep}
          stepCount={draft.step}
          isAiTurn={isAiTurn}
          isPredicting={isPredicting}
          models={models}
          selectedModelId={selectedModelId}
          onSelectModel={setSelectedModelId}
          showCompare={showCompare}
          prediction={prediction}
          comparePrediction={comparePrediction}
          activeModel={activeModel}
          otherModel={otherModel}
          top5Recommendations={top5Recommendations}
          maxRecProb={top5Recommendations[0]?.prob || 1}
          usedChampionIds={usedChampionIds}
          championsById={championsById}
          championsMeta={championsMeta}
          onCommitChampion={commitChampion}
          onHoverChampion={setHoveredChampion}
          onSkipBans={handleSkipBans}
        />
      </div>

      <AnalysisDrawer isOpen={drawerOpen} onClose={() => setDrawerOpen(false)} />
    </div>
  )
}
