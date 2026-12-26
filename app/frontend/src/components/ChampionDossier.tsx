import { AnimatePresence, motion } from 'motion/react'
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitCompare,
  Shield,
  Swords,
  Trophy,
  Users,
  X,
} from 'lucide-react'
import type { Lang, TranslationDict } from '../i18n/translations'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionInfo,
  type ChampionMetaEntry,
  type ChampionPairStat,
} from '../types/draft'
import {
  ROLES_LIST,
  formatDelta,
  formatStatNumber,
  isRangedChampion,
  tierClass,
  type NumericStatKey,
  type ScaledChampionStats,
} from '../utils/draftAnalytics'
import { RoleIcon } from './RoleIcon'

const LEVEL_PRESETS = [1, 6, 11, 16, 18] as const
export const LOW_SAMPLE_THRESHOLD = 50
export type InspectorTab = 'stats' | 'meta'

interface PairSectionProps {
  title: string
  icon: typeof Users
  pairs: ChampionPairStat[]
  toneCls: 'good-txt' | 'red-txt'
  championsById: Map<number, Champion>
  onInspectChampion: (id: number) => void
}

function PairSection({
  title,
  icon: Icon,
  pairs,
  toneCls,
  championsById,
  onInspectChampion,
}: PairSectionProps) {
  if (pairs.length === 0) return null
  return (
    <div className="ch-meta-card">
      <span className="ch-meta-card-title">
        <Icon size={12} /> {title}
      </span>
      <div className="ch-pairs-grid">
        {pairs.slice(0, 4).map((pair) => {
          const champ = championsById.get(pair.champion_id)
          if (!champ) return null
          return (
            <button
              key={pair.champion_id}
              type="button"
              className="ch-pair-btn"
              onClick={() => onInspectChampion(champ.id)}
            >
              <img src={champ.image_url} alt={champ.name} />
              <span className="ch-pair-copy">
                <span className="ch-pair-name">{champ.name}</span>
                <span className={`ch-pair-wr ${toneCls}`}>
                  {(pair.winrate * 100).toFixed(1)}% · {pair.games}g
                </span>
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

interface ChampionDossierProps {
  active: Champion
  activeScaled: ScaledChampionStats
  activeCombat: ChampionInfo
  activeMeta: ChampionMetaEntry | null
  compareChamp: Champion | null
  compareScaled: ScaledChampionStats | null
  compareCombat: ChampionInfo | null
  compareMeta: ChampionMetaEntry | null
  compareBaseId: number | null
  hasMeta: boolean
  isCompact: boolean
  canClose: boolean
  level: number
  inspectorTab: InspectorTab
  totalChampions: number
  statRanks: Map<NumericStatKey, Map<number, number>>
  statBounds: Map<NumericStatKey, { min: number; max: number }>
  championsById: Map<number, Champion>
  lang: Lang
  t: TranslationDict
  onClose: () => void
  onToggleCompare: (id: number) => void
  onClearCompare: () => void
  onChangeTab: (tab: InspectorTab) => void
  onChangeLevel: (lv: number) => void
  onInspectChampion: (id: number) => void
  onPreselectLive: (champ: Champion) => void
}

export function ChampionDossier({
  active,
  activeScaled,
  activeCombat,
  activeMeta,
  compareChamp,
  compareScaled,
  compareCombat,
  compareMeta,
  compareBaseId,
  hasMeta,
  isCompact,
  canClose,
  level,
  inspectorTab,
  totalChampions,
  statRanks,
  statBounds,
  championsById,
  lang,
  t,
  onClose,
  onToggleCompare,
  onClearCompare,
  onChangeTab,
  onChangeLevel,
  onInspectChampion,
  onPreselectLive,
}: ChampionDossierProps) {
  const lowSample = Boolean(activeMeta && activeMeta.games < LOW_SAMPLE_THRESHOLD)

  const getPercentile = (key: NumericStatKey, val: number): number => {
    const b = statBounds.get(key)
    if (!b) return 50
    return Math.min(100, Math.max(4, ((val - b.min) / (b.max - b.min)) * 100))
  }

  const statRows: {
    key: NumericStatKey
    label: string
    val: number
    cmp?: number
    growth: number
    suffix: string
    tone: string
    span2?: boolean
    icon?: boolean
  }[] = [
    {
      key: 'hp',
      label: t.statHp,
      val: activeScaled.hp,
      cmp: compareScaled?.hp,
      growth: activeScaled.hpPerLevel,
      suffix: '',
      tone: 'good',
      span2: true,
    },
    {
      key: 'ehpPhysical',
      label: t.ehpPhysicalLabel,
      val: activeScaled.ehpPhysical,
      cmp: compareScaled?.ehpPhysical,
      growth: 0,
      suffix: '',
      tone: 'red',
      icon: true,
    },
    {
      key: 'ehpMagical',
      label: t.ehpMagicalLabel,
      val: activeScaled.ehpMagical,
      cmp: compareScaled?.ehpMagical,
      growth: 0,
      suffix: '',
      tone: 'blue',
      icon: true,
    },
    {
      key: 'attackdamage',
      label: lang === 'fr' ? 'AD' : 'Attack Damage',
      val: activeScaled.attackdamage,
      cmp: compareScaled?.attackdamage,
      growth: active.stats?.attackdamageperlevel ?? 0,
      suffix: '',
      tone: 'red',
    },
    {
      key: 'attackspeed',
      label: t.statAs,
      val: activeScaled.attackspeed,
      cmp: compareScaled?.attackspeed,
      growth: activeScaled.attackspeedPerLevel,
      suffix: '%',
      tone: 'gold',
    },
    {
      key: 'armor',
      label: t.statArmor,
      val: activeScaled.armor,
      cmp: compareScaled?.armor,
      growth: activeScaled.armorPerLevel,
      suffix: '',
      tone: '',
    },
    {
      key: 'spellblock',
      label: t.statMr,
      val: activeScaled.spellblock,
      cmp: compareScaled?.spellblock,
      growth: activeScaled.spellblockPerLevel,
      suffix: '',
      tone: 'blue',
    },
    {
      key: 'hpregen',
      label: t.statHpRegen,
      val: activeScaled.hpregen,
      cmp: compareScaled?.hpregen,
      growth: activeScaled.hpregenPerLevel,
      suffix: '',
      tone: 'good',
    },
    {
      key: 'attackrange',
      label: t.statRange,
      val: activeScaled.attackrange,
      cmp: compareScaled?.attackrange,
      growth: 0,
      suffix: '',
      tone: '',
    },
    {
      key: 'movespeed',
      label: t.statMs,
      val: activeScaled.movespeed,
      cmp: compareScaled?.movespeed,
      growth: 0,
      suffix: '',
      tone: 'gold',
      span2: true,
    },
  ]

  const combatBars = [
    { key: 'attack', label: t.statAttack, val: activeCombat.attack, cmp: compareCombat?.attack, cls: 'ad' },
    { key: 'magic', label: t.statMagic, val: activeCombat.magic, cmp: compareCombat?.magic, cls: 'ap' },
    { key: 'defense', label: t.statDefense, val: activeCombat.defense, cmp: compareCombat?.defense, cls: 'def' },
    { key: 'difficulty', label: t.statDifficulty, val: activeCombat.difficulty, cmp: compareCombat?.difficulty, cls: 'diff' },
  ] as const

  return (
    <>
      <div className="ch-splash-wrap">
        <img src={active.splash_url} alt={active.name} className="ch-splash-img" />
        <div className="ch-splash-scrim" />

        <div className="ch-splash-top">
          <div className="ch-splash-badges">
            {activeMeta && (
              <span className={`ch-tier ${tierClass(activeMeta.tier)}`}>
                {activeMeta.tier}
              </span>
            )}
            {activeMeta && activeMeta.primary_role !== null && (
              <span className="ch-role-pill">
                <RoleIcon role={activeMeta.primary_role} size={11} />
                <span>{ROLE_LABELS[activeMeta.primary_role]}</span>
              </span>
            )}
          </div>

          {canClose && (
            <button
              type="button"
              className="ch-close-btn"
              onClick={onClose}
              aria-label={t.closeDrawer}
            >
              <X size={14} />
            </button>
          )}
        </div>

        <img src={active.image_url} alt={active.name} className="ch-dossier-avatar" />
      </div>

      <div className="ch-dossier-body">
        <div className="ch-dossier-head">
          <div style={{ minWidth: 0 }}>
            <div className="ch-dossier-id">
              {t.riotId} #{active.id} ·{' '}
              {isRangedChampion(active) ? t.rangedLabel : t.meleeLabel} (
              {Math.round(activeScaled.attackrange)})
            </div>
            <h2 className="ch-dossier-name">{active.name}</h2>
            <p className="ch-dossier-title">{active.title}</p>
          </div>

          <button
            type="button"
            className={`btn btn-sm ${compareBaseId === active.id ? 'btn-primary' : ''}`}
            onClick={() => onToggleCompare(active.id)}
          >
            <GitCompare size={13} />
            <span>
              {compareBaseId === active.id ? t.compareActiveBtn : t.comparePinBtn}
            </span>
          </button>
        </div>

        <div className="ch-tag-row">
          {active.tags.map((tg) => (
            <span key={tg} className="pill">
              {tg}
            </span>
          ))}
          <span className="pill">
            {active.partype && active.partype !== 'None' ? active.partype : t.noResource}
          </span>
        </div>

        {compareChamp && (
          <div className="ch-compare-banner">
            <div className="ch-compare-banner-info">
              <GitCompare size={13} className="gold-txt" />
              <span className="muted-txt">{t.comparingAgainst}</span>
              <img src={compareChamp.image_url} alt={compareChamp.name} />
              <strong>{compareChamp.name}</strong>
            </div>
            <button
              type="button"
              className="input-clear"
              onClick={onClearCompare}
              aria-label={t.compareClearBtn}
            >
              <X size={12} />
            </button>
          </div>
        )}

        <div className="seg-group ch-dossier-tabs" role="tablist">
          {(
            [
              { id: 'stats' as const, label: `${t.inspectorTabStats} (L${level})`, icon: BarChart3 },
              { id: 'meta' as const, label: t.inspectorTabMeta, icon: Trophy },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon
            const isAct = inspectorTab === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isAct}
                className={`seg-btn ${isAct ? 'active' : ''}`}
                onClick={() => onChangeTab(tab.id)}
              >
                {isAct && (
                  <motion.span
                    layoutId={isCompact ? 'ch-dossier-tab-mob' : 'ch-dossier-tab'}
                    className="seg-pill-bg"
                    transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                  />
                )}
                <Icon size={13} />
                <span>{tab.label}</span>
              </button>
            )
          })}
        </div>

        <AnimatePresence mode="wait">
          {inspectorTab === 'stats' ? (
            <motion.div
              key="stats-tab"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
              style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}
            >
              <div className="ch-level-box">
                <div className="ch-level-top">
                  <span className="ch-level-label">
                    {t.levelLabel} <strong>{level}</strong>
                  </span>
                  <div className="ch-level-presets">
                    {LEVEL_PRESETS.map((lv) => (
                      <button
                        key={lv}
                        type="button"
                        className={`ch-lv-btn ${level === lv ? 'active' : ''}`}
                        onClick={() => onChangeLevel(lv)}
                      >
                        {lv}
                      </button>
                    ))}
                  </div>
                </div>
                <input
                  type="range"
                  min={1}
                  max={18}
                  value={level}
                  onChange={(e) => onChangeLevel(Number(e.target.value))}
                  className="replay-slider"
                  aria-label={t.levelLabel}
                />
              </div>

              <div className="ch-identity-bars">
                {combatBars.map((row) => {
                  const diff = row.cmp !== undefined ? row.val - row.cmp : undefined
                  return (
                    <div key={row.key} className="ch-id-bar-row">
                      <div className="ch-id-bar-head">
                        <span>{row.label}</span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                          {diff !== undefined && diff !== 0 && (
                            <em className={`ch-delta ${diff > 0 ? 'pos' : 'neg'}`}>
                              {diff > 0 ? `+${diff}` : diff}
                            </em>
                          )}
                          <strong className="mono">{row.val}/10</strong>
                        </span>
                      </div>
                      <div className="ch-id-segments">
                        {Array.from({ length: 10 }, (_, idx) => (
                          <span
                            key={idx}
                            className={`ch-id-seg ${idx < row.val ? `on ${row.cls}` : ''}`}
                          />
                        ))}
                      </div>
                    </div>
                  )
                })}
              </div>

              <div className="ch-stat-list">
                {statRows.map((item) => {
                  const rank = statRanks.get(item.key)?.get(active.id)
                  const pct = getPercentile(item.key, item.val)
                  const diff = item.cmp !== undefined ? item.val - item.cmp : undefined
                  const minDelta =
                    item.key === 'attackspeed' ? 0.002 : item.key === 'hpregen' ? 0.1 : 0.5

                  return (
                    <div
                      key={item.key}
                      className={`ch-stat-tile ${item.span2 ? 'span-2' : ''}`}
                    >
                      <div className="ch-stat-top">
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                          {item.icon && <Shield size={11} />}
                          {item.label}
                        </span>
                        {rank && (
                          <span
                            className={`ch-stat-rank ${rank <= 15 ? 'elite' : ''}`}
                            title={`#${rank} / ${totalChampions}`}
                          >
                            #{rank}
                          </span>
                        )}
                      </div>

                      <div className="ch-stat-val-row">
                        <strong className="ch-stat-val">
                          {formatStatNumber(item.key, item.val)}
                        </strong>
                        {diff !== undefined && Math.abs(diff) >= minDelta && (
                          <em className={`ch-delta ${diff > 0 ? 'pos' : 'neg'}`}>
                            {formatDelta(item.key, diff)}
                          </em>
                        )}
                      </div>

                      {item.growth > 0 && (
                        <span className="ch-stat-growth">
                          +{item.growth}
                          {item.suffix}
                          {t.perLevelShort}
                        </span>
                      )}

                      <div className="ch-pct-track">
                        <div
                          className={`ch-pct-fill ${
                            item.tone || (rank && rank <= 15 ? 'gold' : '')
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>

              {active.blurb && <p className="ch-lore">{active.blurb}</p>}
            </motion.div>
          ) : (
            <motion.div
              key="meta-tab"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
              style={{ display: 'flex', flexDirection: 'column', gap: 'var(--sp-3)' }}
            >
              {!hasMeta || !activeMeta ? (
                <div className="empty-state" style={{ padding: 'var(--sp-6)' }}>
                  <p>{t.metaNoDataset}</p>
                </div>
              ) : (
                <>
                  <div
                    className={`ch-sample-box ${lowSample ? 'low' : ''}`}
                    title={lowSample ? t.accountLowSampleTip : undefined}
                  >
                    <div className="ch-sample-top">
                      <span className={`pill ${lowSample ? 'warn' : 'good'}`}>
                        {lowSample ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
                        <span>{lowSample ? t.accountLowSample : t.accountSampleOk}</span>
                      </span>
                      <span className="ch-mono-num">
                        {activeMeta.games.toLocaleString()} {t.metaGames}
                      </span>
                    </div>
                    {lowSample && <p className="ch-sample-note">{t.accountLowSampleTip}</p>}
                  </div>

                  <div className="ch-meta-kpis">
                    <div className="ch-meta-kpi">
                      <span className="pg-kpi-label">{t.metaWinrate}</span>
                      <div className="ch-stat-val-row">
                        <strong
                          className={`pg-kpi-value ${
                            activeMeta.winrate >= 0.515
                              ? 'good-txt'
                              : activeMeta.winrate <= 0.485
                                ? 'red-txt'
                                : ''
                          }`}
                        >
                          {(activeMeta.winrate * 100).toFixed(1)}%
                        </strong>
                        {compareMeta && (
                          <em
                            className={`ch-delta ${
                              activeMeta.winrate >= compareMeta.winrate ? 'pos' : 'neg'
                            }`}
                          >
                            {activeMeta.winrate >= compareMeta.winrate ? '+' : ''}
                            {((activeMeta.winrate - compareMeta.winrate) * 100).toFixed(1)}%
                          </em>
                        )}
                      </div>
                      <small>{activeMeta.wins.toLocaleString()} W</small>
                    </div>

                    <div className="ch-meta-kpi">
                      <span className="pg-kpi-label">{t.metaPresence}</span>
                      <strong className="pg-kpi-value">
                        {(activeMeta.presence * 100).toFixed(1)}%
                      </strong>
                      <small>Pick + Ban</small>
                    </div>

                    <div className="ch-meta-kpi">
                      <span className="pg-kpi-label">{t.metaPickrate}</span>
                      <strong className="pg-kpi-value blue-txt">
                        {(activeMeta.pickrate * 100).toFixed(1)}%
                      </strong>
                      <small>
                        {activeMeta.games.toLocaleString()} {t.metaGames}
                      </small>
                    </div>

                    <div className="ch-meta-kpi">
                      <span className="pg-kpi-label">{t.metaBanrate}</span>
                      <strong className="pg-kpi-value red-txt">
                        {(activeMeta.banrate * 100).toFixed(1)}%
                      </strong>
                      <small>{activeMeta.bans.toLocaleString()} bans</small>
                    </div>
                  </div>

                  {(activeMeta.blue_winrate !== null || activeMeta.red_winrate !== null) && (
                    <div className="ch-meta-card">
                      <span className="ch-meta-card-title">{t.metaSideSplit}</span>
                      <div className="ch-side-wr-grid">
                        <div className="ch-side-pill blue">
                          <span>Blue ({activeMeta.blue_games})</span>
                          <strong>
                            {activeMeta.blue_winrate !== null
                              ? `${(activeMeta.blue_winrate * 100).toFixed(1)}%`
                              : '—'}
                          </strong>
                        </div>
                        <div className="ch-side-pill red">
                          <span>Red ({activeMeta.red_games})</span>
                          <strong>
                            {activeMeta.red_winrate !== null
                              ? `${(activeMeta.red_winrate * 100).toFixed(1)}%`
                              : '—'}
                          </strong>
                        </div>
                      </div>
                      {activeMeta.blue_winrate !== null && activeMeta.red_winrate !== null && (
                        <div className="wr-bar-track" aria-hidden="true">
                          <div
                            className="wr-bar-blue"
                            style={{
                              width: `${Math.round(
                                (activeMeta.blue_winrate /
                                  Math.max(
                                    0.01,
                                    activeMeta.blue_winrate + activeMeta.red_winrate
                                  )) *
                                  100
                              )}%`,
                            }}
                          />
                          <span className="wr-bar-mid" />
                        </div>
                      )}
                    </div>
                  )}

                  <div className="ch-meta-card">
                    <span className="ch-meta-card-title">{t.metaRoleDist}</span>
                    <div className="ch-role-rows">
                      {ROLES_LIST.map((rIdx) => {
                        const share = activeMeta.role_distribution[rIdx] ?? 0
                        const isTop = activeMeta.primary_role === rIdx && share > 0
                        return (
                          <div key={rIdx} className={`ch-role-row ${isTop ? 'top' : ''}`}>
                            <span className="ch-role-lbl">
                              <RoleIcon role={rIdx} size={11} />
                              <span>{ROLE_LABELS[rIdx]}</span>
                            </span>
                            <div className="ch-role-track">
                              <div
                                className="ch-role-fill"
                                style={{ width: `${Math.round(share * 100)}%` }}
                              />
                            </div>
                            <span className="ch-role-pct">{(share * 100).toFixed(0)}%</span>
                          </div>
                        )
                      })}
                    </div>
                  </div>

                  <PairSection
                    title={t.metaBestAllies}
                    icon={Users}
                    pairs={activeMeta.synergies}
                    toneCls="good-txt"
                    championsById={championsById}
                    onInspectChampion={onInspectChampion}
                  />

                  <PairSection
                    title={t.metaToughestCounters}
                    icon={Swords}
                    pairs={activeMeta.counters}
                    toneCls="red-txt"
                    championsById={championsById}
                    onInspectChampion={onInspectChampion}
                  />
                </>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        <button
          type="button"
          className="btn btn-primary btn-lg"
          style={{ width: '100%' }}
          onClick={() => onPreselectLive(active)}
        >
          <Swords size={15} />
          <span>
            {lang === 'fr'
              ? 'Pré-sélectionner dans Draft Live'
              : 'Pre-select in Live Draft'}
          </span>
        </button>
      </div>
    </>
  )
}
