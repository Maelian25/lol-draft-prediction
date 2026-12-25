import { AnimatePresence, motion } from 'motion/react'
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  BarChart3,
  CheckCircle2,
  GitCompare,
  RectangleVertical,
  Search,
  Shield,
  SlidersHorizontal,
  Swords,
  Table2,
  Trophy,
  Users,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { getChampionsMeta } from '../api/client'
import { RoleIcon } from '../components/RoleIcon'
import { useDraft } from '../context/DraftContext'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionMetaEntry,
  type ChampionsMetaResponse,
  type RoleIndex,
} from '../types/draft'
import {
  computeScaledStats,
  getChampionCombatInfo,
  isRangedChampion,
  type ScaledChampionStats,
} from '../utils/draftAnalytics'

const TAG_FILTERS = ['All', 'Fighter', 'Mage', 'Assassin', 'Marksman', 'Tank', 'Support']
const LEVEL_PRESETS = [1, 6, 11, 16, 18] as const
const ROLES_LIST: RoleIndex[] = [0, 1, 2, 3, 4]
const LOW_SAMPLE_THRESHOLD = 50

type GalleryView = 'portrait' | 'table'
type RangeFilter = 'all' | 'melee' | 'ranged'
type InspectorTab = 'stats' | 'meta'
type SortKey =
  | 'az'
  | 'presence'
  | 'winrate'
  | 'pickrate'
  | 'banrate'
  | 'hp'
  | 'ehpPhysical'
  | 'ehpMagical'
  | 'attackdamage'
  | 'attackspeed'
  | 'armor'
  | 'spellblock'
  | 'attackrange'
  | 'movespeed'

type NumericStatKey =
  | 'hp'
  | 'mp'
  | 'armor'
  | 'spellblock'
  | 'attackdamage'
  | 'attackspeed'
  | 'hpregen'
  | 'attackrange'
  | 'movespeed'
  | 'ehpPhysical'
  | 'ehpMagical'

function formatStatNumber(key: NumericStatKey, val: number): string {
  if (key === 'attackspeed') return val.toFixed(3)
  if (key === 'hpregen') return val.toFixed(1)
  if (key === 'armor' || key === 'spellblock' || key === 'attackdamage') {
    return val >= 100 ? Math.round(val).toString() : (Math.round(val * 10) / 10).toString()
  }
  return Math.round(val).toLocaleString()
}

function formatDelta(key: NumericStatKey, diff: number): string {
  const sign = diff > 0 ? '+' : ''
  if (key === 'attackspeed') return `${sign}${diff.toFixed(3)}`
  if (key === 'hpregen') return `${sign}${diff.toFixed(1)}`
  if (key === 'armor' || key === 'spellblock' || key === 'attackdamage') {
    return `${sign}${Math.round(diff * 10) / 10}`
  }
  return `${sign}${Math.round(diff)}`
}

function tierClass(tier: ChampionMetaEntry['tier']): string {
  return `tier-${tier.replace('+', 'plus').toLowerCase()}`
}

function useIsCompactViewport(): boolean {
  const [compact, setCompact] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth < 1080 : false
  )

  useEffect(() => {
    const onResize = () => setCompact(window.innerWidth < 1080)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  return compact
}

export function ChampionsPage() {
  const navigate = useNavigate()
  const { champions, championsById, ddragonVersion, t, lang, setSelectedChampion } =
    useDraft()
  const isCompact = useIsCompactViewport()

  const [search, setSearch] = useState('')
  const [tag, setTag] = useState('All')
  const [roleFilter, setRoleFilter] = useState<RoleIndex | 'all'>('all')
  const [rangeFilter, setRangeFilter] = useState<RangeFilter>('all')
  const [sortBy, setSortBy] = useState<SortKey>('presence')
  const [sortAsc, setSortAsc] = useState(false)
  const [viewMode, setViewMode] = useState<GalleryView>('portrait')
  const [region, setRegion] = useState<string>('ALL')
  const [metaRes, setMetaRes] = useState<ChampionsMetaResponse | null>(null)

  const [inspectedId, setInspectedId] = useState<number | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [compareBaseId, setCompareBaseId] = useState<number | null>(null)
  const [level, setLevel] = useState<number>(1)
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('stats')

  useEffect(() => {
    let cancelled = false
    getChampionsMeta(region)
      .then((res) => {
        if (cancelled) return
        setMetaRes(res)
        if (res.total_matches === 0 && sortBy === 'presence') {
          setSortBy('az')
          setSortAsc(true)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setMetaRes(null)
          if (sortBy === 'presence') {
            setSortBy('az')
            setSortAsc(true)
          }
        }
      })
    return () => {
      cancelled = true
    }
  }, [region])

  // Escape closes the mobile drawer
  useEffect(() => {
    if (!drawerOpen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawerOpen])

  const metaMap = metaRes?.champions ?? {}
  const hasMeta = Boolean(metaRes && metaRes.total_matches > 0)

  const rosterScaled = useMemo(() => {
    const byId = new Map<number, ScaledChampionStats>()
    for (const c of champions) {
      byId.set(c.id, computeScaledStats(c, level))
    }

    const keys: NumericStatKey[] = [
      'hp',
      'mp',
      'armor',
      'spellblock',
      'attackdamage',
      'attackspeed',
      'hpregen',
      'attackrange',
      'movespeed',
      'ehpPhysical',
      'ehpMagical',
    ]

    const bounds = new Map<NumericStatKey, { min: number; max: number }>()
    const ranks = new Map<NumericStatKey, Map<number, number>>()

    for (const k of keys) {
      const pool = champions
        .filter((c) => {
          if (k !== 'mp') return true
          const v = byId.get(c.id)?.mp ?? 0
          return v > 0 && v <= 2500
        })
        .map((c) => ({ id: c.id, val: byId.get(c.id)?.[k] ?? 0 }))
        .sort((a, b) => b.val - a.val)

      const minVal = pool.length > 0 ? pool[pool.length - 1].val : 0
      const maxVal = pool.length > 0 ? pool[0].val : 1
      bounds.set(k, { min: minVal, max: Math.max(minVal + 0.0001, maxVal) })

      const rMap = new Map<number, number>()
      pool.forEach((entry, idx) => {
        if (idx > 0 && Math.abs(entry.val - pool[idx - 1].val) < 1e-6) {
          rMap.set(entry.id, rMap.get(pool[idx - 1].id) ?? idx + 1)
        } else {
          rMap.set(entry.id, idx + 1)
        }
      })
      ranks.set(k, rMap)
    }

    return { byId, bounds, ranks }
  }, [champions, level])

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    const base = champions.filter((c) => {
      const okName =
        !q || c.name.toLowerCase().includes(q) || c.title.toLowerCase().includes(q)
      if (!okName) return false
      if (tag !== 'All' && !c.tags.includes(tag)) return false
      if (rangeFilter === 'ranged' && !isRangedChampion(c)) return false
      if (rangeFilter === 'melee' && isRangedChampion(c)) return false

      if (roleFilter !== 'all') {
        const m = metaMap[String(c.id)]
        if (!m) return false
        const roleShare = m.role_distribution[roleFilter] ?? 0
        if (m.primary_role !== roleFilter && roleShare < 0.12) return false
      }
      return true
    })

    const dir = sortAsc ? 1 : -1

    return [...base].sort((a, b) => {
      if (sortBy === 'az') {
        return sortAsc
          ? a.name.localeCompare(b.name)
          : b.name.localeCompare(a.name)
      }

      if (
        sortBy === 'presence' ||
        sortBy === 'winrate' ||
        sortBy === 'pickrate' ||
        sortBy === 'banrate'
      ) {
        const ma = metaMap[String(a.id)]
        const mb = metaMap[String(b.id)]
        const va =
          sortBy === 'winrate' && (ma?.games ?? 0) < 10 ? -1 : (ma?.[sortBy] ?? -1)
        const vb =
          sortBy === 'winrate' && (mb?.games ?? 0) < 10 ? -1 : (mb?.[sortBy] ?? -1)
        if (va !== vb) return (va - vb) * dir
        return a.name.localeCompare(b.name)
      }

      const sa = rosterScaled.byId.get(a.id)
      const sb = rosterScaled.byId.get(b.id)
      const va = sa ? sa[sortBy] : 0
      const vb = sb ? sb[sortBy] : 0
      if (va !== vb) return (va - vb) * dir
      return a.name.localeCompare(b.name)
    })
  }, [champions, search, tag, rangeFilter, roleFilter, sortBy, sortAsc, metaMap, rosterScaled])

  const active =
    (inspectedId !== null ? championsById.get(inspectedId) : null) ??
    filtered[0] ??
    champions[0] ??
    null

  const compareChamp =
    compareBaseId !== null && active && compareBaseId !== active.id
      ? (championsById.get(compareBaseId) ?? null)
      : null

  const activeCombat = active ? getChampionCombatInfo(active) : null
  const compareCombat = compareChamp ? getChampionCombatInfo(compareChamp) : null
  const activeScaled = active ? (rosterScaled.byId.get(active.id) ?? null) : null
  const compareScaled = compareChamp
    ? (rosterScaled.byId.get(compareChamp.id) ?? null)
    : null
  const activeMeta = active ? (metaMap[String(active.id)] ?? null) : null
  const compareMeta = compareChamp ? (metaMap[String(compareChamp.id)] ?? null) : null

  const regionsList = useMemo(() => {
    const avail = metaRes?.available_regions ?? []
    return avail.length > 0 ? ['ALL', ...avail] : []
  }, [metaRes])

  const getPercentile = (key: NumericStatKey, val: number): number => {
    const b = rosterScaled.bounds.get(key)
    if (!b) return 50
    return Math.min(100, Math.max(4, ((val - b.min) / (b.max - b.min)) * 100))
  }

  const selectChampion = (champ: Champion) => {
    setInspectedId(champ.id)
    if (isCompact) setDrawerOpen(true)
  }

  const handleSortHeader = (key: SortKey) => {
    if (sortBy === key) {
      setSortAsc((v) => !v)
    } else {
      setSortBy(key)
      setSortAsc(key === 'az')
    }
  }

  const renderSortIcon = (key: SortKey) => {
    if (sortBy !== key) return null
    return sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} />
  }

  const handlePreselectLive = (champ: Champion) => {
    setSelectedChampion(champ)
    setDrawerOpen(false)
    navigate('/')
  }

  const renderDossierContent = () => {
    if (!active || !activeScaled || !activeCombat) return null
    const lowSample = Boolean(activeMeta && activeMeta.games < LOW_SAMPLE_THRESHOLD)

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

            {(isCompact || inspectedId !== null) && (
              <button
                type="button"
                className="ch-close-btn"
                onClick={() => {
                  if (isCompact) setDrawerOpen(false)
                  else setInspectedId(null)
                }}
                aria-label={t.closeDrawer}
              >
                <X size={14} />
              </button>
            )}
          </div>

          <img
            src={active.image_url}
            alt={active.name}
            className="ch-dossier-avatar"
          />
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
              className={`btn btn-sm ${
                compareBaseId === active.id ? 'btn-primary' : ''
              }`}
              onClick={() =>
                setCompareBaseId((cur) => (cur === active.id ? null : active.id))
              }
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
              {active.partype && active.partype !== 'None'
                ? active.partype
                : t.noResource}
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
                onClick={() => setCompareBaseId(null)}
                aria-label={t.compareClearBtn}
              >
                <X size={12} />
              </button>
            </div>
          )}

          {/* Dossier Tab Switcher with layoutId pill */}
          <div className="seg-group ch-dossier-tabs" role="tablist">
            {(
              [
                {
                  id: 'stats' as const,
                  label: `${t.inspectorTabStats} (L${level})`,
                  icon: BarChart3,
                },
                {
                  id: 'meta' as const,
                  label: t.inspectorTabMeta,
                  icon: Trophy,
                },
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
                  onClick={() => setInspectorTab(tab.id)}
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
                          onClick={() => setLevel(lv)}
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
                    onChange={(e) => setLevel(Number(e.target.value))}
                    className="replay-slider"
                    aria-label={t.levelLabel}
                  />
                </div>

                {/* Combat profile 1..10 */}
                <div className="ch-identity-bars">
                  {(
                    [
                      {
                        key: 'attack',
                        label: t.statAttack,
                        val: activeCombat.attack,
                        cmp: compareCombat?.attack,
                        cls: 'ad',
                      },
                      {
                        key: 'magic',
                        label: t.statMagic,
                        val: activeCombat.magic,
                        cmp: compareCombat?.magic,
                        cls: 'ap',
                      },
                      {
                        key: 'defense',
                        label: t.statDefense,
                        val: activeCombat.defense,
                        cmp: compareCombat?.defense,
                        cls: 'def',
                      },
                      {
                        key: 'difficulty',
                        label: t.statDifficulty,
                        val: activeCombat.difficulty,
                        cmp: compareCombat?.difficulty,
                        cls: 'diff',
                      },
                    ] as const
                  ).map((row) => {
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

                {/* Percentile stat tiles */}
                <div className="ch-stat-list">
                  {(
                    [
                      {
                        key: 'hp' as const,
                        label: t.statHp,
                        val: activeScaled.hp,
                        cmp: compareScaled?.hp,
                        growth: activeScaled.hpPerLevel,
                        suffix: '',
                        tone: 'good',
                        span2: true,
                      },
                      {
                        key: 'ehpPhysical' as const,
                        label: t.ehpPhysicalLabel,
                        val: activeScaled.ehpPhysical,
                        cmp: compareScaled?.ehpPhysical,
                        growth: 0,
                        suffix: '',
                        tone: 'red',
                        icon: true,
                      },
                      {
                        key: 'ehpMagical' as const,
                        label: t.ehpMagicalLabel,
                        val: activeScaled.ehpMagical,
                        cmp: compareScaled?.ehpMagical,
                        growth: 0,
                        suffix: '',
                        tone: 'blue',
                        icon: true,
                      },
                      {
                        key: 'attackdamage' as const,
                        label: lang === 'fr' ? 'AD' : 'Attack Damage',
                        val: activeScaled.attackdamage,
                        cmp: compareScaled?.attackdamage,
                        growth: active.stats?.attackdamageperlevel ?? 0,
                        suffix: '',
                        tone: 'red',
                      },
                      {
                        key: 'attackspeed' as const,
                        label: t.statAs,
                        val: activeScaled.attackspeed,
                        cmp: compareScaled?.attackspeed,
                        growth: activeScaled.attackspeedPerLevel,
                        suffix: '%',
                        tone: 'gold',
                      },
                      {
                        key: 'armor' as const,
                        label: t.statArmor,
                        val: activeScaled.armor,
                        cmp: compareScaled?.armor,
                        growth: activeScaled.armorPerLevel,
                        suffix: '',
                        tone: '',
                      },
                      {
                        key: 'spellblock' as const,
                        label: t.statMr,
                        val: activeScaled.spellblock,
                        cmp: compareScaled?.spellblock,
                        growth: activeScaled.spellblockPerLevel,
                        suffix: '',
                        tone: 'blue',
                      },
                      {
                        key: 'hpregen' as const,
                        label: t.statHpRegen,
                        val: activeScaled.hpregen,
                        cmp: compareScaled?.hpregen,
                        growth: activeScaled.hpregenPerLevel,
                        suffix: '',
                        tone: 'good',
                      },
                      {
                        key: 'attackrange' as const,
                        label: t.statRange,
                        val: activeScaled.attackrange,
                        cmp: compareScaled?.attackrange,
                        growth: 0,
                        suffix: '',
                        tone: '',
                      },
                      {
                        key: 'movespeed' as const,
                        label: t.statMs,
                        val: activeScaled.movespeed,
                        cmp: compareScaled?.movespeed,
                        growth: 0,
                        suffix: '',
                        tone: 'gold',
                        span2: true,
                      },
                    ] as const
                  ).map((item) => {
                    const rank = rosterScaled.ranks.get(item.key)?.get(active.id)
                    const pct = getPercentile(item.key, item.val)
                    const diff = item.cmp !== undefined ? item.val - item.cmp : undefined
                    const minDelta =
                      item.key === 'attackspeed'
                        ? 0.002
                        : item.key === 'hpregen'
                          ? 0.1
                          : 0.5

                    return (
                      <div
                        key={item.key}
                        className={`ch-stat-tile ${'span2' in item && item.span2 ? 'span-2' : ''}`}
                      >
                        <div className="ch-stat-top">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                            {'icon' in item && item.icon && <Shield size={11} />}
                            {item.label}
                          </span>
                          {rank && (
                            <span
                              className={`ch-stat-rank ${rank <= 15 ? 'elite' : ''}`}
                              title={`#${rank} / ${champions.length}`}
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
                    {/* Sample Size Confidence Badge */}
                    <div
                      className={`ch-sample-box ${lowSample ? 'low' : ''}`}
                      title={lowSample ? t.accountLowSampleTip : undefined}
                    >
                      <div className="ch-sample-top">
                        <span className={`pill ${lowSample ? 'warn' : 'good'}`}>
                          {lowSample ? (
                            <AlertTriangle size={12} />
                          ) : (
                            <CheckCircle2 size={12} />
                          )}
                          <span>
                            {lowSample ? t.accountLowSample : t.accountSampleOk}
                          </span>
                        </span>
                        <span className="ch-mono-num">
                          {activeMeta.games.toLocaleString()} {t.metaGames}
                        </span>
                      </div>
                      {lowSample && (
                        <p className="ch-sample-note">{t.accountLowSampleTip}</p>
                      )}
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

                    {/* Blue vs Red WR bar */}
                    {(activeMeta.blue_winrate !== null ||
                      activeMeta.red_winrate !== null) && (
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
                        {activeMeta.blue_winrate !== null &&
                          activeMeta.red_winrate !== null && (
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

                    {/* Role distribution */}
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
                              <span className="ch-role-pct">
                                {(share * 100).toFixed(0)}%
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    </div>

                    {/* Top 4 Synergies */}
                    {activeMeta.synergies.length > 0 && (
                      <div className="ch-meta-card">
                        <span className="ch-meta-card-title">
                          <Users size={12} /> {t.metaBestAllies}
                        </span>
                        <div className="ch-pairs-grid">
                          {activeMeta.synergies.slice(0, 4).map((syn) => {
                            const ally = championsById.get(syn.champion_id)
                            if (!ally) return null
                            return (
                              <button
                                key={syn.champion_id}
                                type="button"
                                className="ch-pair-btn"
                                onClick={() => setInspectedId(ally.id)}
                              >
                                <img src={ally.image_url} alt={ally.name} />
                                <span className="ch-pair-copy">
                                  <span className="ch-pair-name">{ally.name}</span>
                                  <span className="ch-pair-wr good-txt">
                                    {(syn.winrate * 100).toFixed(1)}% · {syn.games}g
                                  </span>
                                </span>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    )}

                    {/* Top 4 Counters */}
                    {activeMeta.counters.length > 0 && (
                      <div className="ch-meta-card">
                        <span className="ch-meta-card-title">
                          <Swords size={12} /> {t.metaToughestCounters}
                        </span>
                        <div className="ch-pairs-grid">
                          {activeMeta.counters.slice(0, 4).map((cnt) => {
                            const enemy = championsById.get(cnt.champion_id)
                            if (!enemy) return null
                            return (
                              <button
                                key={cnt.champion_id}
                                type="button"
                                className="ch-pair-btn"
                                onClick={() => setInspectedId(enemy.id)}
                              >
                                <img src={enemy.image_url} alt={enemy.name} />
                                <span className="ch-pair-copy">
                                  <span className="ch-pair-name">{enemy.name}</span>
                                  <span className="ch-pair-wr red-txt">
                                    {(cnt.winrate * 100).toFixed(1)}% · {cnt.games}g
                                  </span>
                                </span>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          <button
            type="button"
            className="btn btn-primary btn-lg"
            style={{ width: '100%' }}
            onClick={() => handlePreselectLive(active)}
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

  return (
    <div className="page-frame">
      <header className="page-header">
        <div>
          <h1 className="page-title">{t.championsTitle}</h1>
          <div className="pg-meta-row">
            <span>
              {champions.length} {t.championsSynced}
            </span>
            <span className="pg-meta-sep">·</span>
            <span className="mono" style={{ fontSize: '0.78rem' }}>
              DDragon {ddragonVersion || 'latest'}
            </span>
            {hasMeta && metaRes && (
              <>
                <span className="pg-meta-sep">·</span>
                <strong className="gold-txt">
                  {metaRes.total_matches.toLocaleString()} {t.challengerMatchesSynced}
                </strong>
              </>
            )}
          </div>
        </div>

        <div className="pg-header-controls">
          {regionsList.length > 1 && (
            <div className="seg-group" role="group" aria-label="Region">
              {regionsList.map((reg) => {
                const isAct = region === reg
                return (
                  <button
                    key={reg}
                    type="button"
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => setRegion(reg)}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ch-region-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{reg === 'ALL' ? t.regionGlobal : reg}</span>
                  </button>
                )
              })}
            </div>
          )}

          <div className="seg-group" role="group" aria-label="View">
            {(
              [
                { id: 'portrait' as const, label: t.viewPortraits, icon: RectangleVertical },
                { id: 'table' as const, label: t.viewTable, icon: Table2 },
              ] as const
            ).map((opt) => {
              const Icon = opt.icon
              const isAct = viewMode === opt.id
              return (
                <button
                  key={opt.id}
                  type="button"
                  className={`seg-btn ${isAct ? 'active' : ''}`}
                  onClick={() => setViewMode(opt.id)}
                >
                  {isAct && (
                    <motion.span
                      layoutId="ch-view-pill"
                      className="seg-pill-bg"
                      transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                    />
                  )}
                  <Icon size={13} />
                  <span>{opt.label}</span>
                </button>
              )
            })}
          </div>
        </div>
      </header>

      <div className="ch-layout">
        <div className="ch-directory">
          {/* Filter strip */}
          <div className="ch-filters-bar">
            <div className="ch-filters-top">
              <div className="input-wrap ch-search">
                <Search size={15} />
                <input
                  type="text"
                  placeholder={t.nameOrTitle}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                {search && (
                  <button
                    type="button"
                    className="input-clear"
                    onClick={() => setSearch('')}
                    aria-label="Clear search"
                  >
                    <X size={12} />
                  </button>
                )}
              </div>

              {hasMeta && (
                <div className="seg-group" role="group" aria-label="Role">
                  <button
                    type="button"
                    className={`seg-btn ${roleFilter === 'all' ? 'active' : ''}`}
                    onClick={() => setRoleFilter('all')}
                  >
                    {roleFilter === 'all' && (
                      <motion.span
                        layoutId="ch-role-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{t.tagAll}</span>
                  </button>
                  {ROLES_LIST.map((r) => {
                    const isAct = roleFilter === r
                    return (
                      <button
                        key={r}
                        type="button"
                        className={`seg-btn ${isAct ? 'active' : ''}`}
                        onClick={() => setRoleFilter((cur) => (cur === r ? 'all' : r))}
                        title={ROLE_LABELS[r]}
                        aria-label={ROLE_LABELS[r]}
                        style={{ padding: '0 9px' }}
                      >
                        {isAct && (
                          <motion.span
                            layoutId="ch-role-pill"
                            className="seg-pill-bg"
                            transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                          />
                        )}
                        <RoleIcon role={r} size={13} />
                      </button>
                    )
                  })}
                </div>
              )}

              <div className="seg-group" role="group" aria-label="Range">
                {(
                  [
                    { id: 'all' as const, label: t.rangeAll },
                    { id: 'melee' as const, label: t.meleeLabel },
                    { id: 'ranged' as const, label: t.rangedLabel },
                  ] as const
                ).map((rf) => {
                  const isAct = rangeFilter === rf.id
                  return (
                    <button
                      key={rf.id}
                      type="button"
                      className={`seg-btn ${isAct ? 'active' : ''}`}
                      onClick={() => setRangeFilter(rf.id)}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ch-range-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span>{rf.label}</span>
                    </button>
                  )
                })}
              </div>

              <div className="ch-sort-wrap">
                <SlidersHorizontal size={14} />
                <select
                  className="select-clean"
                  value={sortBy}
                  onChange={(e) => {
                    const next = e.target.value as SortKey
                    setSortBy(next)
                    setSortAsc(next === 'az')
                  }}
                  aria-label="Sort champions"
                >
                  <option value="az">{t.sortAzLabel}</option>
                  {hasMeta && (
                    <>
                      <option value="presence">{t.sortPresence}</option>
                      <option value="winrate">{t.sortWinrate}</option>
                      <option value="pickrate">{t.sortPickrate}</option>
                      <option value="banrate">{t.sortBanrate}</option>
                    </>
                  )}
                  <option value="hp">{t.sortHp}</option>
                  <option value="ehpPhysical">{t.sortEhpAd}</option>
                  <option value="ehpMagical">{t.sortEhpAp}</option>
                  <option value="attackdamage">{t.sortAd}</option>
                  <option value="attackspeed">{t.sortAs}</option>
                  <option value="armor">{t.sortArmor}</option>
                  <option value="spellblock">{t.sortMr}</option>
                  <option value="attackrange">{t.sortRange}</option>
                  <option value="movespeed">{t.sortMs}</option>
                </select>
              </div>
            </div>

            <div className="ch-filters-bottom">
              <div className="ch-tag-row">
                {TAG_FILTERS.map((tagKey) => (
                  <button
                    key={tagKey}
                    type="button"
                    className={`ch-tag-pill ${tag === tagKey ? 'active' : ''}`}
                    onClick={() => setTag(tagKey)}
                  >
                    {tagKey === 'All' ? t.tagAll : tagKey}
                  </button>
                ))}
              </div>
              <span className="ch-count-note">
                {filtered.length} / {champions.length}
              </span>
            </div>
          </div>

          {/* Empty filtered state */}
          {filtered.length === 0 ? (
            <div className="panel empty-state">
              <h3>
                {t.noChampFound} “{search || tag}”
              </h3>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setSearch('')
                  setTag('All')
                  setRoleFilter('all')
                  setRangeFilter('all')
                }}
              >
                {t.reset}
              </button>
            </div>
          ) : viewMode === 'portrait' ? (
            <div className="ch-portrait-grid">
              {filtered.map((champ) => {
                const m = metaMap[String(champ.id)]
                const cInfo = getChampionCombatInfo(champ)
                const dmgSkew =
                  cInfo.magic > cInfo.attack + 1
                    ? 'ap'
                    : cInfo.attack > cInfo.magic + 1
                      ? 'ad'
                      : 'hyb'
                const isAct = active?.id === champ.id && !isCompact
                const isCmp = compareBaseId === champ.id
                const isLow = Boolean(m && m.games > 0 && m.games < LOW_SAMPLE_THRESHOLD)

                return (
                  <button
                    key={champ.id}
                    type="button"
                    className={`ch-portrait-card ${isAct ? 'active' : ''} ${
                      isCmp ? 'compared' : ''
                    }`}
                    onClick={() => selectChampion(champ)}
                  >
                    <img src={champ.loading_url} alt={champ.name} loading="lazy" />
                    <div className="ch-portrait-scrim" />

                    <div className="ch-portrait-top">
                      {m && m.primary_role !== null ? (
                        <span className="ch-role-chip">
                          <RoleIcon role={m.primary_role} size={11} />
                        </span>
                      ) : (
                        <span />
                      )}

                      <div className="ch-portrait-badges">
                        {isLow && (
                          <span
                            className="ch-low-dot"
                            title={t.accountLowSampleTip}
                            aria-label={t.accountLowSample}
                          >
                            <AlertTriangle size={10} />
                          </span>
                        )}
                        {m && (
                          <span className={`ch-tier ${tierClass(m.tier)}`}>
                            {m.tier}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="ch-portrait-bottom">
                      <div className="ch-portrait-name-row">
                        <span className="ch-portrait-name">{champ.name}</span>
                        <span className={`ch-dmg-chip ${dmgSkew}`}>
                          {dmgSkew.toUpperCase()}
                        </span>
                      </div>
                      <span className="ch-portrait-sub">
                        {m && m.games > 0
                          ? `${(m.winrate * 100).toFixed(1)}% WR · ${(m.presence * 100).toFixed(0)}% P/B`
                          : champ.tags.join(' · ')}
                      </span>
                    </div>
                  </button>
                )
              })}
            </div>
          ) : (
            <div className="ch-table-wrap">
              <table className="ch-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th
                      className={`sortable ${sortBy === 'az' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('az')}
                    >
                      <span className="ch-th-inner">
                        {t.tableColChamp} {renderSortIcon('az')}
                      </span>
                    </th>
                    {hasMeta && (
                      <>
                        <th>{t.tableColRole}</th>
                        <th>{t.tableColTier}</th>
                        <th
                          className={`sortable ${sortBy === 'winrate' ? 'sorted' : ''}`}
                          onClick={() => handleSortHeader('winrate')}
                        >
                          <span className="ch-th-inner">
                            WR {renderSortIcon('winrate')}
                          </span>
                        </th>
                        <th
                          className={`sortable ${sortBy === 'pickrate' ? 'sorted' : ''}`}
                          onClick={() => handleSortHeader('pickrate')}
                        >
                          <span className="ch-th-inner">
                            Pick {renderSortIcon('pickrate')}
                          </span>
                        </th>
                        <th
                          className={`sortable ${sortBy === 'banrate' ? 'sorted' : ''}`}
                          onClick={() => handleSortHeader('banrate')}
                        >
                          <span className="ch-th-inner">
                            Ban {renderSortIcon('banrate')}
                          </span>
                        </th>
                        <th
                          className={`sortable ${sortBy === 'presence' ? 'sorted' : ''}`}
                          onClick={() => handleSortHeader('presence')}
                        >
                          <span className="ch-th-inner">
                            {t.metaPresence} {renderSortIcon('presence')}
                          </span>
                        </th>
                      </>
                    )}
                    <th
                      className={`sortable ${sortBy === 'hp' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('hp')}
                    >
                      <span className="ch-th-inner">
                        HP (L{level}) {renderSortIcon('hp')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'ehpPhysical' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('ehpPhysical')}
                    >
                      <span className="ch-th-inner">
                        EHP AD {renderSortIcon('ehpPhysical')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'attackdamage' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('attackdamage')}
                    >
                      <span className="ch-th-inner">
                        AD {renderSortIcon('attackdamage')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'armor' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('armor')}
                    >
                      <span className="ch-th-inner">
                        ARM {renderSortIcon('armor')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'spellblock' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('spellblock')}
                    >
                      <span className="ch-th-inner">
                        MR {renderSortIcon('spellblock')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'attackrange' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('attackrange')}
                    >
                      <span className="ch-th-inner">
                        RNG {renderSortIcon('attackrange')}
                      </span>
                    </th>
                    <th
                      className={`sortable ${sortBy === 'movespeed' ? 'sorted' : ''}`}
                      onClick={() => handleSortHeader('movespeed')}
                    >
                      <span className="ch-th-inner">
                        MS {renderSortIcon('movespeed')}
                      </span>
                    </th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((champ, idx) => {
                    const sc = rosterScaled.byId.get(champ.id)
                    const m = metaMap[String(champ.id)]
                    const isAct = active?.id === champ.id
                    const isCmp = compareBaseId === champ.id
                    const isLow = Boolean(m && m.games > 0 && m.games < LOW_SAMPLE_THRESHOLD)

                    return (
                      <tr
                        key={champ.id}
                        className={`${isAct ? 'active' : ''} ${isCmp ? 'compared' : ''}`}
                        onClick={() => selectChampion(champ)}
                      >
                        <td className="ch-mono-num muted-txt">{idx + 1}</td>
                        <td>
                          <div className="ch-table-champ">
                            <img src={champ.image_url} alt={champ.name} loading="lazy" />
                            <div>
                              <div className="ch-table-champ-name">{champ.name}</div>
                              <div className="ch-table-champ-sub">
                                {champ.tags.join(' · ')}
                              </div>
                            </div>
                          </div>
                        </td>
                        {hasMeta && (
                          <>
                            <td>
                              {m?.primary_role !== null &&
                              m?.primary_role !== undefined ? (
                                <span className="ch-table-role">
                                  <RoleIcon role={m.primary_role} size={11} />
                                  <span>{ROLE_LABELS[m.primary_role]}</span>
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                            <td>
                              {m ? (
                                <span className={`ch-tier ${tierClass(m.tier)}`}>
                                  {m.tier}
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                            <td
                              className={`ch-mono-num ${
                                m && m.winrate >= 0.515
                                  ? 'good-txt'
                                  : m && m.winrate <= 0.485
                                    ? 'red-txt'
                                    : ''
                              }`}
                            >
                              {m && m.games > 0 ? (
                                <span
                                  style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: 4,
                                  }}
                                  title={
                                    isLow
                                      ? `${m.games}g — ${t.accountLowSampleTip}`
                                      : `${m.games}g`
                                  }
                                >
                                  {(m.winrate * 100).toFixed(1)}%
                                  {isLow && <AlertTriangle size={11} className="warn-txt" />}
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                            <td className="ch-mono-num">
                              {m ? `${(m.pickrate * 100).toFixed(1)}%` : '—'}
                            </td>
                            <td className="ch-mono-num">
                              {m ? `${(m.banrate * 100).toFixed(1)}%` : '—'}
                            </td>
                            <td className="ch-mono-num" style={{ color: 'var(--ink)' }}>
                              {m ? `${(m.presence * 100).toFixed(1)}%` : '—'}
                            </td>
                          </>
                        )}
                        <td className="ch-mono-num">{sc ? Math.round(sc.hp) : '—'}</td>
                        <td className="ch-mono-num">
                          {sc ? Math.round(sc.ehpPhysical) : '—'}
                        </td>
                        <td className="ch-mono-num">
                          {sc ? Math.round(sc.attackdamage) : '—'}
                        </td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.armor) : '—'}</td>
                        <td className="ch-mono-num">
                          {sc ? Math.round(sc.spellblock) : '—'}
                        </td>
                        <td className="ch-mono-num">
                          {sc ? Math.round(sc.attackrange) : '—'}
                        </td>
                        <td className="ch-mono-num">
                          {sc ? Math.round(sc.movespeed) : '—'}
                        </td>
                        <td>
                          <button
                            type="button"
                            className={`btn btn-icon btn-sm ${
                              isCmp ? 'btn-primary' : 'btn-ghost'
                            }`}
                            title={t.comparePinBtn}
                            aria-label={t.comparePinBtn}
                            onClick={(e) => {
                              e.stopPropagation()
                              setCompareBaseId((cur) =>
                                cur === champ.id ? null : champ.id
                              )
                            }}
                          >
                            <GitCompare size={13} />
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Desktop sticky dossier */}
        {active && !isCompact && (
          <aside className="ch-dossier-sticky" aria-label={active.name}>
            {renderDossierContent()}
          </aside>
        )}
      </div>

      {/* Mobile / tablet slide-over drawer (<1080px) */}
      <AnimatePresence>
        {isCompact && drawerOpen && active && (
          <motion.div
            className="ch-drawer-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={() => setDrawerOpen(false)}
          >
            <motion.aside
              className="ch-drawer-panel"
              aria-label={active.name}
              initial={{ x: '100%' }}
              animate={{ x: 0 }}
              exit={{ x: '100%' }}
              transition={{ type: 'spring', stiffness: 360, damping: 34 }}
              onClick={(e) => e.stopPropagation()}
            >
              {renderDossierContent()}
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
