import { AnimatePresence, motion } from 'motion/react'
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  GitCompare,
  RectangleVertical,
  Search,
  SlidersHorizontal,
  Table2,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { getChampionsMeta } from '../api/client'
import {
  ChampionDossier,
  LOW_SAMPLE_THRESHOLD,
  type InspectorTab,
} from '../components/ChampionDossier'
import { RoleIcon } from '../components/RoleIcon'
import { useDraft } from '../context/DraftContext'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionsMetaResponse,
  type RoleIndex,
} from '../types/draft'
import {
  CLASS_FILTERS,
  ROLES_LIST,
  computeScaledStats,
  getChampionCombatInfo,
  isRangedChampion,
  tierClass,
  type NumericStatKey,
  type ScaledChampionStats,
} from '../utils/draftAnalytics'

type GalleryView = 'portrait' | 'table'
type RangeFilter = 'all' | 'melee' | 'ranged'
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

const NUMERIC_KEYS: NumericStatKey[] = [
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

interface SortableThProps {
  colKey: SortKey
  label: string
  sortBy: SortKey
  sortAsc: boolean
  onSort: (key: SortKey) => void
}

function SortableTh({ colKey, label, sortBy, sortAsc, onSort }: SortableThProps) {
  const active = sortBy === colKey
  return (
    <th className={`sortable ${active ? 'sorted' : ''}`} onClick={() => onSort(colKey)}>
      <span className="ch-th-inner">
        {label} {active ? sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} /> : null}
      </span>
    </th>
  )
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
    for (const c of champions) byId.set(c.id, computeScaledStats(c, level))

    const bounds = new Map<NumericStatKey, { min: number; max: number }>()
    const ranks = new Map<NumericStatKey, Map<number, number>>()

    for (const k of NUMERIC_KEYS) {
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
      if (q && !c.name.toLowerCase().includes(q) && !c.title.toLowerCase().includes(q)) {
        return false
      }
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
        return sortAsc ? a.name.localeCompare(b.name) : b.name.localeCompare(a.name)
      }
      if (
        sortBy === 'presence' ||
        sortBy === 'winrate' ||
        sortBy === 'pickrate' ||
        sortBy === 'banrate'
      ) {
        const ma = metaMap[String(a.id)]
        const mb = metaMap[String(b.id)]
        const va = sortBy === 'winrate' && (ma?.games ?? 0) < 10 ? -1 : (ma?.[sortBy] ?? -1)
        const vb = sortBy === 'winrate' && (mb?.games ?? 0) < 10 ? -1 : (mb?.[sortBy] ?? -1)
        return va !== vb ? (va - vb) * dir : a.name.localeCompare(b.name)
      }
      const va = rosterScaled.byId.get(a.id)?.[sortBy] ?? 0
      const vb = rosterScaled.byId.get(b.id)?.[sortBy] ?? 0
      return va !== vb ? (va - vb) * dir : a.name.localeCompare(b.name)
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

  const activeScaled = active ? (rosterScaled.byId.get(active.id) ?? null) : null
  const activeCombat = active ? getChampionCombatInfo(active) : null
  const regionsList = useMemo(() => {
    const avail = metaRes?.available_regions ?? []
    return avail.length > 0 ? ['ALL', ...avail] : []
  }, [metaRes])

  const selectChampion = (champ: Champion) => {
    setInspectedId(champ.id)
    if (isCompact) setDrawerOpen(true)
  }

  const handleSortHeader = (key: SortKey) => {
    if (sortBy === key) setSortAsc((v) => !v)
    else {
      setSortBy(key)
      setSortAsc(key === 'az')
    }
  }

  const dossierNode =
    active && activeScaled && activeCombat ? (
      <ChampionDossier
        active={active}
        activeScaled={activeScaled}
        activeCombat={activeCombat}
        activeMeta={metaMap[String(active.id)] ?? null}
        compareChamp={compareChamp}
        compareScaled={compareChamp ? (rosterScaled.byId.get(compareChamp.id) ?? null) : null}
        compareCombat={compareChamp ? getChampionCombatInfo(compareChamp) : null}
        compareMeta={compareChamp ? (metaMap[String(compareChamp.id)] ?? null) : null}
        compareBaseId={compareBaseId}
        hasMeta={hasMeta}
        isCompact={isCompact}
        canClose={isCompact || inspectedId !== null}
        level={level}
        inspectorTab={inspectorTab}
        totalChampions={champions.length}
        statRanks={rosterScaled.ranks}
        statBounds={rosterScaled.bounds}
        championsById={championsById}
        lang={lang}
        t={t}
        onClose={() => {
          if (isCompact) setDrawerOpen(false)
          else setInspectedId(null)
        }}
        onToggleCompare={(id) => setCompareBaseId((cur) => (cur === id ? null : id))}
        onClearCompare={() => setCompareBaseId(null)}
        onChangeTab={setInspectorTab}
        onChangeLevel={setLevel}
        onInspectChampion={setInspectedId}
        onPreselectLive={(champ) => {
          setSelectedChampion(champ)
          setDrawerOpen(false)
          navigate('/')
        }}
      />
    ) : null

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
                {CLASS_FILTERS.map((tagKey) => (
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
                          <span className={`ch-tier ${tierClass(m.tier)}`}>{m.tier}</span>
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
                    <SortableTh colKey="az" label={t.tableColChamp} sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    {hasMeta && (
                      <>
                        <th>{t.tableColRole}</th>
                        <th>{t.tableColTier}</th>
                        <SortableTh colKey="winrate" label="WR" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                        <SortableTh colKey="pickrate" label="Pick" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                        <SortableTh colKey="banrate" label="Ban" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                        <SortableTh colKey="presence" label={t.metaPresence} sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                      </>
                    )}
                    <SortableTh colKey="hp" label={`HP (L${level})`} sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="ehpPhysical" label="EHP AD" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="attackdamage" label="AD" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="armor" label="ARM" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="spellblock" label="MR" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="attackrange" label="RNG" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
                    <SortableTh colKey="movespeed" label="MS" sortBy={sortBy} sortAsc={sortAsc} onSort={handleSortHeader} />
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
                              {m?.primary_role !== null && m?.primary_role !== undefined ? (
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
                                <span className={`ch-tier ${tierClass(m.tier)}`}>{m.tier}</span>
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
                                  style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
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
                        <td className="ch-mono-num">{sc ? Math.round(sc.ehpPhysical) : '—'}</td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.attackdamage) : '—'}</td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.armor) : '—'}</td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.spellblock) : '—'}</td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.attackrange) : '—'}</td>
                        <td className="ch-mono-num">{sc ? Math.round(sc.movespeed) : '—'}</td>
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
                              setCompareBaseId((cur) => (cur === champ.id ? null : champ.id))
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

        {active && !isCompact && (
          <aside className="ch-dossier-sticky" aria-label={active.name}>
            {dossierNode}
          </aside>
        )}
      </div>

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
              {dossierNode}
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
