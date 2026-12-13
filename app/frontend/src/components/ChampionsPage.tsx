import {
  BarChart3,
  GitCompare,
  Grid2x2,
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
import { getChampionsMeta } from '../api/client'
import type { TranslationDict } from '../i18n/translations'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionsMetaResponse,
  type RoleIndex,
} from '../types/draft'
import {
  computeScaledStats,
  getChampionCombatInfo,
  isRangedChampion,
  type ScaledChampionStats,
} from '../utils/draftAnalytics'
import { RoleIcon } from './RoleIcon'

const TAG_FILTERS = ['All', 'Fighter', 'Mage', 'Assassin', 'Marksman', 'Tank', 'Support']
const LEVEL_PRESETS = [1, 3, 6, 11, 16, 18] as const
const ROLES_LIST: RoleIndex[] = [0, 1, 2, 3, 4]

type GalleryView = 'portrait' | 'card' | 'table'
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

interface ChampionsPageProps {
  champions: Champion[]
  ddragonVersion: string
  t: TranslationDict
  onStartDraftWithBanOrPick?: (champ: Champion) => void
}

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

export function ChampionsPage({
  champions,
  ddragonVersion,
  t,
  onStartDraftWithBanOrPick,
}: ChampionsPageProps) {
  const [search, setSearch] = useState('')
  const [tag, setTag] = useState('All')
  const [roleFilter, setRoleFilter] = useState<RoleIndex | 'all'>('all')
  const [rangeFilter, setRangeFilter] = useState<RangeFilter>('all')
  const [sortBy, setSortBy] = useState<SortKey>('presence')
  const [viewMode, setViewMode] = useState<GalleryView>('portrait')
  const [region, setRegion] = useState<string>('ALL')
  const [metaRes, setMetaRes] = useState<ChampionsMetaResponse | null>(null)

  const [inspectedId, setInspectedId] = useState<number | null>(null)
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
        }
      })
      .catch(() => {
        if (!cancelled) {
          setMetaRes(null)
          if (sortBy === 'presence') setSortBy('az')
        }
      })
    return () => {
      cancelled = true
    }
  }, [region])

  const championsById = useMemo(() => {
    const map = new Map<number, Champion>()
    for (const c of champions) map.set(c.id, c)
    return map
  }, [champions])

  // Precompute scaled stats at `level` for all champions + roster percentiles/ranks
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
      // For MP, exclude outliers like 10,000 special resource bars so Mana gauges stay meaningful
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

  const metaMap = metaRes?.champions ?? {}
  const hasMeta = Boolean(metaRes && metaRes.total_matches > 0)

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

    if (sortBy === 'az') return base

    return [...base].sort((a, b) => {
      if (
        sortBy === 'presence' ||
        sortBy === 'winrate' ||
        sortBy === 'pickrate' ||
        sortBy === 'banrate'
      ) {
        const ma = metaMap[String(a.id)]
        const mb = metaMap[String(b.id)]
        const va =
          sortBy === 'winrate' && (ma?.games ?? 0) < 10 ? -1 : (ma?.[sortBy] ?? 0)
        const vb =
          sortBy === 'winrate' && (mb?.games ?? 0) < 10 ? -1 : (mb?.[sortBy] ?? 0)
        if (vb !== va) return vb - va
        return a.name.localeCompare(b.name)
      }

      const sa = rosterScaled.byId.get(a.id)
      const sb = rosterScaled.byId.get(b.id)
      const va = sa ? sa[sortBy] : 0
      const vb = sb ? sb[sortBy] : 0
      if (vb !== va) return vb - va
      return a.name.localeCompare(b.name)
    })
  }, [champions, search, tag, rangeFilter, roleFilter, sortBy, metaMap, rosterScaled])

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

  return (
    <div className="page-container champions-page codex-lab-page">
      <div className="page-main codex-main-panel">
        {/* Header Row: Title + Region Meta Switcher + View Modes */}
        <div className="codex-top-bar">
          <div>
            <h2>{t.championsTitle}</h2>
            <p className="page-sub">
              {champions.length} {t.championsSynced} · Data Dragon{' '}
              {ddragonVersion || 'latest'}
              {hasMeta && metaRes && (
                <>
                  {' · '}
                  <strong className="codex-matches-highlight">
                    {metaRes.total_matches.toLocaleString()} {t.challengerMatchesSynced}
                  </strong>
                </>
              )}
            </p>
          </div>

          <div className="codex-top-right">
            {regionsList.length > 1 && (
              <div className="codex-pill-group" role="group" aria-label="Region">
                {regionsList.map((reg) => (
                  <button
                    key={reg}
                    className={`codex-seg-btn ${region === reg ? 'active' : ''}`}
                    onClick={() => setRegion(reg)}
                  >
                    {reg === 'ALL' ? t.regionGlobal : reg}
                  </button>
                ))}
              </div>
            )}

            <div className="codex-pill-group" role="group" aria-label="Gallery View">
              <button
                className={`codex-seg-btn ${viewMode === 'portrait' ? 'active' : ''}`}
                onClick={() => setViewMode('portrait')}
                title={t.viewPortraits}
              >
                <RectangleVertical size={13} />
                <span>{t.viewPortraits}</span>
              </button>
              <button
                className={`codex-seg-btn ${viewMode === 'card' ? 'active' : ''}`}
                onClick={() => setViewMode('card')}
                title={t.viewCards}
              >
                <Grid2x2 size={13} />
                <span>{t.viewCards}</span>
              </button>
              <button
                className={`codex-seg-btn ${viewMode === 'table' ? 'active' : ''}`}
                onClick={() => setViewMode('table')}
                title={t.viewTable}
              >
                <Table2 size={13} />
                <span>{t.viewTable}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Filter Bar: Search + Role Icons + Range + Sort */}
        <div className="codex-filter-bar">
          <div className="search-box compact">
            <Search size={14} />
            <input
              type="text"
              placeholder={t.nameOrTitle}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {search && (
              <button className="clear-search" onClick={() => setSearch('')}>
                ×
              </button>
            )}
          </div>

          {hasMeta && (
            <div className="codex-pill-group" role="group" aria-label="Role Filter">
              <button
                className={`codex-seg-btn ${roleFilter === 'all' ? 'active' : ''}`}
                onClick={() => setRoleFilter('all')}
              >
                {t.tagAll}
              </button>
              {ROLES_LIST.map((r) => (
                <button
                  key={r}
                  className={`codex-seg-btn icon-btn ${roleFilter === r ? 'active' : ''}`}
                  onClick={() => setRoleFilter((cur) => (cur === r ? 'all' : r))}
                  title={ROLE_LABELS[r]}
                >
                  <RoleIcon role={r} size={13} />
                </button>
              ))}
            </div>
          )}

          <div className="codex-pill-group" role="group" aria-label="Range Filter">
            {(
              [
                { id: 'all', label: t.rangeAll },
                { id: 'melee', label: t.meleeLabel },
                { id: 'ranged', label: t.rangedLabel },
              ] as const
            ).map((rf) => (
              <button
                key={rf.id}
                className={`codex-seg-btn ${rangeFilter === rf.id ? 'active' : ''}`}
                onClick={() => setRangeFilter(rf.id)}
              >
                {rf.label}
              </button>
            ))}
          </div>

          <div className="codex-sort-wrap">
            <SlidersHorizontal size={13} />
            <select
              className="codex-sort-select"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              aria-label="Sort"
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

        {/* Class Tag Pills */}
        <div className="tag-filters">
          {TAG_FILTERS.map((tagKey) => (
            <button
              key={tagKey}
              className={`tag-pill ${tag === tagKey ? 'active' : ''}`}
              onClick={() => setTag(tagKey)}
            >
              {tagKey === 'All' ? t.tagAll : tagKey}
            </button>
          ))}
        </div>

        {/* Gallery / Table Render */}
        {viewMode === 'table' ? (
          <div className="codex-table-wrap">
            <table className="codex-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>{t.tableColChamp}</th>
                  {hasMeta && (
                    <>
                      <th>{t.tableColRole}</th>
                      <th>{t.tableColTier}</th>
                      <th>WR</th>
                      <th>Pick</th>
                      <th>Ban</th>
                      <th>{t.metaPresence}</th>
                    </>
                  )}
                  <th>HP (L{level})</th>
                  <th>EHP AD</th>
                  <th>ARM</th>
                  <th>MR</th>
                  <th>AD</th>
                  <th>AS</th>
                  <th>RNG</th>
                  <th>MS</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filtered.map((champ, idx) => {
                  const sc = rosterScaled.byId.get(champ.id)
                  const m = metaMap[String(champ.id)]
                  const isAct = active?.id === champ.id
                  const isCmp = compareBaseId === champ.id
                  return (
                    <tr
                      key={champ.id}
                      className={`${isAct ? 'active' : ''} ${isCmp ? 'compared' : ''}`}
                      onClick={() => setInspectedId(champ.id)}
                    >
                      <td className="mono-cell muted">{idx + 1}</td>
                      <td>
                        <div className="table-champ-cell">
                          <img src={champ.image_url} alt={champ.name} loading="lazy" />
                          <div>
                            <div className="table-champ-name">{champ.name}</div>
                            <div className="table-champ-tags">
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
                              <span className="table-role-chip">
                                <RoleIcon role={m.primary_role} size={11} />
                                <span>{ROLE_LABELS[m.primary_role]}</span>
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                          <td>
                            {m ? (
                              <span
                                className={`codex-tier-badge tier-${m.tier.replace('+', 'plus').toLowerCase()}`}
                              >
                                {m.tier}
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                          <td
                            className={`mono-cell ${
                              m && m.winrate >= 0.515
                                ? 'wr-high'
                                : m && m.winrate <= 0.485
                                  ? 'wr-low'
                                  : ''
                            }`}
                          >
                            {m && m.games > 0
                              ? `${(m.winrate * 100).toFixed(1)}%`
                              : '—'}
                          </td>
                          <td className="mono-cell">
                            {m ? `${(m.pickrate * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="mono-cell">
                            {m ? `${(m.banrate * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="mono-cell bold">
                            {m ? `${(m.presence * 100).toFixed(1)}%` : '—'}
                          </td>
                        </>
                      )}
                      <td className="mono-cell">{sc ? Math.round(sc.hp) : '—'}</td>
                      <td className="mono-cell">
                        {sc ? Math.round(sc.ehpPhysical) : '—'}
                      </td>
                      <td className="mono-cell">{sc ? Math.round(sc.armor) : '—'}</td>
                      <td className="mono-cell">
                        {sc ? Math.round(sc.spellblock) : '—'}
                      </td>
                      <td className="mono-cell">
                        {sc ? Math.round(sc.attackdamage) : '—'}
                      </td>
                      <td className="mono-cell">
                        {sc ? sc.attackspeed.toFixed(3) : '—'}
                      </td>
                      <td className="mono-cell">
                        {sc ? Math.round(sc.attackrange) : '—'}
                      </td>
                      <td className="mono-cell">
                        {sc ? Math.round(sc.movespeed) : '—'}
                      </td>
                      <td>
                        <button
                          type="button"
                          className={`table-cmp-btn ${isCmp ? 'active' : ''}`}
                          title={t.comparePinBtn}
                          onClick={(e) => {
                            e.stopPropagation()
                            setCompareBaseId((cur) =>
                              cur === champ.id ? null : champ.id
                            )
                          }}
                        >
                          <GitCompare size={12} />
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        ) : viewMode === 'portrait' ? (
          <div className="codex-portrait-grid">
            {filtered.map((champ) => {
              const m = metaMap[String(champ.id)]
              const cInfo = getChampionCombatInfo(champ)
              const dmgSkew =
                cInfo.magic > cInfo.attack + 1
                  ? 'ap'
                  : cInfo.attack > cInfo.magic + 1
                    ? 'ad'
                    : 'hyb'
              const isAct = active?.id === champ.id
              const isCmp = compareBaseId === champ.id

              return (
                <button
                  key={champ.id}
                  className={`codex-portrait-card ${isAct ? 'active' : ''} ${
                    isCmp ? 'compared' : ''
                  }`}
                  onClick={() => setInspectedId(champ.id)}
                >
                  <img src={champ.loading_url} alt={champ.name} loading="lazy" />
                  <div className="codex-portrait-scrim" />

                  <div className="codex-portrait-top">
                    {m && m.primary_role !== null ? (
                      <span className="codex-role-badge">
                        <RoleIcon role={m.primary_role} size={11} />
                      </span>
                    ) : (
                      <span />
                    )}
                    {m && (
                      <span
                        className={`codex-tier-badge tier-${m.tier.replace('+', 'plus').toLowerCase()}`}
                      >
                        {m.tier}
                      </span>
                    )}
                  </div>

                  <div className="codex-portrait-meta">
                    <div className="codex-portrait-name-row">
                      <span className="codex-portrait-name">{champ.name}</span>
                      <span className={`dmg-micro-pill ${dmgSkew}`}>
                        {dmgSkew.toUpperCase()}
                      </span>
                    </div>
                    <span className="codex-portrait-sub">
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
          <div className="champions-gallery">
            {filtered.map((champ) => {
              const cInfo = getChampionCombatInfo(champ)
              const m = metaMap[String(champ.id)]
              return (
                <button
                  key={champ.id}
                  className={`gallery-card ${active?.id === champ.id ? 'active' : ''}`}
                  onClick={() => setInspectedId(champ.id)}
                >
                  <img src={champ.image_url} alt={champ.name} loading="lazy" />
                  <div className="gallery-card-meta">
                    <div className="gallery-card-title-row">
                      <span className="gallery-name">{champ.name}</span>
                      {m && (
                        <span
                          className={`codex-tier-badge sm tier-${m.tier.replace('+', 'plus').toLowerCase()}`}
                        >
                          {m.tier}
                        </span>
                      )}
                    </div>
                    <span className="gallery-tags">
                      {m && m.games > 0
                        ? `${(m.winrate * 100).toFixed(1)}% WR · ${(m.pickrate * 100).toFixed(1)}% Pick`
                        : `${champ.tags.join(' · ')} · ATK ${cInfo.attack}`}
                    </span>
                    <div className="gallery-mini-bars">
                      <span style={{ width: `${cInfo.attack * 10}%` }} className="ad" />
                      <span style={{ width: `${cInfo.magic * 10}%` }} className="ap" />
                      <span style={{ width: `${cInfo.defense * 10}%` }} className="def" />
                    </div>
                  </div>
                </button>
              )
            })}
          </div>
        )}
      </div>

      {/* Right-Hand Champion Telemetry & Challenger Meta Dossier */}
      {active && activeScaled && activeCombat && (
        <aside className="champion-inspector codex-inspector">
          <div className="inspector-splash-wrap">
            <img
              src={active.splash_url}
              alt={active.name}
              className="inspector-splash"
            />
            <div className="inspector-splash-scrim" />
            <img
              src={active.image_url}
              alt={active.name}
              className="inspector-floating-avatar"
            />

            <div className="inspector-top-badges">
              {activeMeta && (
                <span
                  className={`codex-tier-badge lg tier-${activeMeta.tier.replace('+', 'plus').toLowerCase()}`}
                >
                  TIER {activeMeta.tier}
                </span>
              )}
              {activeMeta && activeMeta.primary_role !== null && (
                <span className="inspector-role-pill">
                  <RoleIcon role={activeMeta.primary_role} size={12} />
                  <span>{ROLE_LABELS[activeMeta.primary_role]}</span>
                </span>
              )}
            </div>

            {inspectedId !== null && (
              <button
                className="inspector-close"
                onClick={() => setInspectedId(null)}
                aria-label="Reset selection"
              >
                <X size={14} />
              </button>
            )}
          </div>

          <div className="inspector-body">
            <div className="inspector-head-row">
              <div>
                <div className="inspector-id">
                  {t.riotId} #{active.id} ·{' '}
                  {isRangedChampion(active) ? t.rangedLabel : t.meleeLabel} (
                  {Math.round(activeScaled.attackrange)})
                </div>
                <h3>{active.name}</h3>
                <p className="inspector-title">{active.title}</p>
              </div>

              <button
                type="button"
                className={`btn btn-ghost compare-pin-btn ${
                  compareBaseId === active.id ? 'pinned' : ''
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

            <div className="inspector-tags">
              {active.tags.map((tg) => (
                <span key={tg} className="tag-pill active">
                  {tg}
                </span>
              ))}
              <span className="tag-pill">
                {active.partype && active.partype !== 'None'
                  ? active.partype
                  : t.noResource}
              </span>
            </div>

            {/* Active Head-to-Head Comparator Banner */}
            {compareChamp && (
              <div className="compare-active-banner">
                <div className="compare-banner-left">
                  <GitCompare size={13} className="gold-icon" />
                  <span>{t.comparingAgainst}</span>
                  <img src={compareChamp.image_url} alt={compareChamp.name} />
                  <strong>{compareChamp.name}</strong>
                </div>
                <button
                  type="button"
                  className="compare-clear-link"
                  onClick={() => setCompareBaseId(null)}
                >
                  <X size={12} />
                </button>
              </div>
            )}

            {/* Sub-Tabs: Stats & Scaling vs Challenger Meta */}
            <div className="advisor-tabs">
              <button
                className={`adv-tab ${inspectorTab === 'stats' ? 'active' : ''}`}
                onClick={() => setInspectorTab('stats')}
              >
                <BarChart3 size={12} />
                <span>
                  {t.inspectorTabStats} (L{level})
                </span>
              </button>
              <button
                className={`adv-tab ${inspectorTab === 'meta' ? 'active' : ''}`}
                onClick={() => setInspectorTab('meta')}
              >
                <Trophy size={12} />
                <span>{t.inspectorTabMeta}</span>
              </button>
            </div>

            {inspectorTab === 'stats' ? (
              <div className="codex-tab-stack">
                {/* Interactive Level 1..18 Scaling Scrubber */}
                <div className="level-scrubber-card">
                  <div className="level-scrubber-top">
                    <span className="level-badge">
                      {t.levelLabel} <strong>{level}</strong>
                    </span>
                    <div className="level-presets">
                      {LEVEL_PRESETS.map((lv) => (
                        <button
                          key={lv}
                          type="button"
                          className={`lv-pill ${level === lv ? 'active' : ''}`}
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

                {/* 4-Attribute Combat Identity Bars (1..10) */}
                <div className="dossier-bars">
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
                    const diff =
                      row.cmp !== undefined ? row.val - row.cmp : undefined
                    return (
                      <div key={row.key} className="dossier-bar-row">
                        <div className="dossier-bar-head">
                          <span>{row.label}</span>
                          <span className="dossier-bar-nums">
                            {diff !== undefined && diff !== 0 && (
                              <em className={diff > 0 ? 'delta-pos' : 'delta-neg'}>
                                {diff > 0 ? `+${diff}` : diff}
                              </em>
                            )}
                            <strong>{row.val}/10</strong>
                          </span>
                        </div>
                        <div className="dossier-segments">
                          {Array.from({ length: 10 }, (_, idx) => (
                            <span
                              key={idx}
                              className={`dossier-seg ${
                                idx < row.val ? `on ${row.cls}` : ''
                              }`}
                            />
                          ))}
                        </div>
                      </div>
                    )
                  })}
                </div>

                {/* Effective Health (EHP Physical & Magical) Highlight */}
                <div className="ehp-dual-grid">
                  {(
                    [
                      {
                        key: 'ehpPhysical' as const,
                        label: t.ehpPhysicalLabel,
                        val: activeScaled.ehpPhysical,
                        cmp: compareScaled?.ehpPhysical,
                        cls: 'ad',
                      },
                      {
                        key: 'ehpMagical' as const,
                        label: t.ehpMagicalLabel,
                        val: activeScaled.ehpMagical,
                        cmp: compareScaled?.ehpMagical,
                        cls: 'ap',
                      },
                    ] as const
                  ).map((ehp) => {
                    const rank = rosterScaled.ranks.get(ehp.key)?.get(active.id)
                    const pct = getPercentile(ehp.key, ehp.val)
                    const diff = ehp.cmp !== undefined ? ehp.val - ehp.cmp : undefined

                    return (
                      <div key={ehp.key} className="ehp-card">
                        <div className="ehp-card-top">
                          <span>
                            <Shield size={11} /> {ehp.label}
                          </span>
                          {rank && (
                            <span
                              className={`stat-rank-chip ${rank <= 20 ? 'elite' : ''}`}
                            >
                              #{rank}
                            </span>
                          )}
                        </div>
                        <div className="ehp-card-val">
                          <strong>{Math.round(ehp.val).toLocaleString()}</strong>
                          {diff !== undefined && Math.abs(diff) >= 1 && (
                            <em className={diff > 0 ? 'delta-pos' : 'delta-neg'}>
                              {formatDelta(ehp.key, diff)}
                            </em>
                          )}
                        </div>
                        <div className="stat-pct-track">
                          <div
                            className={`stat-pct-fill ${ehp.cls}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>

                {/* Full 9-Stat Scaled Telemetry Grid with Roster Percentiles & Ranks */}
                <div className="codex-stats-grid">
                  {(
                    [
                      {
                        key: 'hp' as const,
                        label: t.statHp,
                        val: activeScaled.hp,
                        cmp: compareScaled?.hp,
                        growth: activeScaled.hpPerLevel,
                        growthSuffix: '',
                      },
                      {
                        key: 'mp' as const,
                        label:
                          active.partype && active.partype !== 'None'
                            ? active.partype
                            : t.statResource,
                        val: activeScaled.mp,
                        cmp: compareScaled?.mp,
                        growth: activeScaled.mpPerLevel,
                        growthSuffix: '',
                      },
                      {
                        key: 'armor' as const,
                        label: t.statArmor,
                        val: activeScaled.armor,
                        cmp: compareScaled?.armor,
                        growth: activeScaled.armorPerLevel,
                        growthSuffix: '',
                      },
                      {
                        key: 'spellblock' as const,
                        label: t.statMr,
                        val: activeScaled.spellblock,
                        cmp: compareScaled?.spellblock,
                        growth: activeScaled.spellblockPerLevel,
                        growthSuffix: '',
                      },
                      {
                        key: 'attackdamage' as const,
                        label: t.statAd,
                        val: activeScaled.attackdamage,
                        cmp: compareScaled?.attackdamage,
                        growth: 0,
                        growthSuffix: '',
                      },
                      {
                        key: 'attackspeed' as const,
                        label: t.statAs,
                        val: activeScaled.attackspeed,
                        cmp: compareScaled?.attackspeed,
                        growth: activeScaled.attackspeedPerLevel,
                        growthSuffix: '%',
                      },
                      {
                        key: 'hpregen' as const,
                        label: t.statHpRegen,
                        val: activeScaled.hpregen,
                        cmp: compareScaled?.hpregen,
                        growth: activeScaled.hpregenPerLevel,
                        growthSuffix: '',
                      },
                      {
                        key: 'attackrange' as const,
                        label: t.statRange,
                        val: activeScaled.attackrange,
                        cmp: compareScaled?.attackrange,
                        growth: 0,
                        growthSuffix: '',
                      },
                      {
                        key: 'movespeed' as const,
                        label: t.statMs,
                        val: activeScaled.movespeed,
                        cmp: compareScaled?.movespeed,
                        growth: 0,
                        growthSuffix: '',
                      },
                    ] as const
                  ).map((item) => {
                    const rank = rosterScaled.ranks.get(item.key)?.get(active.id)
                    const pct =
                      item.key === 'mp' && (item.val <= 0 || item.val > 2500)
                        ? 0
                        : getPercentile(item.key, item.val)
                    const diff =
                      item.cmp !== undefined ? item.val - item.cmp : undefined
                    const minDelta =
                      item.key === 'attackspeed'
                        ? 0.002
                        : item.key === 'hpregen'
                          ? 0.1
                          : 0.5

                    return (
                      <div key={item.key} className="codex-stat-tile">
                        <div className="codex-stat-top">
                          <span className="codex-stat-lbl">{item.label}</span>
                          {rank && (
                            <span
                              className={`stat-rank-chip ${rank <= 15 ? 'elite' : ''}`}
                              title={`Rank #${rank} / ${champions.length}`}
                            >
                              #{rank}
                            </span>
                          )}
                        </div>

                        <div className="codex-stat-main">
                          <strong>{formatStatNumber(item.key, item.val)}</strong>
                          {diff !== undefined && Math.abs(diff) >= minDelta && (
                            <em className={diff > 0 ? 'delta-pos' : 'delta-neg'}>
                              {formatDelta(item.key, diff)}
                            </em>
                          )}
                        </div>

                        {item.growth > 0 && (
                          <div className="codex-stat-growth">
                            +{item.growth}
                            {item.growthSuffix}
                            {t.perLevelShort}
                          </div>
                        )}

                        {pct > 0 && (
                          <div className="stat-pct-track">
                            <div
                              className={`stat-pct-fill ${
                                rank && rank <= 15 ? 'elite' : ''
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>

                {active.blurb && <p className="dossier-lore">{active.blurb}</p>}
              </div>
            ) : (
              /* Challenger Meta & Matchups Tab */
              <div className="codex-tab-stack">
                {!hasMeta || !activeMeta ? (
                  <div className="wr-chart-empty">{t.metaNoDataset}</div>
                ) : (
                  <>
                    <div className="meta-kpi-grid">
                      <div className="meta-kpi-tile">
                        <span>{t.metaWinrate}</span>
                        <strong
                          className={
                            activeMeta.winrate >= 0.515
                              ? 'wr-high'
                              : activeMeta.winrate <= 0.485
                                ? 'wr-low'
                                : ''
                          }
                        >
                          {(activeMeta.winrate * 100).toFixed(1)}%
                        </strong>
                        {compareMeta && (
                          <em
                            className={
                              activeMeta.winrate >= compareMeta.winrate
                                ? 'delta-pos'
                                : 'delta-neg'
                            }
                          >
                            {activeMeta.winrate >= compareMeta.winrate ? '+' : ''}
                            {((activeMeta.winrate - compareMeta.winrate) * 100).toFixed(
                              1
                            )}
                            %
                          </em>
                        )}
                        <small>
                          {activeMeta.games.toLocaleString()} {t.metaGames}
                        </small>
                      </div>

                      <div className="meta-kpi-tile">
                        <span>{t.metaPresence}</span>
                        <strong>{(activeMeta.presence * 100).toFixed(1)}%</strong>
                        <small>Pick + Ban</small>
                      </div>

                      <div className="meta-kpi-tile">
                        <span>{t.metaPickrate}</span>
                        <strong className="blue-txt">
                          {(activeMeta.pickrate * 100).toFixed(1)}%
                        </strong>
                        <small>{activeMeta.wins.toLocaleString()} W</small>
                      </div>

                      <div className="meta-kpi-tile">
                        <span>{t.metaBanrate}</span>
                        <strong className="red-txt">
                          {(activeMeta.banrate * 100).toFixed(1)}%
                        </strong>
                        <small>{activeMeta.bans.toLocaleString()} bans</small>
                      </div>
                    </div>

                    {/* Blue vs Red Side Winrate Split */}
                    {(activeMeta.blue_winrate !== null ||
                      activeMeta.red_winrate !== null) && (
                      <div className="meta-section-card">
                        <div className="compo-stat-label">{t.metaSideSplit}</div>
                        <div className="side-wr-row">
                          <div className="side-wr-pill blue">
                            <span>Blue ({activeMeta.blue_games})</span>
                            <strong>
                              {activeMeta.blue_winrate !== null
                                ? `${(activeMeta.blue_winrate * 100).toFixed(1)}%`
                                : '—'}
                            </strong>
                          </div>
                          <div className="side-wr-pill red">
                            <span>Red ({activeMeta.red_games})</span>
                            <strong>
                              {activeMeta.red_winrate !== null
                                ? `${(activeMeta.red_winrate * 100).toFixed(1)}%`
                                : '—'}
                            </strong>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Challenger Role Distribution */}
                    <div className="meta-section-card">
                      <div className="compo-stat-label">{t.metaRoleDist}</div>
                      <div className="role-bars">
                        {ROLES_LIST.map((rIdx) => {
                          const share = activeMeta.role_distribution[rIdx] ?? 0
                          const isTop = activeMeta.primary_role === rIdx && share > 0
                          return (
                            <div
                              key={rIdx}
                              className={`role-bar-row ${isTop ? 'top' : ''}`}
                            >
                              <span className="role-bar-label">
                                <RoleIcon role={rIdx} size={11} />
                                <span>{ROLE_LABELS[rIdx]}</span>
                              </span>
                              <div className="role-bar-track">
                                <div
                                  className="role-bar-fill"
                                  style={{ width: `${Math.round(share * 100)}%` }}
                                />
                              </div>
                              <span className="role-bar-val">
                                {(share * 100).toFixed(0)}%
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    </div>

                    {/* Top Synergies (Best Allies) */}
                    {activeMeta.synergies.length > 0 && (
                      <div className="meta-section-card">
                        <div className="compo-stat-label">
                          <Users size={11} /> {t.metaBestAllies}
                        </div>
                        <div className="meta-matchup-grid">
                          {activeMeta.synergies.map((syn) => {
                            const ally = championsById.get(syn.champion_id)
                            if (!ally) return null
                            return (
                              <button
                                key={syn.champion_id}
                                type="button"
                                className="meta-pair-chip"
                                onClick={() => setInspectedId(ally.id)}
                              >
                                <img src={ally.image_url} alt={ally.name} />
                                <div className="meta-pair-copy">
                                  <span className="meta-pair-name">{ally.name}</span>
                                  <span className="meta-pair-wr wr-high">
                                    {(syn.winrate * 100).toFixed(1)}% WR · {syn.games}g
                                  </span>
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    )}

                    {/* Toughest Matchups (Counters) */}
                    {activeMeta.counters.length > 0 && (
                      <div className="meta-section-card">
                        <div className="compo-stat-label">
                          <Swords size={11} /> {t.metaToughestCounters}
                        </div>
                        <div className="meta-matchup-grid">
                          {activeMeta.counters.map((cnt) => {
                            const enemy = championsById.get(cnt.champion_id)
                            if (!enemy) return null
                            return (
                              <button
                                key={cnt.champion_id}
                                type="button"
                                className="meta-pair-chip"
                                onClick={() => setInspectedId(enemy.id)}
                              >
                                <img src={enemy.image_url} alt={enemy.name} />
                                <div className="meta-pair-copy">
                                  <span className="meta-pair-name">{enemy.name}</span>
                                  <span className="meta-pair-wr wr-low">
                                    {(cnt.winrate * 100).toFixed(1)}% WR · {cnt.games}g
                                  </span>
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {onStartDraftWithBanOrPick && (
              <button
                className="btn btn-primary full-width"
                onClick={() => onStartDraftWithBanOrPick(active)}
              >
                <Swords size={14} />
                <span>{t.preselectDraft}</span>
              </button>
            )}
          </div>
        </aside>
      )}
    </div>
  )
}
