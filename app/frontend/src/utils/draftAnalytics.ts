import type { TranslationDict } from '../i18n/translations'
import type {
  Champion,
  ChampionInfo,
  ChampionMetaEntry,
  DraftMode,
  DraftState,
  DraftStep,
  PickSlot,
  PredictionResponse,
  RoleIndex,
  SavedDraft,
  Side,
  WinratePoint,
} from '../types/draft'

/* ---- Shared Constants ---- */

export const ROLES_LIST: readonly RoleIndex[] = [0, 1, 2, 3, 4]

export const CHAMPION_CLASSES = [
  'Fighter',
  'Tank',
  'Mage',
  'Assassin',
  'Marksman',
  'Support',
] as const

export const CLASS_FILTERS = ['All', ...CHAMPION_CLASSES] as const

export type NumericStatKey =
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

/* ---- Pure Draft State & Domain Operations ---- */

export function createInitialDraft(): DraftState {
  return {
    step: 0,
    blueBans: Array(5).fill(null),
    redBans: Array(5).fill(null),
    bluePicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
    redPicks: Array.from({ length: 5 }, () => ({ champion: null, role: null })),
  }
}

export function computeAvailableRoles(picks: PickSlot[]): number[] {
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

export function applyDraftCommit(
  draft: DraftState,
  currentStep: DraftStep,
  champ: Champion,
  championsMeta: Record<string, ChampionMetaEntry>,
  preferredRole?: RoleIndex,
  roleOverride?: RoleIndex
): DraftState {
  const nextDraft: DraftState = {
    step: draft.step + 1,
    blueBans: [...draft.blueBans],
    redBans: [...draft.redBans],
    bluePicks: draft.bluePicks.map((p) => ({ ...p })),
    redPicks: draft.redPicks.map((p) => ({ ...p })),
  }

  if (currentStep.phase === 'ban') {
    const bans = currentStep.side === 'blue' ? nextDraft.blueBans : nextDraft.redBans
    bans[currentStep.slotIndex] = champ
  } else {
    const sourcePicks = currentStep.side === 'blue' ? draft.bluePicks : draft.redPicks
    const targetPicks = currentStep.side === 'blue' ? nextDraft.bluePicks : nextDraft.redPicks
    const avail = computeAvailableRoles(sourcePicks)
    const role = pickBestRoleForChampion(
      champ.id,
      avail,
      championsMeta,
      preferredRole,
      roleOverride
    )
    targetPicks[currentStep.slotIndex] = { champion: champ, role }
  }

  return nextDraft
}

export function swapOrAssignRole(
  draft: DraftState,
  side: Side,
  slotIndex: number,
  newRole: RoleIndex
): DraftState {
  const key = side === 'blue' ? 'bluePicks' : 'redPicks'
  const currentRole = draft[key][slotIndex].role
  const existingIdx = draft[key].findIndex(
    (p, i) => i !== slotIndex && p.champion !== null && p.role === newRole
  )
  const updated = draft[key].map((p, i) => {
    if (i === slotIndex) return { ...p, role: newRole }
    if (i === existingIdx && currentRole !== null) return { ...p, role: currentRole }
    return p
  })
  return { ...draft, [key]: updated }
}

export function encodeDraftToHash(draft: DraftState): string {
  const compact = {
    s: draft.step,
    bb: draft.blueBans.map((c) => c?.id ?? null),
    rb: draft.redBans.map((c) => c?.id ?? null),
    bp: draft.bluePicks.map((p) => (p.champion ? [p.champion.id, p.role] : null)),
    rp: draft.redPicks.map((p) => (p.champion ? [p.champion.id, p.role] : null)),
  }
  return `#draft=${btoa(JSON.stringify(compact))}`
}

export function hydrateDraftFromHash(
  hash: string,
  championsById: Map<number, Champion>
): DraftState | null {
  if (!hash.startsWith('#draft=')) return null
  try {
    const payload = JSON.parse(atob(hash.slice(7)))
    const mapChamp = (id: number | null) => (id ? (championsById.get(id) ?? null) : null)
    const pad5 = <T,>(items: T[], empty: () => T): T[] =>
      Array.from({ length: 5 }, (_, i) => (i < items.length ? items[i] : empty()))
    const mapPick = (entry: [number, RoleIndex | null] | null): PickSlot =>
      entry
        ? { champion: championsById.get(entry[0]) ?? null, role: entry[1] ?? null }
        : { champion: null, role: null }

    return {
      step: Number(payload.s ?? 0),
      blueBans: pad5((payload.bb ?? []).map(mapChamp), () => null),
      redBans: pad5((payload.rb ?? []).map(mapChamp), () => null),
      bluePicks: pad5((payload.bp ?? []).map(mapPick), () => ({ champion: null, role: null })),
      redPicks: pad5((payload.rp ?? []).map(mapPick), () => ({ champion: null, role: null })),
    }
  } catch {
    return null
  }
}

export function filterFearlessPrediction(
  res: PredictionResponse | null,
  lockedIds: Set<number>
): PredictionResponse | null {
  if (!res || lockedIds.size === 0) return res
  return {
    ...res,
    top_champions: res.top_champions.filter((id) => !lockedIds.has(id)),
    recommendations: res.recommendations.filter((r) => !lockedIds.has(r.champion_id)),
  }
}

export interface RecommendationItem {
  champion: Champion
  rank: number
  prob: number
}

export function extractRecommendations(
  prediction: PredictionResponse | null,
  usedIds: Set<number>,
  championsById: Map<number, Champion>,
  limit = 5
): RecommendationItem[] {
  if (!prediction) return []
  const out: RecommendationItem[] = []
  const recs = prediction.recommendations
  if (recs && recs.length > 0) {
    for (const r of recs) {
      if (usedIds.has(r.champion_id)) continue
      const champ = championsById.get(r.champion_id)
      if (!champ) continue
      out.push({ champion: champ, rank: out.length + 1, prob: r.probability })
      if (out.length >= limit) break
    }
    return out
  }
  for (const id of prediction.top_champions) {
    if (usedIds.has(id)) continue
    const champ = championsById.get(id)
    if (!champ) continue
    out.push({ champion: champ, rank: out.length + 1, prob: 0 })
    if (out.length >= limit) break
  }
  return out
}

export function buildAiRankMap(
  prediction: PredictionResponse | null,
  usedIds: Set<number>,
  limit = 12
): Map<number, { rank: number; prob: number }> {
  const map = new Map<number, { rank: number; prob: number }>()
  if (!prediction) return map
  const recs = prediction.recommendations
  if (recs && recs.length > 0) {
    let rank = 1
    for (const r of recs) {
      if (usedIds.has(r.champion_id)) continue
      map.set(r.champion_id, { rank, prob: r.probability })
      rank += 1
      if (rank > limit) break
    }
    return map
  }
  let rank = 1
  for (const id of prediction.top_champions) {
    if (usedIds.has(id)) continue
    map.set(id, { rank, prob: 0 })
    rank += 1
    if (rank > limit) break
  }
  return map
}

export function buildSavedDraftEntry(params: {
  draft: DraftState
  winrateHistory: WinratePoint[]
  blueWinrate: number
  modelLabel: string
  activeSurface: 'live' | 'arena'
  mode: DraftMode
  sourceOverride?: SavedDraft['source']
}): SavedDraft {
  const inferredSource: SavedDraft['source'] =
    params.sourceOverride ??
    (params.activeSurface === 'live'
      ? 'live'
      : params.mode === 'ai_vs_ai'
        ? 'arena_sim'
        : params.mode === 'solo'
          ? 'live'
          : 'arena_ai')

  const result: SavedDraft['result'] =
    params.blueWinrate >= 0.505
      ? 'blue_win'
      : params.blueWinrate <= 0.495
        ? 'red_win'
        : 'even'

  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    createdAt: new Date().toISOString(),
    modelLabel: params.modelLabel,
    blueWinrate: params.blueWinrate,
    source: inferredSource,
    result,
    draft: params.draft,
    winrateHistory: params.winrateHistory,
  }
}

export function downloadJson(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json',
  })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

/* ---- Champion Combat, Level Scaling & Team Tactical Profile ---- */

export function getChampionCombatInfo(champ: Champion): ChampionInfo {
  const raw = champ.info
  if (raw && raw.attack + raw.magic + raw.defense > 0) {
    return {
      attack: raw.attack,
      defense: raw.defense,
      magic: raw.magic,
      difficulty: raw.difficulty || 5,
    }
  }

  const tags = new Set(champ.tags)
  let attack = 4
  let magic = 4
  let defense = 4
  let difficulty = 5

  if (tags.has('Marksman')) {
    attack = 8
    defense = 2
    magic = 2
    difficulty = 6
  } else if (tags.has('Mage')) {
    attack = 2
    magic = 8
    defense = 3
    difficulty = 6
  } else if (tags.has('Assassin')) {
    attack = 8
    magic = 4
    defense = 2
    difficulty = 7
  } else if (tags.has('Tank')) {
    attack = 3
    magic = 4
    defense = 9
    difficulty = 4
  } else if (tags.has('Fighter')) {
    attack = 7
    magic = 3
    defense = 6
    difficulty = 5
  } else if (tags.has('Support')) {
    attack = 2
    magic = 6
    defense = 5
    difficulty = 5
  }

  return { attack, defense, magic, difficulty }
}

export function getDamageTag(champ: Champion): { label: 'AD' | 'AP' | 'MIX'; cls: string } {
  const info = getChampionCombatInfo(champ)
  if (info.attack >= info.magic + 2) return { label: 'AD', cls: 'ad' }
  if (info.magic >= info.attack + 2) return { label: 'AP', cls: 'ap' }
  return { label: 'MIX', cls: 'mix' }
}

export function isRangedChampion(champ: Champion): boolean {
  const range = champ.stats?.attackrange ?? 0
  if (range > 0) return range >= 325
  return champ.tags.includes('Marksman') || champ.tags.includes('Mage')
}

export interface ScaledChampionStats {
  hp: number
  hpPerLevel: number
  mp: number
  mpPerLevel: number
  armor: number
  armorPerLevel: number
  spellblock: number
  spellblockPerLevel: number
  hpregen: number
  hpregenPerLevel: number
  attackdamage: number
  attackspeed: number
  attackspeedPerLevel: number
  movespeed: number
  attackrange: number
  ehpPhysical: number
  ehpMagical: number
}

/**
 * Official League of Legends curved level growth multiplier:
 * factor(L) = (L - 1) * (0.7025 + 0.0175 * (L - 1))
 */
export function riotLevelGrowthFactor(level: number): number {
  const lv = Math.min(18, Math.max(1, level))
  if (lv <= 1) return 0
  return (lv - 1) * (0.7025 + 0.0175 * (lv - 1))
}

export function computeScaledStats(
  champ: Champion,
  level: number
): ScaledChampionStats {
  const s = champ.stats
  const g = riotLevelGrowthFactor(level)

  const hpPerLevel = s?.hpperlevel ?? 0
  const hp = (s?.hp ?? 0) + hpPerLevel * g

  const mpPerLevel = s?.mpperlevel ?? 0
  const mp = (s?.mp ?? 0) + mpPerLevel * g

  const armorPerLevel = s?.armorperlevel ?? 0
  const armor = (s?.armor ?? 0) + armorPerLevel * g

  const spellblockPerLevel = s?.spellblockperlevel ?? 0
  const spellblock = (s?.spellblock ?? 0) + spellblockPerLevel * g

  const hpregenPerLevel = s?.hpregenperlevel ?? 0
  const hpregen = (s?.hpregen ?? 0) + hpregenPerLevel * g

  const attackdamage = (s?.attackdamage ?? 0) + (s?.attackdamageperlevel ?? 0) * g
  const attackspeedPerLevel = s?.attackspeedperlevel ?? 0
  const attackspeed = (s?.attackspeed ?? 0.625) * (1 + (attackspeedPerLevel / 100) * g)

  const movespeed = s?.movespeed ?? 0
  const attackrange = s?.attackrange ?? 0

  return {
    hp,
    hpPerLevel,
    mp,
    mpPerLevel,
    armor,
    armorPerLevel,
    spellblock,
    spellblockPerLevel,
    hpregen,
    hpregenPerLevel,
    attackdamage,
    attackspeed,
    attackspeedPerLevel,
    movespeed,
    attackrange,
    ehpPhysical: hp * (1 + armor / 100),
    ehpMagical: hp * (1 + spellblock / 100),
  }
}

export interface TeamTacticalProfile {
  pickCount: number
  physicalPct: number
  magicPct: number
  avgDefense: number
  avgDifficulty: number
  rangedCount: number
  meleeCount: number
  frontlineCount: number
  alerts: { id: string; tone: 'warn' | 'good' | 'info'; label: string }[]
}

export function analyzeTeamProfile(
  picks: PickSlot[],
  t: TranslationDict
): TeamTacticalProfile {
  const active = picks
    .map((p) => p.champion)
    .filter((c): c is Champion => c !== null)

  if (active.length === 0) {
    return {
      pickCount: 0,
      physicalPct: 50,
      magicPct: 50,
      avgDefense: 0,
      avgDifficulty: 0,
      rangedCount: 0,
      meleeCount: 0,
      frontlineCount: 0,
      alerts: [],
    }
  }

  let sumAtk = 0
  let sumMag = 0
  let sumDef = 0
  let sumDiff = 0
  let rangedCount = 0
  let frontlineCount = 0

  for (const champ of active) {
    const info = getChampionCombatInfo(champ)
    sumAtk += info.attack
    sumMag += info.magic
    sumDef += info.defense
    sumDiff += info.difficulty
    if (isRangedChampion(champ)) rangedCount += 1
    if (
      champ.tags.includes('Tank') ||
      (champ.tags.includes('Fighter') && info.defense >= 5)
    ) {
      frontlineCount += 1
    }
  }

  const dmgTotal = Math.max(1, sumAtk + sumMag)
  const physicalPct = Math.round((sumAtk / dmgTotal) * 100)
  const magicPct = 100 - physicalPct
  const avgDefense = sumDef / active.length
  const avgDifficulty = sumDiff / active.length
  const meleeCount = active.length - rangedCount

  const alerts: TeamTacticalProfile['alerts'] = []

  if (active.length >= 3) {
    if (physicalPct >= 76) {
      alerts.push({ id: 'full-ad', tone: 'warn', label: t.alertFullAd })
    } else if (magicPct >= 76) {
      alerts.push({ id: 'full-ap', tone: 'warn', label: t.alertFullAp })
    } else if (physicalPct >= 36 && physicalPct <= 64) {
      alerts.push({ id: 'mixed-dmg', tone: 'good', label: t.alertBalancedDmg })
    }

    if (frontlineCount === 0 && active.length >= 4) {
      alerts.push({ id: 'no-front', tone: 'warn', label: t.alertNoFrontline })
    } else if (frontlineCount >= 2) {
      alerts.push({ id: 'solid-front', tone: 'good', label: t.alertStrongFrontline })
    }

    if (rangedCount >= 4) {
      alerts.push({ id: 'high-range', tone: 'info', label: t.alertPokeSiege })
    } else if (meleeCount >= 4) {
      alerts.push({ id: 'dive-brawl', tone: 'info', label: t.alertDiveBrawl })
    }

    if (avgDifficulty >= 7.2) {
      alerts.push({ id: 'high-skill', tone: 'info', label: t.alertHighSkill })
    }
  }

  return {
    pickCount: active.length,
    physicalPct,
    magicPct,
    avgDefense,
    avgDifficulty,
    rangedCount,
    meleeCount,
    frontlineCount,
    alerts,
  }
}

/* ---- Shared UI Formatters ---- */

export function shortModelLabel(label: string): string {
  const lower = label.toLowerCase()
  if (lower.includes('v3')) return 'V3'
  if (lower.includes('graph')) return 'GraphNet'
  if (lower.includes('transformer')) return 'Transformer'
  if (lower.includes('mlp')) return 'MLP'
  if (lower.includes('oracle') || lower.includes('role expert')) return 'Oracle'
  return label
}

export function formatParams(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`
  return String(count)
}

export function formatPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  return `${(val * 100).toFixed(digits)}%`
}

export function formatLoss(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  return val.toFixed(4)
}

export function formatDuration(minutes: number | null): string {
  if (minutes === null || !Number.isFinite(minutes)) return '—'
  const wholeMin = Math.floor(minutes)
  const sec = Math.round((minutes - wholeMin) * 60)
  return `${wholeMin}:${String(sec).padStart(2, '0')}`
}

export function formatKVValue(v: string | number | boolean | undefined): string {
  if (v === undefined) return '—'
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  return String(v)
}

export function formatStatNumber(key: NumericStatKey, val: number): string {
  if (key === 'attackspeed') return val.toFixed(3)
  if (key === 'hpregen') return val.toFixed(1)
  if (key === 'armor' || key === 'spellblock' || key === 'attackdamage') {
    return val >= 100 ? Math.round(val).toString() : (Math.round(val * 10) / 10).toString()
  }
  return Math.round(val).toLocaleString()
}

export function formatDelta(key: NumericStatKey, diff: number): string {
  const sign = diff > 0 ? '+' : ''
  if (key === 'attackspeed') return `${sign}${diff.toFixed(3)}`
  if (key === 'hpregen') return `${sign}${diff.toFixed(1)}`
  if (key === 'armor' || key === 'spellblock' || key === 'attackdamage') {
    return `${sign}${Math.round(diff * 10) / 10}`
  }
  return `${sign}${Math.round(diff)}`
}

export function tierClass(tier: ChampionMetaEntry['tier']): string {
  return `tier-${tier.replace('+', 'plus').toLowerCase()}`
}
