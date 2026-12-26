import type { TranslationDict } from '../i18n/translations'
import type { Champion, ChampionInfo, PickSlot } from '../types/draft'

/**
 * Normalize a champion's Attack / Magic / Defense / Difficulty scores (1..10).
 * Some newer Data Dragon entries (e.g., Akshan) ship with 0/0/0/0 in Riot's JSON,
 * so we synthesize accurate fallbacks from tags.
 */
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

  const baseHp = s?.hp ?? 0
  const hpPl = s?.hpperlevel ?? 0
  const hp = baseHp + hpPl * g

  const baseMp = s?.mp ?? 0
  const mpPl = s?.mpperlevel ?? 0
  const mp = baseMp + mpPl * g

  const baseArm = s?.armor ?? 0
  const armPl = s?.armorperlevel ?? 0
  const armor = baseArm + armPl * g

  const baseMr = s?.spellblock ?? 0
  const mrPl = s?.spellblockperlevel ?? 0
  const spellblock = baseMr + mrPl * g

  const baseHpr = s?.hpregen ?? 0
  const hprPl = s?.hpregenperlevel ?? 0
  const hpregen = baseHpr + hprPl * g

  const baseAd = s?.attackdamage ?? 0
  const adPl = s?.attackdamageperlevel ?? 0
  const attackdamage = baseAd + adPl * g

  const baseAs = s?.attackspeed ?? 0.625
  const asPl = s?.attackspeedperlevel ?? 0
  const attackspeed = baseAs * (1 + (asPl / 100) * g)

  const movespeed = s?.movespeed ?? 0
  const attackrange = s?.attackrange ?? 0

  const ehpPhysical = hp * (1 + armor / 100)
  const ehpMagical = hp * (1 + spellblock / 100)

  return {
    hp,
    hpPerLevel: hpPl,
    mp,
    mpPerLevel: mpPl,
    armor,
    armorPerLevel: armPl,
    spellblock,
    spellblockPerLevel: mrPl,
    hpregen,
    hpregenPerLevel: hprPl,
    attackdamage,
    attackspeed,
    attackspeedPerLevel: asPl,
    movespeed,
    attackrange,
    ehpPhysical,
    ehpMagical,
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

/* ---- Shared UI Formatters (single source of truth across pages & boards) ---- */

export function shortModelLabel(label: string): string {
  const lower = label.toLowerCase()
  if (lower.includes('v3')) return 'V3'
  if (lower.includes('graph')) return 'GraphNet'
  if (lower.includes('transformer')) return 'Transformer'
  if (lower.includes('mlp')) return 'MLP'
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
