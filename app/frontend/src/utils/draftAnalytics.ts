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
