export type Side = 'blue' | 'red'
export type Phase = 'ban' | 'pick'
export type RoleIndex = 0 | 1 | 2 | 3 | 4
export type DraftMode = 'solo' | 'vs_ai_blue' | 'vs_ai_red' | 'ai_vs_ai'
export type SeriesFormat = 'bo1' | 'bo3' | 'bo5'

export interface FearlessGameRecord {
  gameNumber: number
  bluePickIds: number[]
  redPickIds: number[]
  blueWinrate: number
}

export const ROLE_LABELS: Record<RoleIndex, string> = {
  0: 'TOP',
  1: 'JUNGLE',
  2: 'MID',
  3: 'BOT',
  4: 'SUP',
}

export interface ChampionInfo {
  attack: number
  defense: number
  magic: number
  difficulty: number
}

export interface ChampionStats {
  hp: number
  hpperlevel?: number
  mp?: number
  mpperlevel?: number
  armor: number
  armorperlevel?: number
  spellblock: number
  spellblockperlevel?: number
  hpregen?: number
  hpregenperlevel?: number
  mpregen?: number
  mpregenperlevel?: number
  movespeed: number
  attackrange: number
  attackdamage: number
  attackdamageperlevel?: number
  attackspeed?: number
  attackspeedperlevel?: number
}

export interface ChampionPairStat {
  champion_id: number
  winrate: number
  games: number
}

export interface ChampionMetaEntry {
  games: number
  wins: number
  bans: number
  winrate: number
  pickrate: number
  banrate: number
  presence: number
  blue_games: number
  blue_winrate: number | null
  red_games: number
  red_winrate: number | null
  role_distribution: number[]
  primary_role: RoleIndex | null
  tier: 'S+' | 'S' | 'A' | 'B' | 'C'
  synergies: ChampionPairStat[]
  counters: ChampionPairStat[]
}

export interface ChampionsMetaResponse {
  region: string
  available_regions: string[]
  total_matches: number
  champions: Record<string, ChampionMetaEntry>
}

export interface Champion {
  id: number
  key: string
  name: string
  title: string
  blurb?: string
  partype?: string
  tags: string[]
  info?: ChampionInfo
  stats?: ChampionStats
  image_url: string
  loading_url: string
  splash_url: string
}

export interface ModelInfo {
  id: number
  key: string
  name: string
  label: string
  weights_loaded: boolean
  weights_source: string
}

export interface ChampionRecommendation {
  champion_id: number
  probability: number
}

export interface DraftScores {
  blue_synergy: number | null
  red_synergy: number | null
  counter_score: number | null
}

export interface PredictionResponse {
  top_champions: number[]
  recommendations: ChampionRecommendation[]
  top_roles: RoleIndex
  role_probabilities: number[]
  winrate: number
  blue_winrate: number
  red_winrate: number
  weights_loaded: boolean
  draft_scores?: DraftScores
}

export interface DraftStep {
  step: number
  side: Side
  phase: Phase
  slotIndex: number
  label: string
}

export interface WinratePoint {
  step: number
  label: string
  blueWinrate: number
  champion?: Champion
  side?: Side
  phase?: Phase
}

/**
 * Exact 20-step Tournament Draft order matching src/analysis/dataset_analysis.py:
 * - Ban Phase 1 (0..5): B1, R1, B2, R2, B3, R3
 * - Pick Phase 1 (6..11): B1, R1, R2, B2, B3, R3
 * - Ban Phase 2 (12..15): R4, B4, R5, B5
 * - Pick Phase 2 (16..19): R4, B4, B5, R5
 */
export const DRAFT_SEQUENCE: DraftStep[] = [
  { step: 0, side: 'blue', phase: 'ban', slotIndex: 0, label: 'B Ban 1' },
  { step: 1, side: 'red', phase: 'ban', slotIndex: 0, label: 'R Ban 1' },
  { step: 2, side: 'blue', phase: 'ban', slotIndex: 1, label: 'B Ban 2' },
  { step: 3, side: 'red', phase: 'ban', slotIndex: 1, label: 'R Ban 2' },
  { step: 4, side: 'blue', phase: 'ban', slotIndex: 2, label: 'B Ban 3' },
  { step: 5, side: 'red', phase: 'ban', slotIndex: 2, label: 'R Ban 3' },

  { step: 6, side: 'blue', phase: 'pick', slotIndex: 0, label: 'B1' },
  { step: 7, side: 'red', phase: 'pick', slotIndex: 0, label: 'R1' },
  { step: 8, side: 'red', phase: 'pick', slotIndex: 1, label: 'R2' },
  { step: 9, side: 'blue', phase: 'pick', slotIndex: 1, label: 'B2' },
  { step: 10, side: 'blue', phase: 'pick', slotIndex: 2, label: 'B3' },
  { step: 11, side: 'red', phase: 'pick', slotIndex: 2, label: 'R3' },

  { step: 12, side: 'red', phase: 'ban', slotIndex: 3, label: 'R Ban 4' },
  { step: 13, side: 'blue', phase: 'ban', slotIndex: 3, label: 'B Ban 4' },
  { step: 14, side: 'red', phase: 'ban', slotIndex: 4, label: 'R Ban 5' },
  { step: 15, side: 'blue', phase: 'ban', slotIndex: 4, label: 'B Ban 5' },

  { step: 16, side: 'red', phase: 'pick', slotIndex: 3, label: 'R4' },
  { step: 17, side: 'blue', phase: 'pick', slotIndex: 3, label: 'B4' },
  { step: 18, side: 'blue', phase: 'pick', slotIndex: 4, label: 'B5' },
  { step: 19, side: 'red', phase: 'pick', slotIndex: 4, label: 'R5' },
]

export interface PickSlot {
  champion: Champion | null
  role: RoleIndex | null
}

export interface DraftState {
  step: number
  blueBans: (Champion | null)[]
  redBans: (Champion | null)[]
  bluePicks: PickSlot[]
  redPicks: PickSlot[]
}

export interface SavedDraft {
  id: string
  createdAt: string
  modelLabel: string
  blueWinrate: number
  source?: 'live' | 'arena_ai' | 'arena_sim' | 'arena_friend'
  result?: 'blue_win' | 'red_win' | 'even'
  draft: DraftState
  winrateHistory: WinratePoint[]
}
