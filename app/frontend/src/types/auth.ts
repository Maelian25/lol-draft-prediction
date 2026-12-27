import type { Phase, RoleIndex, SavedDraft, Side } from './draft'

export interface AuthUser {
  id: string
  email: string
  username: string
  created_at: string
  last_login_at: string | null
}

export interface UserPreferences {
  lang: 'fr' | 'en'
  theme: 'dark' | 'light'
  selected_model_id: number
  updated_at: string
}

export interface AuthResponse {
  user: AuthUser
  preferences: UserPreferences
}

export interface AuthConfig {
  registration_mode: 'open' | 'invite'
}

export interface NormalizedPickSlot {
  champion_id: number | null
  role: RoleIndex | null
}

export interface NormalizedDraftState {
  step: number
  blue_bans: (number | null)[]
  red_bans: (number | null)[]
  blue_picks: NormalizedPickSlot[]
  red_picks: NormalizedPickSlot[]
}

export interface NormalizedWinratePoint {
  step: number
  label: string
  blue_winrate: number
  champion_id?: number | null
  side?: Side | null
  phase?: Phase | null
}

export interface NormalizedSavedDraft {
  id: string
  client_id: string | null
  source: NonNullable<SavedDraft['source']>
  model_label: string
  blue_winrate: number
  result: SavedDraft['result'] | null
  draft_json: NormalizedDraftState
  winrate_history_json: NormalizedWinratePoint[]
  created_at: string
}

export interface CreateDraftPayload {
  client_id?: string | null
  source: NonNullable<SavedDraft['source']>
  model_label: string
  blue_winrate: number
  result?: SavedDraft['result'] | null
  draft_json: NormalizedDraftState
  winrate_history_json: NormalizedWinratePoint[]
  created_at?: string | null
}

export interface DraftListResponse {
  items: NormalizedSavedDraft[]
  total: number
}

export interface ImportDraftsResponse {
  imported: number
  skipped: number
  skipped_limit: number
  total: number
}
