import type {
  AuthConfig,
  AuthResponse,
  CreateDraftPayload,
  DraftListResponse,
  ImportDraftsResponse,
  NormalizedSavedDraft,
  UserPreferences,
} from '../types/auth'
import type {
  Champion,
  ChampionsMetaResponse,
  ModelInfo,
  PredictionResponse,
  SavedDraft,
} from '../types/draft'
import type { ModelsOverviewResponse } from '../types/models'

const API_BASE = import.meta.env.VITE_API_URL || '/api'

export class ApiError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(detail || `API ${status}`)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

function parseErrorDetail(raw: string, status: number, statusText: string): string {
  const trimmed = raw.trim()
  if (trimmed) {
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed && typeof parsed === 'object' && 'detail' in parsed) {
        const detail = (parsed as { detail: unknown }).detail
        if (typeof detail === 'string' && detail.trim()) {
          return detail
        }
        if (Array.isArray(detail) && detail.length > 0) {
          const messages = detail
            .map((item) => {
              if (typeof item === 'string') return item
              if (item && typeof item === 'object' && 'msg' in item) {
                const msg = String((item as { msg: unknown }).msg ?? '').replace(
                  /^Value error,\s*/i,
                  ''
                )
                const loc = Array.isArray((item as { loc?: unknown }).loc)
                  ? (item as { loc: unknown[] }).loc
                      .filter((part) => part !== 'body')
                      .join('.')
                  : ''
                return loc ? `${loc}: ${msg}` : msg
              }
              return ''
            })
            .filter(Boolean)
          if (messages.length > 0) return messages.join('; ')
        }
      }
    } catch {
      // Non-JSON error body; fall back to plain text below.
    }
    return trimmed
  }
  return statusText || `HTTP ${status}`
}

export interface ChampionsResponse {
  version: string
  count: number
  champions: Champion[]
}

export interface PredictPayload {
  model_id: number
  current_blue_picks: string[]
  current_blue_bans: string[]
  current_red_picks: string[]
  current_red_bans: string[]
  blue_roles_available: number[]
  red_roles_available: number[]
  blue_pick_roles?: (number | null)[]
  red_pick_roles?: (number | null)[]
  target_role?: number | null
  otp_penalty?: number
  wr_boost?: number
  step: number
  next_phase: number
  next_side: number
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (init?.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: 'include',
    ...init,
    headers,
  })
  if (!res.ok) {
    const raw = await res.text()
    throw new ApiError(res.status, parseErrorDetail(raw, res.status, res.statusText))
  }
  if (res.status === 204) {
    return undefined as T
  }
  return res.json() as Promise<T>
}

export interface HealthResponse {
  status: string
  device: string
  models: ModelInfo[]
}

export function getHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/health')
}

export function getModels(): Promise<ModelInfo[]> {
  return fetchJson<ModelInfo[]>('/models')
}

export function getModelsOverview(): Promise<ModelsOverviewResponse> {
  return fetchJson<ModelsOverviewResponse>('/models/overview')
}

export function getChampions(locale: 'fr_FR' | 'en_US' = 'en_US'): Promise<ChampionsResponse> {
  return fetchJson<ChampionsResponse>(`/champions?locale=${locale}`)
}

export function getChampionsMeta(region = 'ALL'): Promise<ChampionsMetaResponse> {
  return fetchJson<ChampionsMetaResponse>(
    `/champions/meta?region=${encodeURIComponent(region)}`
  )
}

export function predictDraft(payload: PredictPayload): Promise<PredictionResponse> {
  return fetchJson<PredictionResponse>('/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function getAuthConfig(): Promise<AuthConfig> {
  return fetchJson<AuthConfig>('/auth/config')
}

export function getMe(): Promise<AuthResponse> {
  return fetchJson<AuthResponse>('/auth/me')
}

export function registerUser(payload: {
  email: string
  username: string
  password: string
  invite_code?: string
}): Promise<AuthResponse> {
  return fetchJson<AuthResponse>('/auth/register', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function loginUser(payload: {
  identifier: string
  password: string
}): Promise<AuthResponse> {
  return fetchJson<AuthResponse>('/auth/login', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function logoutUser(): Promise<void> {
  return fetchJson<void>('/auth/logout', { method: 'POST' })
}

export function changePassword(payload: {
  current_password: string
  new_password: string
}): Promise<void> {
  return fetchJson<void>('/auth/change-password', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function deleteAccount(payload: { password: string }): Promise<void> {
  return fetchJson<void>('/auth/me', {
    method: 'DELETE',
    body: JSON.stringify(payload),
  })
}

export function getPreferences(): Promise<UserPreferences> {
  return fetchJson<UserPreferences>('/me/preferences')
}

export function updatePreferences(
  payload: Partial<Pick<UserPreferences, 'lang' | 'theme' | 'selected_model_id'>>
): Promise<UserPreferences> {
  return fetchJson<UserPreferences>('/me/preferences', {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
}

export function listDrafts(params?: {
  limit?: number
  offset?: number
  source?: NonNullable<SavedDraft['source']>
}): Promise<DraftListResponse> {
  const qs = new URLSearchParams()
  if (params?.limit !== undefined) qs.set('limit', String(params.limit))
  if (params?.offset !== undefined) qs.set('offset', String(params.offset))
  if (params?.source !== undefined) qs.set('source', params.source)
  const suffix = qs.size > 0 ? `?${qs.toString()}` : ''
  return fetchJson<DraftListResponse>(`/me/drafts${suffix}`)
}

export function createDraft(payload: CreateDraftPayload): Promise<NormalizedSavedDraft> {
  return fetchJson<NormalizedSavedDraft>('/me/drafts', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function importDrafts(drafts: CreateDraftPayload[]): Promise<ImportDraftsResponse> {
  return fetchJson<ImportDraftsResponse>('/me/drafts/import', {
    method: 'POST',
    body: JSON.stringify({ drafts: drafts.slice(0, 50) }),
  })
}

export function deleteDraft(id: string): Promise<void> {
  return fetchJson<void>(`/me/drafts/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

export function clearDrafts(): Promise<void> {
  return fetchJson<void>('/me/drafts', { method: 'DELETE' })
}
