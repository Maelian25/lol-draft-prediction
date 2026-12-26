import type {
  Champion,
  ChampionsMetaResponse,
  ModelInfo,
  PredictionResponse,
} from '../types/draft'
import type { ModelsOverviewResponse } from '../types/models'

const API_BASE = import.meta.env.VITE_API_URL || '/api'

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
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(`API ${res.status}: ${detail}`)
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
