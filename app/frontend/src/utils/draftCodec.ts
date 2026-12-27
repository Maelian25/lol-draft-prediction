import type {
  CreateDraftPayload,
  NormalizedPickSlot,
  NormalizedSavedDraft,
} from '../types/auth'
import type { Champion, PickSlot, SavedDraft } from '../types/draft'

function normalizeChampId(id: number | null | undefined): number | null {
  return typeof id === 'number' && Number.isInteger(id) && id >= 1 ? id : null
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) return 0.5
  return Math.min(1, Math.max(0, value))
}

export function dehydrateDraft(saved: SavedDraft): CreateDraftPayload {
  const mapBans = (bans: (Champion | null)[]): (number | null)[] =>
    Array.from({ length: 5 }, (_, i) => normalizeChampId(bans[i]?.id))

  const mapPicks = (picks: PickSlot[]): NormalizedPickSlot[] =>
    Array.from({ length: 5 }, (_, i) => ({
      champion_id: normalizeChampId(picks[i]?.champion?.id),
      role: picks[i]?.role ?? null,
    }))

  return {
    client_id: saved.id.slice(0, 64) || null,
    source: saved.source ?? 'live',
    model_label: (saved.modelLabel.trim() || 'Model').slice(0, 64),
    blue_winrate: clampUnit(saved.blueWinrate),
    result: saved.result ?? null,
    draft_json: {
      step: Math.min(20, Math.max(0, Math.trunc(saved.draft.step))),
      blue_bans: mapBans(saved.draft.blueBans),
      red_bans: mapBans(saved.draft.redBans),
      blue_picks: mapPicks(saved.draft.bluePicks),
      red_picks: mapPicks(saved.draft.redPicks),
    },
    winrate_history_json: saved.winrateHistory.slice(0, 20).map((p, idx) => ({
      step: Math.min(20, Math.max(1, Math.trunc(p.step || idx + 1))),
      label: p.label.slice(0, 48),
      blue_winrate: clampUnit(p.blueWinrate),
      champion_id: normalizeChampId(p.champion?.id),
      side: p.side ?? null,
      phase: p.phase ?? null,
    })),
    created_at: saved.createdAt || null,
  }
}

export function hydrateDraft(
  dto: NormalizedSavedDraft,
  championsById: Map<number, Champion>
): SavedDraft {
  const resolveChamp = (id: number | null | undefined): Champion | null =>
    id !== null && id !== undefined ? (championsById.get(id) ?? null) : null

  const mapBans = (ids: (number | null)[]): (Champion | null)[] =>
    Array.from({ length: 5 }, (_, i) => resolveChamp(ids[i] ?? null))

  const mapPicks = (slots: NormalizedPickSlot[]): PickSlot[] =>
    Array.from({ length: 5 }, (_, i) => ({
      champion: resolveChamp(slots[i]?.champion_id ?? null),
      role: slots[i]?.role ?? null,
    }))

  return {
    id: dto.id,
    createdAt: dto.created_at,
    modelLabel: dto.model_label,
    blueWinrate: dto.blue_winrate,
    source: dto.source,
    result: dto.result ?? undefined,
    draft: {
      step: dto.draft_json.step,
      blueBans: mapBans(dto.draft_json.blue_bans),
      redBans: mapBans(dto.draft_json.red_bans),
      bluePicks: mapPicks(dto.draft_json.blue_picks),
      redPicks: mapPicks(dto.draft_json.red_picks),
    },
    winrateHistory: (dto.winrate_history_json ?? []).map((p) => {
      const champ = resolveChamp(p.champion_id)
      return {
        step: p.step,
        label: p.label,
        blueWinrate: p.blue_winrate,
        ...(champ ? { champion: champ } : {}),
        ...(p.side ? { side: p.side } : {}),
        ...(p.phase ? { phase: p.phase } : {}),
      }
    }),
  }
}
