import { AlertCircle, AlertTriangle, Ban, CheckCircle2, Crosshair, Shield } from 'lucide-react'
import { useMemo } from 'react'
import type { TranslationDict } from '../i18n/translations'
import {
  ROLE_LABELS,
  type Champion,
  type DraftStep,
  type PickSlot,
  type RoleIndex,
  type Side,
} from '../types/draft'
import {
  analyzeTeamProfile,
  getChampionCombatInfo,
  isRangedChampion,
} from '../utils/draftAnalytics'
import { RoleIcon } from './RoleIcon'

interface TeamPanelProps {
  side: Side
  bans: (Champion | null)[]
  picks: PickSlot[]
  currentStep: DraftStep | null
  availableRoles: number[]
  isHumanSide: boolean
  previewChampion?: Champion | null
  t: TranslationDict
  onRoleChange: (slotIndex: number, role: RoleIndex) => void
}

export function TeamPanel({
  side,
  bans,
  picks,
  currentStep,
  isHumanSide,
  previewChampion,
  t,
  onRoleChange,
}: TeamPanelProps) {
  const isBlue = side === 'blue'
  const teamName = isBlue ? t.blueTeam : t.redTeam
  const isTeamTurn = currentStep?.side === side

  const roleCounts = new Map<RoleIndex, number>()
  for (const slot of picks) {
    if (slot.champion && slot.role !== null) {
      roleCounts.set(slot.role, (roleCounts.get(slot.role) ?? 0) + 1)
    }
  }

  const profile = useMemo(() => analyzeTeamProfile(picks, t), [picks, t])
  const hasPicks = profile.pickCount > 0

  return (
    <aside className={`team-panel ${side} ${isTeamTurn ? 'is-turn' : ''}`}>
      <div className="team-header">
        <div className="team-title-block">
          <span className={`team-beacon ${side}`} />
          <h2>{teamName}</h2>
          <span className="team-tag">{isHumanSide ? t.manual : t.ai}</span>
        </div>

        <div className="role-coverage" title={t.roleCoverage}>
          {([0, 1, 2, 3, 4] as RoleIndex[]).map((r) => {
            const count = roleCounts.get(r) ?? 0
            const stateLabel =
              count === 0 ? t.roleFree : count === 1 ? t.roleAssigned : t.roleDuplicate
            return (
              <span
                key={r}
                className={`cov-dot ${count === 1 ? 'filled' : count > 1 ? 'dup' : ''}`}
                title={`${ROLE_LABELS[r]} ${stateLabel}`}
              >
                <RoleIcon role={r} size={10} />
              </span>
            )
          })}
        </div>
      </div>

      {/* Bans */}
      <div className="bans-section">
        <div className="section-label">
          <span>{t.bans}</span>
          <span className="section-count">{bans.filter(Boolean).length}/5</span>
        </div>
        <div className="bans-row">
          {bans.map((champ, idx) => {
            const isActive =
              currentStep?.side === side &&
              currentStep.phase === 'ban' &&
              currentStep.slotIndex === idx
            const ghost = isActive && !champ ? previewChampion : null

            return (
              <div
                key={idx}
                className={`ban-slot ${isActive ? 'active' : ''} ${champ ? 'filled' : ''} ${ghost ? 'previewing' : ''}`}
                title={champ ? `${t.bannedPrefix} ${champ.name}` : `Ban ${idx + 1}`}
              >
                {champ ? (
                  <>
                    <img src={champ.image_url} alt={champ.name} />
                    <span className="ban-diagonal" />
                    <span className="ban-slash">
                      <Ban size={10} />
                    </span>
                  </>
                ) : ghost ? (
                  <>
                    <img src={ghost.image_url} alt={ghost.name} className="ghost-img" />
                    <span className="ban-preview-reticle">
                      <Crosshair size={11} />
                    </span>
                  </>
                ) : (
                  <span className="ban-empty">{idx + 1}</span>
                )}
              </div>
            )
          })}
        </div>
      </div>

      {/* Picks */}
      <div className="picks-section">
        <div className="section-label">
          <span>{t.picks}</span>
          <span className="section-count">{profile.pickCount}/5</span>
        </div>
        <div className="picks-list">
          {picks.map((slot, idx) => {
            const isActive =
              currentStep?.side === side &&
              currentStep.phase === 'pick' &&
              currentStep.slotIndex === idx

            const ghost = isActive && !slot.champion ? previewChampion : null
            const displayChamp = slot.champion ?? ghost
            const combat = displayChamp ? getChampionCombatInfo(displayChamp) : null
            const dmgSkew =
              combat && combat.magic > combat.attack + 1
                ? 'ap'
                : combat && combat.attack > combat.magic + 1
                  ? 'ad'
                  : 'hyb'

            const isDuplicateRole =
              slot.role !== null && (roleCounts.get(slot.role) ?? 0) > 1

            return (
              <div
                key={idx}
                className={`pick-slot ${side} ${isActive ? 'active' : ''} ${slot.champion ? 'filled' : ''} ${ghost ? 'previewing' : ''}`}
              >
                {displayChamp && (
                  <div className="pick-splash-bg" aria-hidden="true">
                    <img src={displayChamp.splash_url} alt="" loading="lazy" />
                  </div>
                )}

                <div className="pick-avatar">
                  {displayChamp ? (
                    <img src={displayChamp.image_url} alt={displayChamp.name} />
                  ) : (
                    <span className="pick-index">
                      {isBlue ? `B${idx + 1}` : `R${idx + 1}`}
                    </span>
                  )}
                  <span className="pick-order-chip">
                    {isBlue ? `B${idx + 1}` : `R${idx + 1}`}
                  </span>
                </div>

                <div className="pick-info">
                  <div className="pick-name-line">
                    <span className="pick-name">
                      {slot.champion
                        ? slot.champion.name
                        : ghost
                          ? ghost.name
                          : isActive
                            ? t.selecting
                            : '—'}
                    </span>
                    {displayChamp && (
                      <span className={`dmg-micro-pill ${dmgSkew}`}>
                        {dmgSkew === 'ad' ? 'AD' : dmgSkew === 'ap' ? 'AP' : 'HYB'}
                      </span>
                    )}
                  </div>
                  <div className="pick-tags">
                    {slot.champion
                      ? `${slot.champion.tags.join(' · ')} · ${
                          isRangedChampion(slot.champion) ? t.rangedLabel : t.meleeLabel
                        }`
                      : ghost
                        ? `${t.selecting} · ${ghost.tags.join(' · ')} · ${
                            isRangedChampion(ghost) ? t.rangedLabel : t.meleeLabel
                          }`
                        : t.freeSlot}
                  </div>
                </div>

                {slot.champion && slot.role !== null && (
                  <div className="role-control-wrap">
                    {isDuplicateRole && (
                      <span className="role-dup-warn" title={t.roleDuplicate}>
                        <AlertCircle size={13} />
                      </span>
                    )}
                    <label className={`role-pill ${isDuplicateRole ? 'dup' : ''}`}>
                      <RoleIcon role={slot.role} size={11} />
                      <select
                        className="role-select-clean"
                        value={slot.role}
                        onChange={(e) =>
                          onRoleChange(idx, Number(e.target.value) as RoleIndex)
                        }
                        aria-label="Role"
                      >
                        {([0, 1, 2, 3, 4] as RoleIndex[]).map((r) => (
                          <option key={r} value={r}>
                            {ROLE_LABELS[r]}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>

      {/* Always-symmetric Team Damage Mix & Tactical Alerts Footer */}
      <div className={`team-telemetry-foot ${hasPicks ? '' : 'is-empty'}`}>
        <div className="dmg-mix-head">
          <span className="dmg-ad-txt">
            {t.adShort} {hasPicks ? `${profile.physicalPct}%` : '—'}
          </span>
          <span className="dmg-meta-mid">
            <Shield size={10} /> {profile.frontlineCount} {t.frontlineShort} ·{' '}
            {profile.rangedCount} {t.rangedShort}
          </span>
          <span className="dmg-ap-txt">
            {hasPicks ? `${profile.magicPct}%` : '—'} {t.apShort}
          </span>
        </div>
        <div className="dmg-mix-track">
          {hasPicks && (
            <>
              <div
                className="dmg-mix-ad"
                style={{ width: `${profile.physicalPct}%` }}
              />
              <div
                className="dmg-mix-ap"
                style={{ width: `${profile.magicPct}%` }}
              />
            </>
          )}
        </div>
        <div className="team-alerts-row">
          {profile.alerts.length > 0 ? (
            profile.alerts.slice(0, 2).map((al) => (
              <span key={al.id} className={`tactical-chip ${al.tone}`}>
                {al.tone === 'warn' ? (
                  <AlertTriangle size={10} />
                ) : (
                  <CheckCircle2 size={10} />
                )}
                <span>{al.label}</span>
              </span>
            ))
          ) : (
            <span className="tactical-chip placeholder">
              <span>
                {t.picks} {profile.pickCount}/5
              </span>
            </span>
          )}
        </div>
      </div>
    </aside>
  )
}
