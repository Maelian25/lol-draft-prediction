import { Ban } from 'lucide-react'
import {
  ROLE_LABELS,
  type Champion,
  type DraftStep,
  type PickSlot,
  type RoleIndex,
  type Side,
} from '../types/draft'

interface TeamPanelProps {
  side: Side
  bans: (Champion | null)[]
  picks: PickSlot[]
  currentStep: DraftStep | null
  availableRoles: number[] // length 5: 1=available, 0=taken
  onRoleChange: (slotIndex: number, role: RoleIndex) => void
}

export function TeamPanel({
  side,
  bans,
  picks,
  currentStep,
  onRoleChange,
}: TeamPanelProps) {
  const isBlue = side === 'blue'
  const teamName = isBlue ? 'BLUE TEAM' : 'RED TEAM'

  return (
    <aside className={`team-panel ${side}`}>
      <div className="team-header">
        <h2>{teamName}</h2>
        <span className="team-tag">{isBlue ? 'FIRST PICK' : 'COUNTER PICK'}</span>
      </div>

      {/* Bans */}
      <div className="bans-section">
        <div className="section-label">BANS</div>
        <div className="bans-row">
          {bans.map((champ, idx) => {
            const isActive =
              currentStep?.side === side &&
              currentStep.phase === 'ban' &&
              currentStep.slotIndex === idx

            return (
              <div
                key={idx}
                className={`ban-slot ${isActive ? 'active' : ''} ${champ ? 'filled' : ''}`}
                title={champ ? `Banni : ${champ.name}` : `Ban ${idx + 1}`}
              >
                {champ ? (
                  <>
                    <img src={champ.image_url} alt={champ.name} />
                    <span className="ban-slash">
                      <Ban size={14} />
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
        <div className="section-label">PICKS</div>
        <div className="picks-list">
          {picks.map((slot, idx) => {
            const isActive =
              currentStep?.side === side &&
              currentStep.phase === 'pick' &&
              currentStep.slotIndex === idx

            return (
              <div
                key={idx}
                className={`pick-slot ${isActive ? 'active' : ''} ${slot.champion ? 'filled' : ''}`}
              >
                <div className="pick-avatar">
                  {slot.champion ? (
                    <img src={slot.champion.image_url} alt={slot.champion.name} />
                  ) : (
                    <span className="pick-index">{isBlue ? `B${idx + 1}` : `R${idx + 1}`}</span>
                  )}
                </div>

                <div className="pick-info">
                  <div className="pick-name">
                    {slot.champion
                      ? slot.champion.name
                      : isActive
                        ? 'Sélection en cours...'
                        : 'En attente'}
                  </div>
                  {slot.champion && (
                    <div className="pick-tags">{slot.champion.tags.join(' • ')}</div>
                  )}
                </div>

                {slot.champion && (
                  <select
                    className="role-select"
                    value={slot.role ?? ''}
                    onChange={(e) =>
                      onRoleChange(idx, Number(e.target.value) as RoleIndex)
                    }
                    title="Rôle assigné"
                  >
                    {([0, 1, 2, 3, 4] as RoleIndex[]).map((r) => (
                      <option key={r} value={r}>
                        {ROLE_LABELS[r]}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )
          })}
        </div>
      </div>
    </aside>
  )
}
