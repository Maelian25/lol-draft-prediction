import { AnimatePresence, motion } from 'motion/react'
import { ChevronDown, ChevronUp, Shield } from 'lucide-react'
import {
  ROLE_LABELS,
  type Champion,
  type ChampionMetaEntry,
  type DraftStep,
  type PickSlot,
  type RoleIndex,
  type Side,
} from '../../types/draft'
import type { TranslationDict } from '../../i18n/translations'
import { getChampionCombatInfo, type TeamTacticalProfile } from '../../utils/draftAnalytics'
import { RoleIcon } from '../RoleIcon'

const ROLES_LIST: RoleIndex[] = [0, 1, 2, 3, 4]
const SPRING_LOCK = { type: 'spring' as const, stiffness: 420, damping: 32 }

export function getDamageTag(champ: Champion): { label: 'AD' | 'AP' | 'MIX'; cls: string } {
  const info = getChampionCombatInfo(champ)
  if (info.attack >= info.magic + 2) return { label: 'AD', cls: 'ad' }
  if (info.magic >= info.attack + 2) return { label: 'AP', cls: 'ap' }
  return { label: 'MIX', cls: 'mix' }
}

interface TeamColumnProps {
  side: Side
  picks: PickSlot[]
  bans: (Champion | null)[]
  profile: TeamTacticalProfile
  collapsed: boolean
  onToggleCollapsed: () => void
  isAiControlled: boolean
  currentStep: DraftStep | null
  previewChampion: Champion | null
  openRoleMenu: { side: Side; idx: number } | null
  setOpenRoleMenu: (
    updater: (cur: { side: Side; idx: number } | null) => { side: Side; idx: number } | null
  ) => void
  championsMeta: Record<string, ChampionMetaEntry>
  onRoleChange: (side: Side, idx: number, role: RoleIndex) => void
  t: TranslationDict
}

export function TeamColumn({
  side,
  picks,
  bans,
  profile,
  collapsed,
  onToggleCollapsed,
  isAiControlled,
  currentStep,
  previewChampion,
  openRoleMenu,
  setOpenRoleMenu,
  championsMeta,
  onRoleChange,
  t,
}: TeamColumnProps) {
  const isBlue = side === 'blue'
  const roleCounts = new Map<RoleIndex, number>()
  for (const slot of picks) {
    if (slot.champion && slot.role !== null) {
      roleCounts.set(slot.role, (roleCounts.get(slot.role) ?? 0) + 1)
    }
  }

  return (
    <section className={`team-col ${side} ${collapsed ? 'is-collapsed' : ''}`}>
      <header className="team-col-header">
        <button
          type="button"
          className="team-col-toggle"
          onClick={onToggleCollapsed}
          aria-expanded={!collapsed}
        >
          <span className="team-col-title">
            <span className={`team-dot ${side}`} />
            <span>{isBlue ? t.blueTeam : t.redTeam}</span>
          </span>
          <span className="team-col-meta">
            <span className="pill">{isAiControlled ? t.ai : t.manual}</span>
            <span className="team-count-tag">{profile.pickCount}/5</span>
            <span className="team-collapse-icon">
              {collapsed ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
            </span>
          </span>
        </button>
      </header>

      <div className="team-col-body">
        <div className="pick-list">
          {picks.map((slot, idx) => {
            const isSlotActive =
              currentStep?.side === side &&
              currentStep?.phase === 'pick' &&
              currentStep?.slotIndex === idx
            const champ = slot.champion
            const showPreview = !champ && isSlotActive && !!previewChampion
            const displayChamp = champ ?? (showPreview ? previewChampion : null)
            const dmg = champ ? getDamageTag(champ) : null
            const pickCode = `${isBlue ? 'B' : 'R'}${idx + 1}`

            return (
              <div
                key={`${side}-pick-${idx}`}
                className={`pick-slot ${isSlotActive ? `is-active ${side}` : ''} ${
                  showPreview ? 'is-preview' : ''
                }`}
              >
                {displayChamp && (
                  <>
                    <div className={`pick-slot-splash ${showPreview ? 'is-preview' : ''}`}>
                      <img src={displayChamp.splash_url} alt="" />
                    </div>
                    <div className={`pick-slot-scrim ${side}`} />
                  </>
                )}

                {champ ? (
                  <motion.div
                    key={champ.id}
                    className="pick-slot-inner"
                    initial={{ scale: 0.94, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    transition={SPRING_LOCK}
                  >
                    <img src={champ.image_url} alt={champ.name} className="pick-avatar" />
                    <div className="pick-info">
                      <div className="pick-name-row">
                        <span className="pick-name">{champ.name}</span>
                      </div>
                      <div className="pick-sub-row">
                        <div className="role-popover-anchor">
                          <button
                            type="button"
                            className={`role-pill-btn ${
                              openRoleMenu?.side === side && openRoleMenu?.idx === idx
                                ? 'is-open'
                                : ''
                            }`}
                            onClick={() =>
                              setOpenRoleMenu((cur) =>
                                cur?.side === side && cur?.idx === idx ? null : { side, idx }
                              )
                            }
                            aria-label={`${champ.name} role`}
                            aria-expanded={openRoleMenu?.side === side && openRoleMenu?.idx === idx}
                          >
                            <RoleIcon role={slot.role ?? (idx as RoleIndex)} size={11} />
                            <span>{ROLE_LABELS[slot.role ?? (idx as RoleIndex)]}</span>
                            <ChevronDown size={10} />
                          </button>

                          <AnimatePresence>
                            {openRoleMenu?.side === side && openRoleMenu?.idx === idx && (
                              <motion.div
                                className={`role-popover ${isBlue ? 'align-left' : 'align-right'}`}
                                initial={{ opacity: 0, y: 4, scale: 0.96 }}
                                animate={{ opacity: 1, y: 0, scale: 1 }}
                                exit={{ opacity: 0, y: 4, scale: 0.96 }}
                                transition={{ duration: 0.14, ease: [0.22, 1, 0.36, 1] }}
                                role="menu"
                              >
                                {ROLES_LIST.map((r) => {
                                  const current = (slot.role ?? idx) === r
                                  const share = championsMeta[String(champ.id)]?.role_distribution?.[r]
                                  const pct =
                                    share !== undefined && share >= 0.03
                                      ? `${Math.round(share * 100)}%`
                                      : null
                                  const taken = (roleCounts.get(r) ?? 0) > 0 && !current
                                  return (
                                    <button
                                      key={r}
                                      type="button"
                                      role="menuitem"
                                      className={`role-popover-item ${
                                        current ? `is-active ${side}` : ''
                                      }`}
                                      onClick={() => {
                                        onRoleChange(side, idx, r)
                                        setOpenRoleMenu(() => null)
                                      }}
                                    >
                                      <RoleIcon role={r} size={13} />
                                      <span className="role-popover-label">{ROLE_LABELS[r]}</span>
                                      {pct ? (
                                        <span className="role-popover-pct">{pct}</span>
                                      ) : taken ? (
                                        <span className="role-popover-swap">⇄</span>
                                      ) : null}
                                    </button>
                                  )
                                })}
                              </motion.div>
                            )}
                          </AnimatePresence>
                        </div>
                        {dmg && <span className={`dmg-badge ${dmg.cls}`}>{dmg.label}</span>}
                      </div>
                    </div>
                  </motion.div>
                ) : showPreview && previewChampion ? (
                  <div className="pick-slot-inner">
                    <img
                      src={previewChampion.image_url}
                      alt={previewChampion.name}
                      className="pick-avatar is-preview"
                    />
                    <div className="pick-info">
                      <span className="pick-name is-preview">{previewChampion.name}</span>
                      <span className="pick-name is-empty">{t.selecting}</span>
                    </div>
                  </div>
                ) : (
                  <div className="pick-slot-inner">
                    <div className={`pick-empty-code ${side} ${isSlotActive ? 'active' : ''}`}>
                      {pickCode}
                    </div>
                    <span className="pick-name is-empty">
                      {isSlotActive ? t.selecting : t.freeSlot}
                    </span>
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <div className="role-coverage-strip" title={t.roleCoverage}>
          {ROLES_LIST.map((r) => {
            const cnt = roleCounts.get(r) ?? 0
            const cls = cnt > 1 ? 'is-dup' : cnt === 1 ? `is-filled ${side}` : ''
            return (
              <span
                key={r}
                className={`role-cov-item ${cls}`}
                title={`${ROLE_LABELS[r]} — ${
                  cnt > 1 ? t.roleDuplicate : cnt === 1 ? t.roleAssigned : t.roleFree
                }`}
              >
                <RoleIcon role={r} size={13} />
              </span>
            )
          })}
        </div>

        <div className="ban-section">
          <span className="ban-section-label">{t.bans}</span>
          <div className="ban-row">
            {bans.map((banChamp, idx) => {
              const isBanActive =
                currentStep?.side === side &&
                currentStep?.phase === 'ban' &&
                currentStep?.slotIndex === idx
              const showBanPreview = !banChamp && isBanActive && !!previewChampion
              return (
                <div
                  key={`${side}-ban-${idx}`}
                  className={`ban-sq ${isBanActive ? `is-active ${side}` : ''} ${
                    showBanPreview ? 'is-preview' : ''
                  }`}
                  title={
                    banChamp ? `${t.bannedPrefix} ${banChamp.name}` : `${t.banLabel} ${idx + 1}`
                  }
                >
                  {banChamp ? (
                    <motion.div
                      key={banChamp.id}
                      style={{ width: '100%', height: '100%', position: 'relative' }}
                      initial={{ scale: 0.85, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      transition={SPRING_LOCK}
                    >
                      <img src={banChamp.image_url} alt={banChamp.name} />
                      <span className="ban-sq-slash" />
                    </motion.div>
                  ) : showBanPreview && previewChampion ? (
                    <img src={previewChampion.image_url} alt={previewChampion.name} />
                  ) : (
                    <span className="ban-sq-num">{idx + 1}</span>
                  )}
                </div>
              )
            })}
          </div>
        </div>

        {profile.pickCount > 0 && (
          <div className="team-telemetry">
            <div className="dmg-bar-head">
              <span>
                {profile.physicalPct}% {t.adShort} · {profile.magicPct}% {t.apShort}
              </span>
              <span className="dmg-bar-front">
                <Shield size={11} />
                {profile.frontlineCount}
              </span>
            </div>
            <div className="dmg-bar-track">
              <div className="dmg-bar-ad" style={{ width: `${profile.physicalPct}%` }} />
              <div className="dmg-bar-ap" style={{ width: `${profile.magicPct}%` }} />
            </div>
            {profile.alerts.length > 0 && (
              <div className="team-alerts">
                {profile.alerts.map((al) => (
                  <span key={al.id} className={`team-alert-pill ${al.tone}`}>
                    {al.label}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  )
}
