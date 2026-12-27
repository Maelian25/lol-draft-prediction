import { motion } from 'motion/react'
import {
  ChevronDown,
  ChevronUp,
  Cloud,
  Download,
  ExternalLink,
  Eye,
  HardDrive,
  KeyRound,
  Lock,
  LogOut,
  Mail,
  Moon,
  Search,
  Shield,
  Sun,
  Trash2,
  Upload,
  User,
  X,
} from 'lucide-react'
import { type FormEvent, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ApiError } from '../api/client'
import { RoleIcon } from '../components/RoleIcon'
import { useAuth } from '../context/AuthContext'
import { useDraft } from '../context/DraftContext'
import type { Lang, TranslationDict } from '../i18n/translations'
import { ROLE_LABELS, type PickSlot, type SavedDraft } from '../types/draft'
import { downloadJson, shortModelLabel } from '../utils/draftAnalytics'

type SourceFilter = 'all' | 'live' | 'arena_ai' | 'arena_sim' | 'arena_friend'
type DraftSource = Exclude<SourceFilter, 'all'>
type HistorySort = 'newest' | 'oldest' | 'blue_wr' | 'red_wr'
type AuthTab = 'login' | 'register'

const USERNAME_RE = /^[A-Za-z0-9_-]{3,32}$/

const SOURCE_TONE: Record<DraftSource, string> = {
  live: '',
  arena_ai: 'blue',
  arena_sim: 'gold',
  arena_friend: 'good',
}

function getDraftSource(d: SavedDraft): DraftSource {
  return d.source ?? 'live'
}

function getAllChampNames(d: SavedDraft): string[] {
  const names: string[] = []
  for (const p of d.draft.bluePicks) if (p.champion) names.push(p.champion.name)
  for (const p of d.draft.redPicks) if (p.champion) names.push(p.champion.name)
  for (const b of d.draft.blueBans) if (b) names.push(b.name)
  for (const b of d.draft.redBans) if (b) names.push(b.name)
  return names
}

function formatAuthError(err: unknown, t: TranslationDict): string {
  if (err instanceof ApiError) {
    if (err.status === 401) return t.authErrorInvalidCredentials
    if (err.status === 429) return t.authErrorRateLimit
    if (err.detail) return err.detail
  }
  return t.authErrorGeneric
}

function TeamPickStrip({
  picks,
  label,
  isRed = false,
}: {
  picks: PickSlot[]
  label: string
  isRed?: boolean
}) {
  return (
    <div className={`ac-team-strip ${isRed ? 'red' : ''}`} aria-label={label}>
      {picks.map((slot, idx) =>
        slot.champion ? (
          <span
            key={idx}
            className="ac-pick-chip"
            title={
              slot.role !== null
                ? `${slot.champion.name} · ${ROLE_LABELS[slot.role]}`
                : slot.champion.name
            }
          >
            <img
              src={slot.champion.image_url}
              alt={slot.champion.name}
              loading="lazy"
            />
            {slot.role !== null && (
              <span className="ac-pick-role-dot">
                <RoleIcon role={slot.role} size={9} />
              </span>
            )}
          </span>
        ) : (
          <span key={idx} className="ac-pick-empty" />
        )
      )}
    </div>
  )
}

interface SavedDraftCardProps {
  entry: SavedDraft
  sourceText: string
  lang: Lang
  t: TranslationDict
  onOpenInDraft: (entry: SavedDraft) => void
  onOpenSummary: (entry: SavedDraft) => void
  onDelete: (id: string) => void
}

function SavedDraftCard({
  entry,
  sourceText,
  lang,
  t,
  onOpenInDraft,
  onOpenSummary,
  onDelete,
}: SavedDraftCardProps) {
  const src = getDraftSource(entry)
  const bluePct = Math.round(entry.blueWinrate * 1000) / 10
  const redPct = Number((100 - bluePct).toFixed(1))

  const dateObj = new Date(entry.createdAt)
  const formattedDate = Number.isNaN(dateObj.getTime())
    ? entry.createdAt
    : dateObj.toLocaleString(lang === 'fr' ? 'fr-FR' : 'en-US', {
        day: '2-digit',
        month: 'short',
        hour: '2-digit',
        minute: '2-digit',
      })

  return (
    <article className="ac-draft-card">
      <div className="ac-draft-top">
        <div className="ac-draft-meta">
          <span>{formattedDate}</span>
          <span className={`pill ${SOURCE_TONE[src]}`}>{sourceText}</span>
          <span className="pill mono">{shortModelLabel(entry.modelLabel)}</span>
          <span className="mono" style={{ fontSize: '0.7rem' }}>
            {entry.draft.step} {t.stepsCount}
          </span>
        </div>

        <div className="ac-wr-readout">
          <span className="blue-txt">{bluePct.toFixed(1)}%</span>
          <div className="ac-wr-mini-track" aria-hidden="true">
            <div
              className="ac-wr-mini-blue"
              style={{ width: `${Math.min(100, Math.max(0, bluePct))}%` }}
            />
          </div>
          <span className="red-txt">{redPct.toFixed(1)}%</span>
        </div>
      </div>

      <div className="ac-teams-row">
        <TeamPickStrip picks={entry.draft.bluePicks} label={t.blueTeam} />
        <span className="ac-vs-label">VS</span>
        <TeamPickStrip picks={entry.draft.redPicks} label={t.redTeam} isRed />
      </div>

      <div className="ac-draft-actions">
        <div className="ac-draft-btn-group">
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => onOpenInDraft(entry)}
          >
            <ExternalLink size={13} />
            <span>{t.accountLoadLive}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onOpenSummary(entry)}
          >
            <Eye size={13} />
            <span>{t.summary}</span>
          </button>
        </div>

        <button
          type="button"
          className="btn btn-sm btn-ghost"
          onClick={() => onDelete(entry.id)}
          aria-label={lang === 'fr' ? 'Supprimer' : 'Delete'}
        >
          <Trash2 size={13} />
          <span>{lang === 'fr' ? 'Supprimer' : 'Delete'}</span>
        </button>
      </div>
    </article>
  )
}

export function AccountPage() {
  const navigate = useNavigate()
  const {
    user,
    registrationMode,
    authLoading,
    login,
    register,
    logout,
    changePassword,
    deleteAccount,
  } = useAuth()
  const {
    t,
    lang,
    setLang,
    theme,
    toggleTheme,
    models,
    selectedModelId,
    setSelectedModelId,
    savedDrafts,
    loadSavedDraft,
    deleteSavedDraft,
    clearSavedDrafts,
    localDraftCount,
    importLocalDrafts,
    isAccountSynced,
    setShowSummary,
  } = useDraft()

  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all')
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState<HistorySort>('newest')
  const [confirmClear, setConfirmClear] = useState(false)

  // Logged-out auth form state
  const [authTab, setAuthTab] = useState<AuthTab>('login')
  const [identifier, setIdentifier] = useState('')
  const [email, setEmail] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [inviteCode, setInviteCode] = useState('')
  const [authSubmitting, setAuthSubmitting] = useState(false)
  const [authError, setAuthError] = useState<string | null>(null)

  // Logged-in account actions state
  const [loggingOut, setLoggingOut] = useState(false)
  const [importing, setImporting] = useState(false)
  const [securityOpen, setSecurityOpen] = useState(false)

  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [pwSubmitting, setPwSubmitting] = useState(false)
  const [pwError, setPwError] = useState<string | null>(null)
  const [pwSuccess, setPwSuccess] = useState(false)

  const [deletePassword, setDeletePassword] = useState('')
  const [deleteSubmitting, setDeleteSubmitting] = useState(false)
  const [deleteError, setDeleteError] = useState<string | null>(null)

  const switchAuthTab = (next: AuthTab) => {
    setAuthTab(next)
    setPassword('')
    setInviteCode('')
    setAuthError(null)
  }

  const toggleSecurity = () => {
    setSecurityOpen((open) => {
      if (open) {
        setCurrentPassword('')
        setNewPassword('')
        setDeletePassword('')
        setPwError(null)
        setPwSuccess(false)
        setDeleteError(null)
      }
      return !open
    })
  }

  const handleAuthSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (authSubmitting) return
    setAuthError(null)

    const pwSnapshot = password
    setPassword('')

    if (authTab === 'login') {
      const ident = identifier.trim()
      if (!ident || !pwSnapshot) {
        setAuthError(t.authErrorInvalidCredentials)
        return
      }
      setAuthSubmitting(true)
      try {
        await login(ident, pwSnapshot)
        setIdentifier('')
      } catch (err) {
        setAuthError(formatAuthError(err, t))
      } finally {
        setAuthSubmitting(false)
      }
      return
    }

    const trimmedEmail = email.trim()
    const trimmedUser = username.trim()
    const trimmedInvite = inviteCode.trim()

    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setAuthError(t.authErrorEmailInvalid)
      return
    }
    if (!USERNAME_RE.test(trimmedUser)) {
      setAuthError(t.authUsernameHint)
      return
    }
    if (pwSnapshot.length < 10) {
      setAuthError(t.authPasswordHint)
      return
    }
    if (registrationMode === 'invite' && !trimmedInvite) {
      setAuthError(t.authErrorInviteRequired)
      return
    }

    setAuthSubmitting(true)
    try {
      await register(
        trimmedEmail,
        trimmedUser,
        pwSnapshot,
        registrationMode === 'invite' ? trimmedInvite : undefined
      )
      setEmail('')
      setUsername('')
      setInviteCode('')
    } catch (err) {
      setAuthError(formatAuthError(err, t))
    } finally {
      setAuthSubmitting(false)
    }
  }

  const handleLogout = async () => {
    if (loggingOut) return
    setLoggingOut(true)
    setSecurityOpen(false)
    setCurrentPassword('')
    setNewPassword('')
    setDeletePassword('')
    setPwError(null)
    setPwSuccess(false)
    setDeleteError(null)
    try {
      await logout()
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) {
        setAuthError(t.authErrorLogoutFailed)
      }
    } finally {
      setLoggingOut(false)
    }
  }

  const handleImport = async () => {
    if (importing) return
    setImporting(true)
    try {
      await importLocalDrafts()
    } finally {
      setImporting(false)
    }
  }

  const handleChangePassword = async (e: FormEvent) => {
    e.preventDefault()
    if (pwSubmitting) return
    setPwError(null)
    setPwSuccess(false)

    const curSnapshot = currentPassword
    const nextSnapshot = newPassword
    setCurrentPassword('')
    setNewPassword('')

    if (!curSnapshot) {
      setPwError(t.authErrorPasswordRequired)
      return
    }
    if (nextSnapshot.length < 10) {
      setPwError(t.authPasswordHint)
      return
    }

    setPwSubmitting(true)
    try {
      await changePassword(curSnapshot, nextSnapshot)
      setPwSuccess(true)
    } catch (err) {
      setPwError(formatAuthError(err, t))
    } finally {
      setPwSubmitting(false)
    }
  }

  const handleDeleteAccount = async (e: FormEvent) => {
    e.preventDefault()
    if (deleteSubmitting) return
    setDeleteError(null)

    const pwSnapshot = deletePassword
    setDeletePassword('')

    if (!pwSnapshot) {
      setDeleteError(t.authErrorPasswordRequired)
      return
    }

    setDeleteSubmitting(true)
    try {
      await deleteAccount(pwSnapshot)
      setSecurityOpen(false)
      setCurrentPassword('')
      setNewPassword('')
    } catch (err) {
      setDeleteError(formatAuthError(err, t))
    } finally {
      setDeleteSubmitting(false)
    }
  }

  const memberSince = useMemo(() => {
    if (!user?.created_at) return ''
    const d = new Date(user.created_at)
    if (Number.isNaN(d.getTime())) return user.created_at
    return d.toLocaleDateString(lang === 'fr' ? 'fr-FR' : 'en-US', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
    })
  }, [user?.created_at, lang])

  const kpis = useMemo(() => {
    const total = savedDrafts.length
    const arenaCount = savedDrafts.filter((d) => getDraftSource(d) !== 'live').length
    const avgBlueWr =
      total > 0
        ? savedDrafts.reduce((acc, d) => acc + d.blueWinrate, 0) / total
        : null

    const counts = new Map<string, number>()
    for (const d of savedDrafts) {
      counts.set(d.modelLabel, (counts.get(d.modelLabel) ?? 0) + 1)
    }
    let favModel =
      models.find((m) => m.id === selectedModelId)?.label ?? models[0]?.label ?? '—'
    let bestCount = 0
    for (const [label, c] of counts.entries()) {
      if (c > bestCount) {
        bestCount = c
        favModel = label
      }
    }

    return { total, arenaCount, avgBlueWr, favModel: shortModelLabel(favModel) }
  }, [savedDrafts, models, selectedModelId])

  const filteredDrafts = useMemo(() => {
    const q = search.trim().toLowerCase()
    const list = savedDrafts.filter((d) => {
      if (sourceFilter !== 'all' && getDraftSource(d) !== sourceFilter) return false
      return !q || getAllChampNames(d).some((name) => name.toLowerCase().includes(q))
    })

    return [...list].sort((a, b) => {
      if (sortBy === 'newest') return b.createdAt.localeCompare(a.createdAt)
      if (sortBy === 'oldest') return a.createdAt.localeCompare(b.createdAt)
      if (sortBy === 'blue_wr') return b.blueWinrate - a.blueWinrate
      return a.blueWinrate - b.blueWinrate
    })
  }, [savedDrafts, sourceFilter, search, sortBy])

  const sourceLabels: Record<DraftSource, string> = {
    live: t.accountFilterLive,
    arena_ai: t.accountFilterAi,
    arena_sim: t.accountFilterSim,
    arena_friend: t.accountFilterFriend,
  }

  const filterOptions: { id: SourceFilter; label: string }[] = [
    { id: 'all', label: t.accountFilterAll },
    { id: 'live', label: t.accountFilterLive },
    { id: 'arena_ai', label: t.accountFilterAi },
    { id: 'arena_sim', label: t.accountFilterSim },
    { id: 'arena_friend', label: t.accountFilterFriend },
  ]

  const handleClear = () => {
    if (!confirmClear) {
      setConfirmClear(true)
      window.setTimeout(() => setConfirmClear(false), 3500)
      return
    }
    clearSavedDrafts()
    setConfirmClear(false)
  }

  return (
    <div className="page-frame">
      <header className="page-header">
        <div>
          <h1 className="page-title">{t.accountTitle}</h1>
          <p className="page-desc">{t.accountSub}</p>
        </div>
      </header>

      {authLoading ? (
        <section className="ac-profile-card" aria-busy="true">
          <div className="ac-profile-left">
            <div className="ac-avatar" aria-hidden="true">
              <User size={26} />
            </div>
            <div>
              <span className="pg-section-sub">{t.loading}</span>
            </div>
          </div>
        </section>
      ) : user ? (
        <>
          <section className="ac-profile-card">
            <div className="ac-profile-left">
              <div className="ac-avatar ac-avatar-initial" aria-hidden="true">
                {user.username.slice(0, 1).toUpperCase()}
              </div>
              <div style={{ minWidth: 0 }}>
                <div className="ac-profile-title-row">
                  <h2 className="ac-profile-name">{user.username}</h2>
                  {isAccountSynced && (
                    <span className="pill good">
                      <Cloud size={12} />
                      <span>{t.accountSyncedBadge}</span>
                    </span>
                  )}
                </div>
                <p className="ac-profile-note">
                  <span>{user.email}</span>
                  {memberSince && (
                    <>
                      <span className="pg-meta-sep"> · </span>
                      <span>
                        {t.accountMemberSince} {memberSince}
                      </span>
                    </>
                  )}
                </p>
              </div>
            </div>

            <div className="ac-profile-actions">
              <button
                type="button"
                className="btn btn-sm"
                aria-expanded={securityOpen}
                onClick={toggleSecurity}
              >
                <Shield size={14} />
                <span>{t.accountSecurityTitle}</span>
                {securityOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>

              <button
                type="button"
                className="btn btn-sm btn-ghost"
                disabled={loggingOut}
                onClick={handleLogout}
              >
                <LogOut size={14} />
                <span>{t.authLogout}</span>
              </button>
            </div>
          </section>

          {localDraftCount > 0 && (
            <section className="ac-import-banner" role="region" aria-label={t.accountImportBtn}>
              <div className="ac-import-copy">
                <Upload size={16} className="gold-txt" />
                <div>
                  <strong className="ac-import-title">
                    {t.accountImportBanner.replace('{count}', String(localDraftCount))}
                  </strong>
                  <p className="pg-section-sub">{t.accountImportSub}</p>
                </div>
              </div>

              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={importing}
                onClick={handleImport}
              >
                <Upload size={13} />
                <span>{importing ? t.loading : t.accountImportBtn}</span>
              </button>
            </section>
          )}

          {securityOpen && (
            <section className="panel ac-security-panel">
              <div className="ac-security-grid">
                <form className="ac-form-block" onSubmit={handleChangePassword} noValidate>
                  <h3 className="ac-sub-heading">{t.accountChangePasswordBtn}</h3>

                  <label className="ac-field">
                    <span className="ac-field-label">{t.authCurrentPassword}</span>
                    <div className="input-wrap">
                      <Lock size={14} />
                      <input
                        type="password"
                        autoComplete="current-password"
                        value={currentPassword}
                        onChange={(e) => setCurrentPassword(e.target.value)}
                        required
                      />
                    </div>
                  </label>

                  <label className="ac-field">
                    <span className="ac-field-label">{t.authNewPassword}</span>
                    <div className="input-wrap">
                      <KeyRound size={14} />
                      <input
                        type="password"
                        autoComplete="new-password"
                        value={newPassword}
                        onChange={(e) => setNewPassword(e.target.value)}
                        placeholder={t.authPasswordHint}
                        required
                      />
                    </div>
                  </label>

                  {pwError && (
                    <p className="ac-form-msg error" role="alert">
                      {pwError}
                    </p>
                  )}
                  {pwSuccess && (
                    <p className="ac-form-msg success" role="status">
                      {t.accountChangePasswordSuccess}
                    </p>
                  )}

                  <div className="ac-form-actions">
                    <button
                      type="submit"
                      className="btn btn-sm btn-primary"
                      disabled={pwSubmitting}
                    >
                      {pwSubmitting ? t.loading : t.accountChangePasswordBtn}
                    </button>
                  </div>
                </form>

                <form
                  className="ac-form-block ac-danger-block"
                  onSubmit={handleDeleteAccount}
                  noValidate
                >
                  <h3 className="ac-sub-heading red-txt">{t.accountDeleteTitle}</h3>
                  <p className="pg-section-sub">{t.accountDeleteWarning}</p>

                  <label className="ac-field">
                    <span className="ac-field-label">{t.authPassword}</span>
                    <div className="input-wrap">
                      <Lock size={14} />
                      <input
                        type="password"
                        autoComplete="current-password"
                        value={deletePassword}
                        onChange={(e) => setDeletePassword(e.target.value)}
                        required
                      />
                    </div>
                  </label>

                  {deleteError && (
                    <p className="ac-form-msg error" role="alert">
                      {deleteError}
                    </p>
                  )}

                  <div className="ac-form-actions">
                    <button
                      type="submit"
                      className="btn btn-sm btn-red"
                      disabled={deleteSubmitting || deletePassword.length === 0}
                    >
                      <Trash2 size={13} />
                      <span>{deleteSubmitting ? t.loading : t.accountDeleteConfirmBtn}</span>
                    </button>
                  </div>
                </form>
              </div>
            </section>
          )}
        </>
      ) : (
        <section className="ac-auth-card">
          <div className="ac-auth-intro">
            <div className="ac-profile-left">
              <div className="ac-avatar" aria-hidden="true">
                <User size={26} />
              </div>
              <div style={{ minWidth: 0 }}>
                <div className="ac-profile-title-row">
                  <h2 className="ac-profile-name">
                    {lang === 'fr' ? 'Analyste DraftPilot' : 'DraftPilot Analyst'}
                  </h2>
                  <span className="pill gold">{t.accountLocalBadge}</span>
                </div>
                <p className="ac-profile-note">{t.authGuestHint}</p>
              </div>
            </div>

            <div className="ac-sync-chip">
              <HardDrive size={14} className="good-txt" />
              <span>
                {lang === 'fr' ? 'Stockage local navigateur' : 'Browser local storage'}
              </span>
            </div>
          </div>

          <div className="ac-auth-form-col">
            <div className="seg-group ac-pref-segs" role="tablist">
              {(
                [
                  { id: 'login' as const, label: t.authLoginTab },
                  { id: 'register' as const, label: t.authRegisterTab },
                ] as const
              ).map((tab) => {
                const isAct = authTab === tab.id
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={isAct}
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => switchAuthTab(tab.id)}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ac-auth-tab-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{tab.label}</span>
                  </button>
                )
              })}
            </div>

            <form className="ac-form-block" onSubmit={handleAuthSubmit} noValidate>
              {authTab === 'login' ? (
                <label className="ac-field">
                  <span className="ac-field-label">{t.authIdentifier}</span>
                  <div className="input-wrap">
                    <User size={14} />
                    <input
                      type="text"
                      autoComplete="username"
                      value={identifier}
                      onChange={(e) => setIdentifier(e.target.value)}
                      required
                    />
                  </div>
                </label>
              ) : (
                <>
                  <label className="ac-field">
                    <span className="ac-field-label">{t.authEmail}</span>
                    <div className="input-wrap">
                      <Mail size={14} />
                      <input
                        type="email"
                        autoComplete="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        required
                      />
                    </div>
                  </label>

                  <label className="ac-field">
                    <span className="ac-field-label">{t.authUsername}</span>
                    <div className="input-wrap">
                      <User size={14} />
                      <input
                        type="text"
                        autoComplete="username"
                        value={username}
                        onChange={(e) => setUsername(e.target.value)}
                        placeholder={t.authUsernameHint}
                        required
                      />
                    </div>
                  </label>
                </>
              )}

              <label className="ac-field">
                <span className="ac-field-label">{t.authPassword}</span>
                <div className="input-wrap">
                  <Lock size={14} />
                  <input
                    type="password"
                    autoComplete={authTab === 'login' ? 'current-password' : 'new-password'}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={authTab === 'register' ? t.authPasswordHint : undefined}
                    required
                  />
                </div>
              </label>

              {authTab === 'register' && registrationMode === 'invite' && (
                <label className="ac-field">
                  <span className="ac-field-label">{t.authInviteCode}</span>
                  <div className="input-wrap">
                    <KeyRound size={14} />
                    <input
                      type="text"
                      autoComplete="off"
                      value={inviteCode}
                      onChange={(e) => setInviteCode(e.target.value)}
                      required
                    />
                  </div>
                </label>
              )}

              {authError && (
                <p className="ac-form-msg error" role="alert">
                  {authError}
                </p>
              )}

              <div className="ac-form-actions">
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={authSubmitting}
                >
                  {authSubmitting
                    ? t.loading
                    : authTab === 'login'
                      ? t.authLoginSubmit
                      : t.authRegisterSubmit}
                </button>
              </div>
            </form>
          </div>
        </section>
      )}

      <section className="ac-kpi-grid" aria-label="Account summary">
        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatDrafts}</span>
          <strong className="pg-kpi-value">{kpis.total}</strong>
        </div>
        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatArena}</span>
          <strong className="pg-kpi-value blue-txt">{kpis.arenaCount}</strong>
        </div>
        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatAvgWr}</span>
          <strong className="pg-kpi-value">
            {kpis.avgBlueWr !== null ? `${(kpis.avgBlueWr * 100).toFixed(1)}%` : '—'}
          </strong>
        </div>
        <div className="ac-kpi-card">
          <span className="pg-kpi-label">{t.accountStatFavModel}</span>
          <strong className="pg-kpi-value" style={{ fontSize: '1.45rem' }}>
            {kpis.favModel}
          </strong>
        </div>
      </section>

      <div className="ac-main-grid">
        <section className="panel ac-history-panel">
          <div className="pg-section-head">
            <div>
              <h2 className="pg-section-title">{t.draftHistory}</h2>
              <p className="pg-section-sub">{t.historySub}</p>
            </div>

            <div className="ac-draft-btn-group">
              <button
                type="button"
                className="btn btn-sm"
                disabled={savedDrafts.length === 0}
                onClick={() => downloadJson('draftpilot-history.json', savedDrafts)}
              >
                <Download size={13} />
                <span>{lang === 'fr' ? 'Exporter JSON' : 'Export JSON'}</span>
              </button>

              <button
                type="button"
                className={`btn btn-sm ${confirmClear ? 'btn-red' : 'btn-ghost'}`}
                disabled={savedDrafts.length === 0}
                onClick={handleClear}
              >
                <Trash2 size={13} />
                <span>
                  {confirmClear ? (lang === 'fr' ? 'Confirmer ?' : 'Confirm?') : t.clear}
                </span>
              </button>
            </div>
          </div>

          <div className="ac-history-controls">
            <div className="ac-filter-scroll">
              <div className="seg-group" role="tablist">
                {filterOptions.map((opt) => {
                  const isAct = sourceFilter === opt.id
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="tab"
                      aria-selected={isAct}
                      className={`seg-btn ${isAct ? 'active' : ''}`}
                      onClick={() => setSourceFilter(opt.id)}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ac-filter-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span>{opt.label}</span>
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="ac-control-row">
              <div className="input-wrap ac-search">
                <Search size={14} />
                <input
                  type="text"
                  placeholder={t.accountSearchChamp}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                {search && (
                  <button
                    type="button"
                    className="input-clear"
                    onClick={() => setSearch('')}
                    aria-label="Clear filter"
                  >
                    <X size={12} />
                  </button>
                )}
              </div>

              <select
                className="select-clean"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as HistorySort)}
                aria-label="Sort drafts"
              >
                <option value="newest">{t.accountSortNewest}</option>
                <option value="oldest">{t.accountSortOldest}</option>
                <option value="blue_wr">{t.accountSortBlueWr}</option>
                <option value="red_wr">{t.accountSortRedWr}</option>
              </select>
            </div>
          </div>

          {savedDrafts.length === 0 ? (
            <div className="empty-state">
              <h3>{lang === 'fr' ? 'Historique vide' : 'Empty history'}</h3>
              <p>{t.emptyHistory}</p>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                style={{ marginTop: 6 }}
                onClick={() => navigate('/')}
              >
                {t.navSimulator}
              </button>
            </div>
          ) : filteredDrafts.length === 0 ? (
            <div className="empty-state">
              <p>{t.accountEmptyFilter}</p>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setSourceFilter('all')
                  setSearch('')
                }}
              >
                {t.reset}
              </button>
            </div>
          ) : (
            <div className="ac-history-list">
              {filteredDrafts.map((entry) => (
                <SavedDraftCard
                  key={entry.id}
                  entry={entry}
                  sourceText={sourceLabels[getDraftSource(entry)]}
                  lang={lang}
                  t={t}
                  onOpenInDraft={(item) => {
                    loadSavedDraft(item)
                    navigate('/')
                  }}
                  onOpenSummary={(item) => {
                    loadSavedDraft(item)
                    setShowSummary(true)
                  }}
                  onDelete={deleteSavedDraft}
                />
              ))}
            </div>
          )}
        </section>

        <aside className="panel ac-prefs-card">
          <h2 className="pg-section-title">{t.accountPrefsTitle}</h2>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefLang}</span>
            <div className="seg-group ac-pref-segs" role="group" aria-label={t.accountPrefLang}>
              {(
                [
                  { id: 'fr' as const, label: 'FR · Français' },
                  { id: 'en' as const, label: 'EN · English' },
                ] as const
              ).map((opt) => {
                const isAct = lang === opt.id
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => setLang(opt.id)}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ac-lang-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <span>{opt.label}</span>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefTheme}</span>
            <div className="seg-group ac-pref-segs" role="group" aria-label={t.accountPrefTheme}>
              {(
                [
                  { id: 'dark' as const, label: lang === 'fr' ? 'Sombre' : 'Dark', icon: Moon },
                  { id: 'light' as const, label: lang === 'fr' ? 'Clair' : 'Light', icon: Sun },
                ] as const
              ).map((opt) => {
                const Icon = opt.icon
                const isAct = theme === opt.id
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${isAct ? 'active' : ''}`}
                    onClick={() => {
                      if (theme !== opt.id) toggleTheme()
                    }}
                  >
                    {isAct && (
                      <motion.span
                        layoutId="ac-theme-pill"
                        className="seg-pill-bg"
                        transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      />
                    )}
                    <Icon size={13} />
                    <span>{opt.label}</span>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="ac-pref-group">
            <span className="ac-pref-label">{t.accountPrefModel}</span>
            {models.length > 0 ? (
              <div
                className="seg-group ac-pref-models"
                role="group"
                aria-label={t.accountPrefModel}
              >
                {models.map((m) => {
                  const isAct = selectedModelId === m.id
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={`seg-btn ${isAct ? 'active' : ''}`}
                      onClick={() => setSelectedModelId(m.id)}
                      title={m.label}
                    >
                      {isAct && (
                        <motion.span
                          layoutId="ac-model-pill"
                          className="seg-pill-bg"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                        />
                      )}
                      <span className="ac-pref-model-label">{shortModelLabel(m.label)}</span>
                    </button>
                  )
                })}
              </div>
            ) : (
              <span className="pg-section-sub">{t.loading}</span>
            )}
          </div>
        </aside>
      </div>
    </div>
  )
}
