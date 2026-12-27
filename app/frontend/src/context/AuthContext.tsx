import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'
import {
  ApiError,
  changePassword as changePasswordApi,
  deleteAccount as deleteAccountApi,
  getAuthConfig,
  getMe,
  loginUser,
  logoutUser,
  registerUser,
} from '../api/client'
import type { AuthResponse, AuthUser, UserPreferences } from '../types/auth'

interface AuthContextValue {
  user: AuthUser | null
  preferences: UserPreferences | null
  registrationMode: 'open' | 'invite'
  authLoading: boolean
  login: (identifier: string, password: string) => Promise<AuthResponse>
  register: (
    email: string,
    username: string,
    password: string,
    inviteCode?: string
  ) => Promise<AuthResponse>
  logout: () => Promise<void>
  changePassword: (currentPassword: string, newPassword: string) => Promise<void>
  deleteAccount: (password: string) => Promise<void>
  setPreferences: (prefs: UserPreferences) => void
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null)
  const [preferences, setPreferencesState] = useState<UserPreferences | null>(null)
  const [registrationMode, setRegistrationMode] = useState<'open' | 'invite'>('open')
  const [authLoading, setAuthLoading] = useState(true)

  useEffect(() => {
    let cancelled = false
    Promise.allSettled([getAuthConfig(), getMe()]).then(([cfgRes, meRes]) => {
      if (cancelled) return
      if (cfgRes.status === 'fulfilled') {
        setRegistrationMode(cfgRes.value.registration_mode)
      }
      if (meRes.status === 'fulfilled') {
        setUser(meRes.value.user)
        setPreferencesState(meRes.value.preferences)
      } else {
        setUser(null)
        setPreferencesState(null)
      }
      setAuthLoading(false)
    })
    return () => {
      cancelled = true
    }
  }, [])

  const login = useCallback(async (identifier: string, password: string) => {
    const res = await loginUser({ identifier, password })
    setUser(res.user)
    setPreferencesState(res.preferences)
    return res
  }, [])

  const register = useCallback(
    async (
      email: string,
      username: string,
      password: string,
      inviteCode?: string
    ) => {
      const payload: {
        email: string
        username: string
        password: string
        invite_code?: string
      } = { email, username, password }
      if (inviteCode && inviteCode.trim()) {
        payload.invite_code = inviteCode.trim()
      }
      const res = await registerUser(payload)
      setUser(res.user)
      setPreferencesState(res.preferences)
      return res
    },
    []
  )

  const logout = useCallback(async () => {
    try {
      await logoutUser()
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) {
        throw err
      }
    } finally {
      setUser(null)
      setPreferencesState(null)
    }
  }, [])

  const changePassword = useCallback(
    async (currentPassword: string, newPassword: string) => {
      await changePasswordApi({
        current_password: currentPassword,
        new_password: newPassword,
      })
    },
    []
  )

  const deleteAccount = useCallback(async (password: string) => {
    await deleteAccountApi({ password })
    setUser(null)
    setPreferencesState(null)
  }, [])

  const setPreferences = useCallback((prefs: UserPreferences) => {
    setPreferencesState(prefs)
  }, [])

  return (
    <AuthContext.Provider
      value={{
        user,
        preferences,
        registrationMode,
        authLoading,
        login,
        register,
        logout,
        changePassword,
        deleteAccount,
        setPreferences,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
