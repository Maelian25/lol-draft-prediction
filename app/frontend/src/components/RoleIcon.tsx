import type { RoleIndex } from '../types/draft'

interface RoleIconProps {
  role: RoleIndex
  size?: number
}

export function RoleIcon({ role, size = 14 }: RoleIconProps) {
  switch (role) {
    case 0: // TOP
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M4 4h14l-3 3H7v8l-3 3V4z" />
          <path d="M20 20H8l3-3h6V9l3-3v14z" opacity="0.35" />
          <rect x="10" y="10" width="4" height="4" opacity="0.45" />
        </svg>
      )
    case 1: // JUNGLE
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M12 2c-1.5 4-4 7-4 11 0 2.5 1.5 5 4 7 2.5-2 4-4.5 4-7 0-4-2.5-7-4-11z" />
          <path d="M5 9c1.5 2.5 2 5 2 8-2.5-1-4-3.5-4-6 0-.8.7-1.6 2-2zM19 9c-1.5 2.5-2 5-2 8 2.5-1 4-3.5 4-6 0-.8-.7-1.6-2-2z" opacity="0.7" />
        </svg>
      )
    case 2: // MID
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M4 17L17 4h3v3L7 20H4v-3z" />
          <path d="M4 4h7L8 7H7v1L4 11V4zM20 20h-7l3-3h1v-1l3-3v7z" opacity="0.35" />
        </svg>
      )
    case 3: // BOT
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M20 20H6l3-3h8V9l3-3v14z" />
          <path d="M4 4h12l-3 3H7v8l-3 3V4z" opacity="0.35" />
          <rect x="10" y="10" width="4" height="4" opacity="0.45" />
        </svg>
      )
    case 4: // SUP
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M12 3l3 4 5-1-3 5 2 3H5l2-3-3-5 5 1 3-4z" />
          <rect x="9" y="16" width="6" height="4" rx="1" opacity="0.75" />
        </svg>
      )
  }
}
