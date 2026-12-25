import { Command, CornerDownLeft, Search } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import type { Champion, DraftStep } from '../types/draft'

export interface QuickAction {
  id: string
  label: string
  disabled?: boolean
  onTrigger: () => void
}

interface CommandPaletteProps {
  isOpen: boolean
  champions: Champion[]
  usedChampionIds: Set<number>
  currentStep: DraftStep | null
  isAiTurn: boolean
  actions: QuickAction[]
  t: TranslationDict
  onSelectChampion: (champ: Champion) => void
  onClose: () => void
}

export function CommandPalette({
  isOpen,
  champions,
  usedChampionIds,
  currentStep,
  isAiTurn,
  actions,
  t,
  onSelectChampion,
  onClose,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (isOpen) {
      setQuery('')
      const id = window.setTimeout(() => inputRef.current?.focus(), 20)
      return () => window.clearTimeout(id)
    }
  }, [isOpen])

  const filteredActions = useMemo(() => {
    const q = query.trim().toLowerCase()
    return actions.filter((a) => !a.disabled && (!q || a.label.toLowerCase().includes(q)))
  }, [actions, query])

  const filteredChamps = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!currentStep || isAiTurn) return []
    return champions
      .filter((c) => !usedChampionIds.has(c.id))
      .filter((c) => !q || c.name.toLowerCase().includes(q))
      .slice(0, 7)
  }, [champions, usedChampionIds, query, currentStep, isAiTurn])

  const handleFirstSubmit = () => {
    if (filteredChamps.length > 0 && query.trim().length > 0) {
      onSelectChampion(filteredChamps[0])
      onClose()
      return
    }
    if (filteredActions.length > 0) {
      filteredActions[0].onTrigger()
      onClose()
    }
  }

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          className="modal-backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16 }}
          onClick={onClose}
        >
          <motion.div
            className="cmd-card"
            initial={{ opacity: 0, y: -12, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.97 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="cmd-input-row">
              <Search size={16} />
              <input
                ref={inputRef}
                type="text"
                value={query}
                placeholder={t.cmdPlaceholder}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') onClose()
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    handleFirstSubmit()
                  }
                }}
              />
              <span className="kbd-hint">ESC</span>
            </div>

            <div className="cmd-results">
              {filteredChamps.length > 0 && (
                <div>
                  <div className="cmd-group-label">{t.cmdSectionChampions}</div>
                  {filteredChamps.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      className="cmd-item"
                      onClick={() => {
                        onSelectChampion(c)
                        onClose()
                      }}
                    >
                      <img src={c.image_url} alt={c.name} />
                      <span className="cmd-item-label">{c.name}</span>
                      <span className="cmd-item-sub">
                        {currentStep?.phase === 'ban' ? t.banAction : t.lockAction}
                      </span>
                      <CornerDownLeft size={13} className="muted-txt" />
                    </button>
                  ))}
                </div>
              )}

              {filteredActions.length > 0 && (
                <div>
                  <div className="cmd-group-label">{t.cmdSectionActions}</div>
                  {filteredActions.map((a) => (
                    <button
                      key={a.id}
                      type="button"
                      className="cmd-item"
                      onClick={() => {
                        a.onTrigger()
                        onClose()
                      }}
                    >
                      <Command size={14} className="muted-txt" />
                      <span className="cmd-item-label">{a.label}</span>
                      <CornerDownLeft size={13} className="muted-txt" />
                    </button>
                  ))}
                </div>
              )}

              {filteredChamps.length === 0 && filteredActions.length === 0 && (
                <div className="cmd-empty">{t.cmdNoResults}</div>
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
