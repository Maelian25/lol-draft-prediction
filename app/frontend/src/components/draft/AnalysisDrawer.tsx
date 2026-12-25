import { AnimatePresence, motion } from 'motion/react'
import { BarChart3, X } from 'lucide-react'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { useDraft } from '../../context/DraftContext'
import { TeamCompoTab } from '../TeamCompoTab'
import { WinrateChart } from '../WinrateChart'

interface AnalysisDrawerProps {
  isOpen: boolean
  onClose: () => void
}

export function AnalysisDrawer({ isOpen, onClose }: AnalysisDrawerProps) {
  const { draft, winrateHistory, prediction, t } = useDraft()

  const blueWr = (prediction?.blue_winrate ?? 0.5) * 100
  const redWr = 100 - blueWr

  useEffect(() => {
    if (!isOpen) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation()
        onClose()
      }
    }
    window.addEventListener('keydown', onKeyDown, true)
    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [isOpen, onClose])

  if (typeof document === 'undefined') return null

  return createPortal(
    <AnimatePresence>
      {isOpen && (
        <>
          <motion.div
            key="drawer-backdrop"
            className="drawer-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            onClick={onClose}
            aria-hidden="true"
          />
          <motion.aside
            key="drawer-panel"
            className="analysis-drawer"
            role="dialog"
            aria-modal="true"
            aria-label={t.analysisDrawer}
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ type: 'spring', stiffness: 380, damping: 36 }}
          >
            <header className="drawer-head">
              <div className="drawer-title-group">
                <BarChart3 size={18} className="gold-txt" />
                <h2 className="drawer-title">{t.analysisDrawer}</h2>
                <span className="pill">
                  <span className="blue-txt">{blueWr.toFixed(1)}%</span>
                  <span className="muted-txt">/</span>
                  <span className="red-txt">{redWr.toFixed(1)}%</span>
                </span>
              </div>
              <button
                type="button"
                className="btn btn-icon btn-ghost btn-sm"
                onClick={onClose}
                aria-label={t.closeDrawer}
                title={t.closeDrawer}
              >
                <X size={18} />
              </button>
            </header>

            <div className="drawer-body">
              <WinrateChart points={winrateHistory} t={t} height={152} />
              <TeamCompoTab
                draft={draft}
                winrateHistory={winrateHistory}
                draftScores={prediction?.draft_scores}
                t={t}
              />
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>,
    document.body
  )
}
