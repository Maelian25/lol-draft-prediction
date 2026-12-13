import { ArrowUpDown, Check, Lock, Search, Sparkles } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import type { Champion, ChampionRecommendation, DraftStep } from '../types/draft'

const TAG_FILTERS = ['All', 'Fighter', 'Mage', 'Assassin', 'Marksman', 'Tank', 'Support']

interface ChampionGridProps {
  champions: Champion[]
  usedChampionIds: Set<number>
  fearlessLockedIds: Set<number>
  selectedChampion: Champion | null
  currentStep: DraftStep | null
  recommendations: ChampionRecommendation[]
  isAiTurn: boolean
  t: TranslationDict
  onSelectChampion: (champ: Champion) => void
  onHoverChampion?: (champ: Champion | null) => void
  onLockChampion: (champ?: Champion) => void
}

export function ChampionGrid({
  champions,
  usedChampionIds,
  fearlessLockedIds,
  selectedChampion,
  currentStep,
  recommendations,
  isAiTurn,
  t,
  onSelectChampion,
  onHoverChampion,
  onLockChampion,
}: ChampionGridProps) {
  const [search, setSearch] = useState('')
  const [tagFilter, setTagFilter] = useState('All')
  const [sortByAi, setSortByAi] = useState(false)
  const searchInputRef = useRef<HTMLInputElement>(null)

  const rankByChampId = useMemo(() => {
    const map = new Map<number, { rank: number; prob: number }>()
    recommendations.forEach((r, idx) => {
      map.set(r.champion_id, { rank: idx + 1, prob: r.probability })
    })
    return map
  }, [recommendations])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'SELECT'
      ) {
        e.preventDefault()
        searchInputRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const tagCounts = useMemo(() => {
    const counts = new Map<string, number>()
    counts.set('All', champions.length)
    for (const c of champions) {
      for (const tg of c.tags) {
        counts.set(tg, (counts.get(tg) ?? 0) + 1)
      }
    }
    return counts
  }, [champions])

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    const list = champions.filter((c) => {
      const matchesName = !q || c.name.toLowerCase().includes(q)
      const matchesTag = tagFilter === 'All' || c.tags.includes(tagFilter)
      return matchesName && matchesTag
    })

    if (sortByAi && rankByChampId.size > 0) {
      return [...list].sort((a, b) => {
        const ra = rankByChampId.get(a.id)?.rank ?? 9999
        const rb = rankByChampId.get(b.id)?.rank ?? 9999
        if (ra !== rb) return ra - rb
        return a.name.localeCompare(b.name)
      })
    }
    return list
  }, [champions, search, tagFilter, sortByAi, rankByChampId])

  const isDraftDone = currentStep === null
  const canLock =
    !isDraftDone &&
    !isAiTurn &&
    selectedChampion !== null &&
    !usedChampionIds.has(selectedChampion.id)

  return (
    <section className="champion-grid-panel">
      <div className="grid-controls">
        <div className="search-row">
          <div className="search-box">
            <Search size={15} />
            <input
              ref={searchInputRef}
              type="text"
              placeholder={t.searchPlaceholder}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {search && (
              <button className="clear-search" onClick={() => setSearch('')}>
                ×
              </button>
            )}
          </div>

          <button
            className={`sort-btn ${sortByAi ? 'active' : ''}`}
            onClick={() => setSortByAi((v) => !v)}
            title={t.sortTitle}
          >
            <ArrowUpDown size={14} />
            <span>{sortByAi ? t.sortAi : t.sortAz}</span>
          </button>
        </div>

        <div className="tag-filters">
          {TAG_FILTERS.map((tag) => (
            <button
              key={tag}
              className={`tag-pill ${tagFilter === tag ? 'active' : ''}`}
              onClick={() => setTagFilter(tag)}
            >
              <span>{tag === 'All' ? t.tagAll : tag}</span>
              <span className="tag-pill-count">{tagCounts.get(tag) ?? 0}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="champion-grid">
        {filtered.map((champ) => {
          const isFearless = fearlessLockedIds.has(champ.id)
          const isUsed = usedChampionIds.has(champ.id) || isFearless
          const isSelected = selectedChampion?.id === champ.id
          const aiMeta = !isUsed ? rankByChampId.get(champ.id) : undefined

          return (
            <button
              key={champ.id}
              className={`champ-card ${isUsed ? 'used' : ''} ${isFearless ? 'fearless-locked' : ''} ${isSelected ? 'selected' : ''} ${aiMeta && aiMeta.rank <= 3 ? `ai-tier-${aiMeta.rank}` : ''}`}
              disabled={isUsed || isDraftDone || isAiTurn}
              onClick={() => onSelectChampion(champ)}
              onMouseEnter={() => {
                if (!isUsed && !isDraftDone && !isAiTurn) onHoverChampion?.(champ)
              }}
              onMouseLeave={() => onHoverChampion?.(null)}
              onDoubleClick={() => {
                if (!isUsed && !isDraftDone && !isAiTurn) {
                  onLockChampion(champ)
                }
              }}
              title={`${champ.name} — ${champ.title}`}
            >
              <div className="champ-img-wrap">
                <img src={champ.image_url} alt={champ.name} loading="lazy" />
                {isFearless && (
                  <span className="fearless-lock-badge" title={t.fearlessLockedLabel}>
                    <Lock size={9} />
                  </span>
                )}
                {aiMeta && aiMeta.rank <= 5 && (
                  <span className={`ai-badge rank-${aiMeta.rank}`}>
                    {aiMeta.rank === 1 && <Sparkles size={9} />}#{aiMeta.rank}
                  </span>
                )}
                {aiMeta && (
                  <span className="champ-prob-track">
                    <span
                      className="champ-prob-fill"
                      style={{ width: `${Math.min(100, Math.max(12, aiMeta.prob * 100 * 3.2))}%` }}
                    />
                  </span>
                )}
              </div>
              <span className="champ-name">{champ.name}</span>
            </button>
          )
        })}

        {filtered.length === 0 && (
          <div className="empty-grid">
            {t.noChampFound} « {search} ».
          </div>
        )}
      </div>

      <div className={`lock-footer ${selectedChampion && !isDraftDone ? 'has-selection' : ''} ${currentStep?.side ?? ''} ${currentStep?.phase ?? ''}`}>
        {selectedChampion && !isDraftDone && (
          <div className="lock-splash-backdrop" aria-hidden="true">
            <img src={selectedChampion.splash_url} alt="" />
          </div>
        )}
        {selectedChampion && !isDraftDone ? (
          <div className="selected-preview">
            <img src={selectedChampion.image_url} alt={selectedChampion.name} />
            <div>
              <div className="preview-name-row">
                <span className="preview-name">{selectedChampion.name}</span>
                {rankByChampId.has(selectedChampion.id) && (
                  <span className="preview-ai-chip">
                    <Sparkles size={10} />
                    IA #{rankByChampId.get(selectedChampion.id)!.rank} ·{' '}
                    {(rankByChampId.get(selectedChampion.id)!.prob * 100).toFixed(1)}%
                  </span>
                )}
              </div>
              <div className="preview-sub">
                {selectedChampion.title} · {selectedChampion.tags.join(' / ')} — {t.lockHint}
              </div>
            </div>
          </div>
        ) : (
          <div className="preview-placeholder">
            {isDraftDone
              ? t.draftDoneHint
              : isAiTurn
                ? t.aiChoosingHint
                : t.selectChampHint}
          </div>
        )}

        <button
          className={`btn-lock ${currentStep?.side ?? ''} ${currentStep?.phase ?? ''}`}
          disabled={!canLock}
          onClick={() => onLockChampion()}
        >
          <Check size={16} />
          <span>{currentStep?.phase === 'ban' ? t.banAction : t.lockAction}</span>
        </button>
      </div>
    </section>
  )
}
