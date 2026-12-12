import { Check, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { Champion, DraftStep } from '../types/draft'

const TAG_FILTERS = ['All', 'Fighter', 'Mage', 'Assassin', 'Marksman', 'Tank', 'Support']

interface ChampionGridProps {
  champions: Champion[]
  usedChampionIds: Set<number>
  selectedChampion: Champion | null
  currentStep: DraftStep | null
  onSelectChampion: (champ: Champion) => void
  onLockChampion: (champ?: Champion) => void
}

export function ChampionGrid({
  champions,
  usedChampionIds,
  selectedChampion,
  currentStep,
  onSelectChampion,
  onLockChampion,
}: ChampionGridProps) {
  const [search, setSearch] = useState('')
  const [tagFilter, setTagFilter] = useState('All')

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return champions.filter((c) => {
      const matchesName = !q || c.name.toLowerCase().includes(q)
      const matchesTag = tagFilter === 'All' || c.tags.includes(tagFilter)
      return matchesName && matchesTag
    })
  }, [champions, search, tagFilter])

  const isDraftDone = currentStep === null
  const canLock =
    !isDraftDone &&
    selectedChampion !== null &&
    !usedChampionIds.has(selectedChampion.id)

  return (
    <section className="champion-grid-panel">
      {/* Search & Tag Filters */}
      <div className="grid-controls">
        <div className="search-box">
          <Search size={16} />
          <input
            type="text"
            placeholder="Rechercher un champion..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>

        <div className="tag-filters">
          {TAG_FILTERS.map((tag) => (
            <button
              key={tag}
              className={`tag-pill ${tagFilter === tag ? 'active' : ''}`}
              onClick={() => setTagFilter(tag)}
            >
              {tag}
            </button>
          ))}
        </div>
      </div>

      {/* Champion Grid */}
      <div className="champion-grid">
        {filtered.map((champ) => {
          const isUsed = usedChampionIds.has(champ.id)
          const isSelected = selectedChampion?.id === champ.id

          return (
            <button
              key={champ.id}
              className={`champ-card ${isUsed ? 'used' : ''} ${isSelected ? 'selected' : ''}`}
              disabled={isUsed || isDraftDone}
              onClick={() => onSelectChampion(champ)}
              onDoubleClick={() => {
                if (!isUsed && !isDraftDone) {
                  onLockChampion(champ)
                }
              }}
              title={`${champ.name} — ${champ.title}`}
            >
              <div className="champ-img-wrap">
                <img src={champ.image_url} alt={champ.name} loading="lazy" />
              </div>
              <span className="champ-name">{champ.name}</span>
            </button>
          )
        })}

        {filtered.length === 0 && (
          <div className="empty-grid">Aucun champion trouvé pour « {search} ».</div>
        )}
      </div>

      {/* Lock-in Footer */}
      <div className="lock-footer">
        {selectedChampion && !isDraftDone ? (
          <div className="selected-preview">
            <img src={selectedChampion.image_url} alt={selectedChampion.name} />
            <div>
              <div className="preview-name">{selectedChampion.name}</div>
              <div className="preview-sub">
                {selectedChampion.tags.join(' • ')} — Double-clic pour verrouiller
              </div>
            </div>
          </div>
        ) : (
          <div className="preview-placeholder">
            {isDraftDone
              ? 'Draft terminée ! Utilise Reset pour recommencer ou Undo pour modifier.'
              : 'Sélectionne un champion ou clique sur une recommandation IA'}
          </div>
        )}

        <button
          className={`btn-lock ${currentStep?.side ?? ''} ${currentStep?.phase ?? ''}`}
          disabled={!canLock}
          onClick={() => onLockChampion()}
        >
          <Check size={18} />
          {currentStep?.phase === 'ban' ? 'BAN CHAMPION' : 'LOCK IN'}
        </button>
      </div>
    </section>
  )
}
