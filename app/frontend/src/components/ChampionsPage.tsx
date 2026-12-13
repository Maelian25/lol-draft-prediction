import { Search, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import type { Champion } from '../types/draft'

const TAG_FILTERS = ['All', 'Fighter', 'Mage', 'Assassin', 'Marksman', 'Tank', 'Support']

interface ChampionsPageProps {
  champions: Champion[]
  ddragonVersion: string
  t: TranslationDict
  onStartDraftWithBanOrPick?: (champ: Champion) => void
}

export function ChampionsPage({
  champions,
  ddragonVersion,
  t,
  onStartDraftWithBanOrPick,
}: ChampionsPageProps) {
  const [search, setSearch] = useState('')
  const [tag, setTag] = useState('All')
  const [inspected, setInspected] = useState<Champion | null>(null)

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return champions.filter((c) => {
      const okName =
        !q || c.name.toLowerCase().includes(q) || c.title.toLowerCase().includes(q)
      const okTag = tag === 'All' || c.tags.includes(tag)
      return okName && okTag
    })
  }, [champions, search, tag])

  const active = inspected ?? filtered[0] ?? null

  return (
    <div className="page-container champions-page">
      <div className="page-main">
        <div className="page-toolbar">
          <div>
            <h2>{t.championsTitle}</h2>
            <p className="page-sub">
              {champions.length} {t.championsSynced} · Data Dragon {ddragonVersion || 'latest'}
            </p>
          </div>

          <div className="toolbar-controls">
            <div className="search-box compact">
              <Search size={14} />
              <input
                type="text"
                placeholder={t.nameOrTitle}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search && (
                <button className="clear-search" onClick={() => setSearch('')}>
                  ×
                </button>
              )}
            </div>

            <div className="tag-filters">
              {TAG_FILTERS.map((tagKey) => (
                <button
                  key={tagKey}
                  className={`tag-pill ${tag === tagKey ? 'active' : ''}`}
                  onClick={() => setTag(tagKey)}
                >
                  {tagKey === 'All' ? t.tagAll : tagKey}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="champions-gallery">
          {filtered.map((champ) => (
            <button
              key={champ.id}
              className={`gallery-card ${active?.id === champ.id ? 'active' : ''}`}
              onClick={() => setInspected(champ)}
            >
              <img src={champ.image_url} alt={champ.name} loading="lazy" />
              <div className="gallery-card-meta">
                <span className="gallery-name">{champ.name}</span>
                <span className="gallery-tags">{champ.tags.join(' · ')}</span>
              </div>
            </button>
          ))}
        </div>
      </div>

      {active && (
        <aside className="champion-inspector">
          <div className="inspector-splash-wrap">
            <img src={active.splash_url} alt={active.name} className="inspector-splash" />
            <div className="inspector-splash-scrim" />
            <img src={active.image_url} alt={active.name} className="inspector-floating-avatar" />
            {inspected && (
              <button className="inspector-close" onClick={() => setInspected(null)}>
                <X size={14} />
              </button>
            )}
          </div>

          <div className="inspector-body">
            <div className="inspector-id">
              {t.riotId} #{active.id}
            </div>
            <h3>{active.name}</h3>
            <p className="inspector-title">{active.title}</p>

            <div className="inspector-tags">
              {active.tags.map((tg) => (
                <span key={tg} className="tag-pill active">
                  {tg}
                </span>
              ))}
            </div>

            {onStartDraftWithBanOrPick && (
              <button
                className="btn btn-primary full-width"
                onClick={() => onStartDraftWithBanOrPick(active)}
              >
                {t.preselectDraft}
              </button>
            )}
          </div>
        </aside>
      )}
    </div>
  )
}
