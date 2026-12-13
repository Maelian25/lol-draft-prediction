import { Cpu, Download, FolderOpen, Trash2 } from 'lucide-react'
import type { Lang, TranslationDict } from '../i18n/translations'
import { ROLE_LABELS, type ModelInfo, type SavedDraft } from '../types/draft'
import { RoleIcon } from './RoleIcon'

interface HistoryAndModelsPageProps {
  savedDrafts: SavedDraft[]
  models: ModelInfo[]
  device: string
  lang: Lang
  t: TranslationDict
  onLoadDraft: (saved: SavedDraft) => void
  onDeleteDraft: (id: string) => void
  onClearHistory: () => void
}

export function HistoryAndModelsPage({
  savedDrafts,
  models,
  device,
  lang,
  t,
  onLoadDraft,
  onDeleteDraft,
  onClearHistory,
}: HistoryAndModelsPageProps) {
  const handleExportAll = () => {
    const blob = new Blob([JSON.stringify(savedDrafts, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'lol-drafts-history.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="page-container history-page">
      <section className="panel-card">
        <div className="panel-card-head">
          <div>
            <h2>{t.loadedModels}</h2>
            <p className="page-sub">
              {t.inferenceDevice} : {device.toUpperCase()}
            </p>
          </div>
        </div>

        <div className="models-grid">
          {models.map((m) => (
            <div key={m.id} className="model-card">
              <div className="model-card-top">
                <div className="model-name-wrap">
                  <Cpu size={15} />
                  <div>
                    <h3>{m.label}</h3>
                    <span className="model-class">
                      {m.name} · id={m.id}
                    </span>
                  </div>
                </div>
                <span className={`weights-pill ${m.weights_loaded ? 'trained' : 'fallback'}`}>
                  {m.weights_loaded ? t.trained : t.untrained}
                </span>
              </div>

              <div className="model-card-meta">
                <span>
                  {t.sourceLabel} : {m.weights_source}
                </span>
                <span>{t.outputsLabel}</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="panel-card history-list-card">
        <div className="panel-card-head">
          <div>
            <h2>
              {t.draftHistory} ({savedDrafts.length})
            </h2>
            <p className="page-sub">{t.historySub}</p>
          </div>

          {savedDrafts.length > 0 && (
            <div className="header-actions">
              <button className="btn btn-ghost" onClick={handleExportAll}>
                <Download size={14} />
                <span>{t.exportAll}</span>
              </button>
              <button className="btn btn-ghost" onClick={onClearHistory}>
                <Trash2 size={14} />
                <span>{t.clear}</span>
              </button>
            </div>
          )}
        </div>

        {savedDrafts.length === 0 ? (
          <div className="empty-history">{t.emptyHistory}</div>
        ) : (
          <div className="saved-drafts-list">
            {savedDrafts.map((item) => (
              <div key={item.id} className="saved-draft-row">
                <div className="saved-draft-meta">
                  <div className="saved-draft-date">
                    {new Date(item.createdAt).toLocaleString(
                      lang === 'fr' ? 'fr-FR' : 'en-US',
                      { dateStyle: 'short', timeStyle: 'short' }
                    )}
                    <span className="saved-badge">{item.modelLabel}</span>
                    <span className="saved-badge">
                      {item.draft.step}/20 {t.stepsCount}
                    </span>
                  </div>

                  <div className="saved-wr">
                    <span className="blue-txt">
                      {(item.blueWinrate * 100).toFixed(1)}% {t.blueLabel}
                    </span>
                    <span>·</span>
                    <span className="red-txt">
                      {((1 - item.blueWinrate) * 100).toFixed(1)}% {t.redLabel}
                    </span>
                  </div>
                </div>

                <div className="saved-teams-preview">
                  <div className="saved-team-strip">
                    {item.draft.bluePicks.map((p, i) =>
                      p.champion ? (
                        <div
                          key={i}
                          className="mini-pick"
                          title={`${p.champion.name} (${p.role !== null ? ROLE_LABELS[p.role] : ''})`}
                        >
                          <img src={p.champion.image_url} alt={p.champion.name} />
                          {p.role !== null && <RoleIcon role={p.role} size={10} />}
                        </div>
                      ) : null
                    )}
                  </div>
                  <span className="vs-sep">vs</span>
                  <div className="saved-team-strip">
                    {item.draft.redPicks.map((p, i) =>
                      p.champion ? (
                        <div
                          key={i}
                          className="mini-pick"
                          title={`${p.champion.name} (${p.role !== null ? ROLE_LABELS[p.role] : ''})`}
                        >
                          <img src={p.champion.image_url} alt={p.champion.name} />
                          {p.role !== null && <RoleIcon role={p.role} size={10} />}
                        </div>
                      ) : null
                    )}
                  </div>
                </div>

                <div className="saved-actions">
                  <button className="btn btn-primary" onClick={() => onLoadDraft(item)}>
                    <FolderOpen size={14} />
                    <span>{t.load}</span>
                  </button>
                  <button
                    className="btn btn-ghost"
                    onClick={() => onDeleteDraft(item.id)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
