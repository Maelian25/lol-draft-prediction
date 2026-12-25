import { useId, useState } from 'react'
import type { TranslationDict } from '../i18n/translations'
import type { WinratePoint } from '../types/draft'

interface WinrateChartProps {
  points: WinratePoint[]
  t: TranslationDict
  height?: number
}

export function WinrateChart({ points, t, height = 136 }: WinrateChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null)
  const gradId = useId()

  if (points.length === 0) {
    return <div className="wr-chart-empty">{t.winrateEmpty}</div>
  }

  const width = 320
  const padX = 16
  const padY = 14
  const innerW = width - padX * 2
  const innerH = height - padY * 2

  const getX = (i: number) =>
    points.length === 1
      ? padX + innerW / 2
      : padX + (i / Math.max(19, points.length - 1)) * innerW
  const getY = (wr: number) =>
    padY + ((1 - Math.min(0.85, Math.max(0.15, wr)) - 0.15) / 0.7) * innerH

  const coords = points.map((p, i) => ({
    x: getX(i),
    y: getY(p.blueWinrate),
    point: p,
  }))

  const pathD = coords
    .map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
    .join(' ')

  const areaD =
    coords.length > 1
      ? `${pathD} L ${coords[coords.length - 1].x.toFixed(1)} ${(height - padY).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(height - padY).toFixed(1)} Z`
      : ''

  const midY = getY(0.5)
  const hovered = hoveredIdx !== null ? coords[hoveredIdx] : coords[coords.length - 1]

  return (
    <div className="wr-chart-wrap">
      <div className="wr-chart-header">
        <div className="wr-chart-header-top">
          <span className="wr-chart-title">{t.winrateEvolution}</span>
          {hovered && (
            <strong
              className={`wr-chart-pct ${
                hovered.point.blueWinrate >= 0.5 ? 'blue-txt' : 'red-txt'
              }`}
            >
              {(hovered.point.blueWinrate * 100).toFixed(1)}%
            </strong>
          )}
        </div>
        <div className="wr-chart-subline" title={hovered?.point.label ?? ''}>
          {hovered ? hovered.point.label : '\u00A0'}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="wr-chart-svg">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--blue)" stopOpacity="0.34" />
            <stop offset="65%" stopColor="var(--blue)" stopOpacity="0.06" />
            <stop offset="100%" stopColor="var(--red)" stopOpacity="0.14" />
          </linearGradient>
        </defs>

        <line
          x1={padX}
          y1={midY}
          x2={width - padX}
          y2={midY}
          stroke="var(--chart-grid)"
          strokeDasharray="4 4"
          strokeWidth="1"
        />
        <text
          x={width - padX}
          y={midY - 6}
          textAnchor="end"
          fill="var(--ink-3)"
          fontSize="8.5"
          fontWeight="600"
        >
          50%
        </text>

        {coords.length > 1 && (
          <>
            <path d={areaD} fill={`url(#${gradId})`} />
            <path
              d={pathD}
              fill="none"
              stroke="var(--blue)"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        )}

        {hovered && (
          <line
            x1={hovered.x}
            y1={padY}
            x2={hovered.x}
            y2={height - padY}
            stroke="var(--border-strong)"
            strokeDasharray="2 3"
            strokeWidth="1"
          />
        )}

        {coords.map((c, idx) => {
          const isHov = hoveredIdx === idx
          const dotColor = c.point.blueWinrate >= 0.5 ? 'var(--blue)' : 'var(--red)'
          return (
            <g key={idx}>
              {isHov && (
                <circle
                  cx={c.x}
                  cy={c.y}
                  r={7.5}
                  fill="none"
                  stroke={dotColor}
                  strokeOpacity="0.45"
                  strokeWidth="1.5"
                />
              )}
              <circle
                cx={c.x}
                cy={c.y}
                r={isHov ? 4.5 : 3.1}
                fill={dotColor}
                stroke="var(--surface)"
                strokeWidth="1.5"
              />
              <circle
                cx={c.x}
                cy={c.y}
                r={9}
                fill="transparent"
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
              />
            </g>
          )
        })}
      </svg>
    </div>
  )
}
