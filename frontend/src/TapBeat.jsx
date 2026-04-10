import { useState, useEffect, useCallback } from 'react'

const REQUIRED_TAPS = 3

/**
 * Rebuilds a full beat grid from 3 tapped "beat 1" timestamps.
 * Each tap interval = 8 beats, so beat interval = interval / 8.
 * Grid extends back to t=0 and forward to durationSeconds.
 */
function buildGridFromTaps(taps, durationSeconds = 300) {
  const intervals = []
  for (let i = 1; i < taps.length; i++) {
    intervals.push(taps[i] - taps[i - 1])
  }
  const avg8count = intervals.reduce((a, b) => a + b, 0) / intervals.length
  const beatInterval = avg8count / 8
  const bpm = Math.round(60 / beatInterval)

  // Start from first tap and extend in both directions
  const beats = []
  const t0 = taps[0]

  // Go back to t=0
  let t = t0
  let count = 1
  while (t - beatInterval >= 0) {
    t -= beatInterval
    count = count === 1 ? 8 : count - 1
  }

  // Build forward from earliest point
  while (t <= durationSeconds) {
    beats.push({ time: parseFloat(t.toFixed(4)), count, confidence: 1.0 })
    count = count === 8 ? 1 : count + 1
    t += beatInterval
  }

  return { bpm, beats }
}

export default function TapBeat({ videoRef, onGridReady }) {
  const [taps, setTaps] = useState([])
  const [active, setActive] = useState(true)
  const [flash, setFlash] = useState(false)

  const tap = useCallback(() => {
    if (!videoRef.current) return
    const t = videoRef.current.currentTime

    setFlash(true)
    setTimeout(() => setFlash(false), 120)

    setTaps((prev) => {
      const next = [...prev, t]
      if (next.length >= REQUIRED_TAPS) {
        const grid = buildGridFromTaps(next)
        onGridReady(grid)
        setActive(false)
        return []
      }
      return next
    })
  }, [videoRef, onGridReady])

  // Spacebar listener — only when tap mode is active
  useEffect(() => {
    if (!active) return
    function onKey(e) {
      if (e.code === 'KeyB') {
        e.preventDefault()
        tap()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [active, tap])

  function toggleActive() {
    setActive((v) => !v)
    setTaps([])
  }

  const remaining = REQUIRED_TAPS - taps.length

  return (
    <div className="flex flex-col items-center gap-3 mt-1">
      {!active ? (
        <button
          onClick={toggleActive}
          className="px-4 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 text-sm font-medium transition-colors"
        >
          Tap Beat 1 manually
        </button>
      ) : (
        <div className="flex flex-col items-center gap-3">
          <p className="text-zinc-400 text-xs">
            Tap on <span className="text-violet-400 font-semibold">beat 1</span> as the video plays &mdash; {remaining} tap{remaining !== 1 ? 's' : ''} to go
          </p>
          <div className="flex items-center gap-3">
            <button
              onClick={tap}
              className={[
                'px-8 py-3 rounded-xl font-bold text-white text-sm transition-all',
                flash
                  ? 'bg-violet-400 scale-95'
                  : 'bg-violet-600 hover:bg-violet-500',
              ].join(' ')}
            >
              TAP BEAT 1 &nbsp;<span className="opacity-60 font-normal">(B)</span>
            </button>
            <button
              onClick={toggleActive}
              className="text-zinc-600 hover:text-zinc-400 text-xs transition-colors"
            >
              Cancel
            </button>
          </div>
          {/* Tap progress dots */}
          <div className="flex gap-2">
            {Array.from({ length: REQUIRED_TAPS }).map((_, i) => (
              <div
                key={i}
                className={[
                  'w-2 h-2 rounded-full transition-colors',
                  i < taps.length ? 'bg-violet-500' : 'bg-zinc-700',
                ].join(' ')}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
