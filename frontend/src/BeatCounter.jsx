import { useEffect, useRef, useState } from 'react'

// Given a list of beat objects [{time, count}] and a currentTime in seconds,
// returns the count (1-8) of the beat that is currently active.
function getActiveBeat(beats, currentTime) {
  if (!beats || beats.length === 0) return null
  let active = null
  for (const beat of beats) {
    if (beat.time <= currentTime) {
      active = beat.count
    } else {
      break
    }
  }
  return active
}

export default function BeatCounter({ beats, videoRef }) {
  const [activeBeat, setActiveBeat] = useState(null)
  const rafRef = useRef(null)

  useEffect(() => {
    function tick() {
      if (videoRef.current) {
        const currentTime = videoRef.current.currentTime
        setActiveBeat(getActiveBeat(beats, currentTime))
      }
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [beats, videoRef])

  return (
    <div className="flex items-center justify-center gap-3 mt-6">
      {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => {
        const isActive = activeBeat === n
        // Counts 1 and 5 are the "on2" clave beats — highlight them differently
        const isDownbeat = n === 1 || n === 5
        return (
          <div
            key={n}
            className={[
              'flex items-center justify-center w-10 h-10 text-lg rounded-lg font-bold transition-colors duration-75 select-none',
              isActive
                ? 'bg-violet-500 text-white'
                : isDownbeat
                ? 'bg-zinc-700 text-violet-300'
                : 'bg-zinc-800 text-zinc-400',
            ].join(' ')}
          >
            {n}
          </div>
        )
      })}
    </div>
  )
}
