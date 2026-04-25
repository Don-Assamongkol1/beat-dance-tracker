import { useEffect, useRef, useCallback } from 'react'

const WAVEFORM_H = 80   // px — waveform area
const MARKER_H  = 30   // px — beat marker area
const TOTAL_H   = WAVEFORM_H + MARKER_H

/** Pre-render waveform + beat markers to an offscreen canvas.
 *  beats: salsa 8-count [{time, count}]  OR raw madmom [{time, beat_in_bar}]
 *  mode: 'salsa' (default) | 'raw'
 */
function drawStatic(offscreen, samples, duration, beats, mode = 'salsa') {
  const ctx = offscreen.getContext('2d')
  const W = offscreen.width
  ctx.clearRect(0, 0, W, TOTAL_H)

  // — Waveform —
  const samplesPerPixel = Math.ceil(samples.length / W)
  ctx.fillStyle = '#52525b'

  for (let x = 0; x < W; x++) {
    const start = x * samplesPerPixel
    const end = Math.min(start + samplesPerPixel, samples.length)
    let min = 0, max = 0
    for (let i = start; i < end; i++) {
      if (samples[i] < min) min = samples[i]
      if (samples[i] > max) max = samples[i]
    }
    const mid = WAVEFORM_H / 2
    const yTop = mid - max * mid
    const yBot = mid - min * mid
    ctx.fillRect(x, yTop, 1, Math.max(1, yBot - yTop))
  }

  if (!beats || !duration) return

  // — Beat markers —
  for (const beat of beats) {
    const x = Math.round((beat.time / duration) * W)

    if (mode === 'raw') {
      // Raw madmom: beat_in_bar 1 = downbeat (violet), 2-4 = gray ticks
      const isDownbeat = beat.beat_in_bar === 1
      ctx.fillStyle = isDownbeat ? '#8b5cf6' : '#3f3f46'
      const lineH = isDownbeat ? 22 : 11
      ctx.fillRect(x, WAVEFORM_H, 1, lineH)
      if (isDownbeat) {
        ctx.fillStyle = '#a78bfa'
        ctx.font = 'bold 9px system-ui'
        ctx.textAlign = 'center'
        ctx.fillText(String(beat.beat_in_bar), x, TOTAL_H - 2)
      }
    } else {
      // Salsa 8-count: count 1 = phrase start (violet), others gray
      const isOne = beat.count === 1
      ctx.fillStyle = isOne ? '#8b5cf6' : '#3f3f46'
      const lineH = isOne ? 22 : 11
      ctx.fillRect(x, WAVEFORM_H, 1, lineH)
      if (isOne) {
        ctx.fillStyle = '#a78bfa'
        ctx.font = 'bold 9px system-ui'
        ctx.textAlign = 'center'
        ctx.fillText('1', x, TOTAL_H - 2)
      }
    }
  }
}

export default function WaveformDisplay({ samples, duration, beats, videoRef, label = 'Audio + beats', mode = 'salsa', computeWindow }) {
  const canvasRef = useRef(null)
  const offscreenRef = useRef(null)
  const rafRef = useRef(null)

  // Rebuild offscreen canvas whenever samples or beats change
  useEffect(() => {
    if (!samples || !duration) return
    const canvas = canvasRef.current
    if (!canvas) return

    const W = canvas.clientWidth || canvas.offsetWidth || 800
    canvas.width = W
    canvas.height = TOTAL_H

    const offscreen = document.createElement('canvas')
    offscreen.width = W
    offscreen.height = TOTAL_H
    offscreenRef.current = offscreen

    drawStatic(offscreen, samples, duration, beats, mode)
  }, [samples, duration, beats])

  // rAF loop — blit offscreen + draw playhead
  useEffect(() => {
    if (!samples) return

    function tick() {
      const canvas = canvasRef.current
      const offscreen = offscreenRef.current
      if (!canvas || !offscreen) {
        rafRef.current = requestAnimationFrame(tick)
        return
      }

      const ctx = canvas.getContext('2d')
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      ctx.drawImage(offscreen, 0, 0)

      // Playhead
      const t = videoRef.current?.currentTime ?? 0
      const x = Math.round((t / duration) * canvas.width)

      // Discrete window highlight (stepsRectangle zoom region)
      if (computeWindow) {
        const win = computeWindow(t)
        if (win) {
          const wx1 = Math.round((win.start / duration) * canvas.width)
          const wx2 = Math.round((win.end / duration) * canvas.width)
          ctx.fillStyle = 'rgba(139,92,246,0.18)'
          ctx.fillRect(wx1, 0, wx2 - wx1, TOTAL_H)
          ctx.strokeStyle = 'rgba(139,92,246,0.7)'
          ctx.lineWidth = 1
          ctx.strokeRect(wx1 + 0.5, 0.5, wx2 - wx1 - 1, TOTAL_H - 1)
        }
      }

      // Played-region tint
      if (x > 0) {
        ctx.fillStyle = 'rgba(255,255,255,0.12)'
        ctx.fillRect(0, 0, x, TOTAL_H)
      }
      ctx.fillStyle = 'rgba(255,255,255,0.9)'
      ctx.fillRect(x, 0, 1, TOTAL_H)

      // Triangle at top of playhead
      ctx.beginPath()
      ctx.moveTo(x - 4, 0)
      ctx.lineTo(x + 4, 0)
      ctx.lineTo(x, 6)
      ctx.fillStyle = 'white'
      ctx.fill()

      rafRef.current = requestAnimationFrame(tick)
    }

    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [samples, duration, videoRef])

  const handleMouseDown = useCallback((e) => {
    if (!videoRef.current || !duration) return
    const canvas = canvasRef.current
    const seek = (ev) => {
      const rect = canvas.getBoundingClientRect()
      const x = Math.max(0, Math.min(ev.clientX - rect.left, rect.width))
      videoRef.current.currentTime = (x / rect.width) * duration
    }
    seek(e)
    const onMove = (ev) => seek(ev)
    const onUp = () => {
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
    }
    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
  }, [videoRef, duration])

  if (!samples) return null

  return (
    <div className="w-full mt-2">
      <p className="text-zinc-600 text-xs uppercase tracking-wide mb-1">{label}</p>
      <canvas
        ref={canvasRef}
        height={TOTAL_H}
        onMouseDown={handleMouseDown}
        className="w-full rounded cursor-pointer bg-zinc-900"
        style={{ height: TOTAL_H, display: 'block' }}
      />
    </div>
  )
}
