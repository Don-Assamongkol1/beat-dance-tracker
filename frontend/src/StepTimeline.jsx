import { useEffect, useRef, useCallback } from 'react'

const STEPS_H = 80

export default function StepTimeline({ beats, steps, duration, videoRef, computeWindow }) {
  const canvasRef = useRef(null)
  const rafRef = useRef(null)

  useEffect(() => {
    if (!beats || !duration || !computeWindow) return

    function tick() {
      const canvas = canvasRef.current
      if (!canvas) { rafRef.current = requestAnimationFrame(tick); return }

      if (!canvas.width) {
        canvas.width = canvas.clientWidth || 800
        canvas.height = STEPS_H
      }

      const W = canvas.width
      const ctx = canvas.getContext('2d')
      ctx.clearRect(0, 0, W, STEPS_H)
      ctx.fillStyle = '#18181b'
      ctx.fillRect(0, 0, W, STEPS_H)

      const t = videoRef.current?.currentTime ?? 0
      const win = computeWindow(t)
      if (!win) { rafRef.current = requestAnimationFrame(tick); return }

      const winDuration = win.end - win.start
      const toX = (time) => ((time - win.start) / winDuration) * W

      // Beat marker lines full height
      for (const beat of beats) {
        if (beat.time < win.start - 0.01 || beat.time > win.end + 0.01) continue
        const x = toX(beat.time)
        const isOne = beat.count === 1
        ctx.fillStyle = isOne ? '#8b5cf6' : '#3f3f46'
        ctx.fillRect(x - 0.5, 0, 1, STEPS_H)
        ctx.fillStyle = isOne ? '#a78bfa' : '#71717a'
        ctx.font = isOne ? 'bold 12px system-ui' : '10px system-ui'
        ctx.textAlign = 'center'
        ctx.fillText(String(beat.count), x, STEPS_H - 6)
      }

      // Step ellipses — R in upper band, L in lower band
      for (const step of (steps ?? [])) {
        if (step.time < win.start - 0.01 || step.time > win.end + 0.01) continue
        const x = toX(step.time)
        const isR = step.foot === 'R'
        const cy = isR ? STEPS_H * 0.27 : STEPS_H * 0.62
        ctx.fillStyle = isR ? '#f97316' : '#22d3ee'
        ctx.beginPath()
        ctx.ellipse(x, cy, 14, 10, 0, 0, Math.PI * 2)
        ctx.fill()
        ctx.fillStyle = 'white'
        ctx.font = 'bold 10px system-ui'
        ctx.textAlign = 'center'
        ctx.fillText(step.foot, x, cy + 4)
      }

      // Playhead
      const px = toX(t)
      if (px >= 0 && px <= W) {
        ctx.fillStyle = 'rgba(255,255,255,0.85)'
        ctx.fillRect(px - 0.5, 0, 1, STEPS_H)
        ctx.beginPath()
        ctx.moveTo(px - 4, 0)
        ctx.lineTo(px + 4, 0)
        ctx.lineTo(px, 6)
        ctx.fillStyle = 'white'
        ctx.fill()
      }

      rafRef.current = requestAnimationFrame(tick)
    }

    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [beats, steps, duration, videoRef, computeWindow])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const observer = new ResizeObserver(() => {
      if (canvasRef.current) canvasRef.current.width = 0
    })
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [])

  // Drag-to-scrub within the window locked at drag start (prevents window jumping mid-drag)
  const handleMouseDown = useCallback((e) => {
    if (!videoRef.current || !duration || !computeWindow) return
    const win = computeWindow(videoRef.current.currentTime)
    if (!win) return
    const canvas = canvasRef.current
    const seek = (ev) => {
      const rect = canvas.getBoundingClientRect()
      const frac = Math.max(0, Math.min((ev.clientX - rect.left) / rect.width, 1))
      videoRef.current.currentTime = win.start + frac * (win.end - win.start)
    }
    seek(e)
    const onMove = (ev) => seek(ev)
    const onUp = () => {
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
    }
    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
  }, [videoRef, duration, computeWindow])

  if (!beats) return null

  return (
    <canvas
      ref={canvasRef}
      height={STEPS_H}
      onMouseDown={handleMouseDown}
      className="w-full rounded cursor-pointer bg-zinc-900"
      style={{ height: STEPS_H, display: 'block' }}
    />
  )
}
