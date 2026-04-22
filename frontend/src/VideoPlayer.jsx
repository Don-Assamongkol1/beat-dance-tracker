import { useRef, useState, useEffect } from 'react'

// Maps body-part names to their 0-based position in the keypoints array returned by /api/pose.
// Mirrors BodyKeypointIndex in pose_analyzer.py — update both together.
const BODY_KEYPOINT_INDICES = Object.freeze({
  nose:           0,
  leftShoulder:   1, rightShoulder:  2,
  leftElbow:      3, rightElbow:     4,
  leftWrist:      5, rightWrist:     6,
  leftHip:        7, rightHip:       8,
  leftKnee:       9, rightKnee:      10,
  leftAnkle:      11, rightAnkle:    12,
  leftHeel:       13, rightHeel:     14,
})

const SKELETON_EDGES = Object.freeze([
  // torso
  [BODY_KEYPOINT_INDICES.leftShoulder,  BODY_KEYPOINT_INDICES.rightShoulder],
  [BODY_KEYPOINT_INDICES.leftHip,       BODY_KEYPOINT_INDICES.rightHip],
  [BODY_KEYPOINT_INDICES.leftShoulder,  BODY_KEYPOINT_INDICES.leftHip],
  [BODY_KEYPOINT_INDICES.rightShoulder, BODY_KEYPOINT_INDICES.rightHip],
  // head to shoulders (approximate neck)
  [BODY_KEYPOINT_INDICES.nose,          BODY_KEYPOINT_INDICES.leftShoulder],
  [BODY_KEYPOINT_INDICES.nose,          BODY_KEYPOINT_INDICES.rightShoulder],
  // left arm
  [BODY_KEYPOINT_INDICES.leftShoulder,  BODY_KEYPOINT_INDICES.leftElbow],
  [BODY_KEYPOINT_INDICES.leftElbow,     BODY_KEYPOINT_INDICES.leftWrist],
  // right arm
  [BODY_KEYPOINT_INDICES.rightShoulder, BODY_KEYPOINT_INDICES.rightElbow],
  [BODY_KEYPOINT_INDICES.rightElbow,    BODY_KEYPOINT_INDICES.rightWrist],
  // left leg
  [BODY_KEYPOINT_INDICES.leftHip,       BODY_KEYPOINT_INDICES.leftKnee],
  [BODY_KEYPOINT_INDICES.leftKnee,      BODY_KEYPOINT_INDICES.leftAnkle],
  [BODY_KEYPOINT_INDICES.leftAnkle,     BODY_KEYPOINT_INDICES.leftHeel],
  // right leg
  [BODY_KEYPOINT_INDICES.rightHip,      BODY_KEYPOINT_INDICES.rightKnee],
  [BODY_KEYPOINT_INDICES.rightKnee,     BODY_KEYPOINT_INDICES.rightAnkle],
  [BODY_KEYPOINT_INDICES.rightAnkle,    BODY_KEYPOINT_INDICES.rightHeel],
])

const TRACKER_PALETTE = [
  '#22c55e', '#f97316', '#3b82f6', '#a855f7',
  '#ec4899', '#14b8a6', '#eab308', '#ef4444',
]
const ALL_PERSONS_COLOR = 'rgba(234, 179, 8, 0.75)'

function getPersonColor(person, idx) {
  const id = person.track_id ?? idx
  return TRACKER_PALETTE[id % TRACKER_PALETTE.length]
}

// Returns the rendered video area within a canvas (accounts for letterboxing from object-fit:contain)
function getLetterboxBounds(videoWidth, videoHeight, canvasW, canvasH) {
  if (!videoWidth || !videoHeight) return { x: 0, y: 0, w: canvasW, h: canvasH }
  const videoAspect = videoWidth / videoHeight
  const canvasAspect = canvasW / canvasH
  if (videoAspect > canvasAspect) {
    const h = canvasW / videoAspect
    return { x: 0, y: (canvasH - h) / 2, w: canvasW, h }
  } else {
    const w = canvasH * videoAspect
    return { x: (canvasW - w) / 2, y: 0, w, h: canvasH }
  }
}

function drawDot(ctx, x, y, radius, color) {
  ctx.save()
  ctx.fillStyle = color
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, Math.PI * 2)
  ctx.fill()
  ctx.strokeStyle = '#ffffff'
  ctx.lineWidth = 1.5
  ctx.stroke()
  ctx.restore()
}

function drawSkeleton(ctx, keypoints, color, ox, oy, renderWidth, renderHeight) {
  // Minimum confidence score (0–1) for a keypoint to be drawn.
  // 0.00–0.10: no signal — joint fully occluded or outside frame
  // 0.10–0.30: weak/guessed — model inferring position from body context, often wrong
  // 0.30–0.60: moderate — partially visible, roughly correct
  // 0.60–0.90: good — joint clearly visible and well localized
  // 0.90–1.00: very high — unobscured, precise detection
  const MIN_KEYPOINT_SCORE = 0.9
  ctx.save()
  ctx.strokeStyle = color
  ctx.lineWidth = 2
  ctx.globalAlpha = 0.75
  for (const [indexA, indexB] of SKELETON_EDGES) {
    const pointA = keypoints[indexA], pointB = keypoints[indexB]
    if (!pointA || !pointB || pointA[2] < MIN_KEYPOINT_SCORE || pointB[2] < MIN_KEYPOINT_SCORE) continue
    ctx.beginPath()
    ctx.moveTo(ox + pointA[0] * renderWidth, oy + pointA[1] * renderHeight)
    ctx.lineTo(ox + pointB[0] * renderWidth, oy + pointB[1] * renderHeight)
    ctx.stroke()
  }
  ctx.restore()
  for (const point of keypoints) {
    if (!point || point[2] < MIN_KEYPOINT_SCORE) continue
    drawDot(ctx, ox + point[0] * renderWidth, oy + point[1] * renderHeight, 1, color)
  }
}

function drawFrame(ctx, frameData, canvasW, canvasH, videoW, videoH) {
  ctx.clearRect(0, 0, canvasW, canvasH)
  if (!frameData) return

  const dpr = window.devicePixelRatio || 1
  ctx.save()
  ctx.scale(dpr, dpr)
  const cssW = canvasW / dpr
  const cssH = canvasH / dpr
  const { x: ox, y: oy, w: rw, h: rh } = getLetterboxBounds(videoW, videoH, cssW, cssH)

  frameData.all_persons?.forEach((det) => {
    if (!det.bbox) return
    const [bx1, by1, bx2, by2] = det.bbox
    ctx.save()
    ctx.strokeStyle = ALL_PERSONS_COLOR
    ctx.lineWidth = 1
    ctx.strokeRect(ox + bx1 * rw, oy + by1 * rh, (bx2 - bx1) * rw, (by2 - by1) * rh)
    ctx.fillStyle = ALL_PERSONS_COLOR
    ctx.font = '11px sans-serif'
    ctx.fillText(`#${det.person_id}`, ox + bx1 * rw + 3, oy + by1 * rh + 12)
    ctx.restore()
  })

  frameData.persons.forEach((person, dancerIdx) => {
    const dancerColor = getPersonColor(person, dancerIdx)

    if (person.bbox && !person.keypoints?.length) {
      const [bx1, by1, bx2, by2] = person.bbox
      const bboxX = ox + bx1 * rw
      const bboxY = oy + by1 * rh
      ctx.save()
      ctx.strokeStyle = dancerColor
      ctx.lineWidth = 2
      ctx.strokeRect(bboxX, bboxY, (bx2 - bx1) * rw, (by2 - by1) * rh)
      ctx.fillStyle = dancerColor
      ctx.font = 'bold 13px sans-serif'
      ctx.fillText(person.track_id != null ? String(person.track_id) : String(dancerIdx + 1), bboxX + 4, bboxY + 14)
      ctx.restore()
    }

    if (person.keypoints?.length > 0) {
      drawSkeleton(ctx, person.keypoints, dancerColor, ox, oy, rw, rh)
    }
  })
  ctx.restore()
}

function formatTime(secs) {
  if (!isFinite(secs) || secs < 0) return '0:00'
  const s = Math.floor(secs)
  const m = Math.floor(s / 60)
  const h = Math.floor(m / 60)
  const ss = String(s % 60).padStart(2, '0')
  const mm = h > 0 ? String(m % 60).padStart(2, '0') : String(m % 60)
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`
}

export default function VideoPlayer({ onVideoReady, videoRef, poseData, loadFileRef }) {
  const fileInputRef = useRef(null)
  const canvasRef = useRef(null)
  const timeOverlayRef = useRef(null)
  const lastFrameRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [hasVideo, setHasVideo] = useState(false)

  function loadFile(file) {
    if (!file || !file.type.startsWith('video/')) return
    const url = URL.createObjectURL(file)
    videoRef.current.src = url
    videoRef.current.load()
    setHasVideo(true)
    onVideoReady(file)
  }

  if (loadFileRef) loadFileRef.current = loadFile

  function handleFileChange(e) { loadFile(e.target.files[0]) }
  function handleDrop(e) { e.preventDefault(); setDragging(false); loadFile(e.dataTransfer.files[0]) }
  function handleDragOver(e) { e.preventDefault(); setDragging(true) }
  function handleDragLeave() { setDragging(false) }

  // Keep canvas sized to the video element's rendered dimensions
  useEffect(() => {
    if (!hasVideo || !videoRef.current || !canvasRef.current) return
    const video = videoRef.current
    const canvas = canvasRef.current

    function syncSize() {
      const dpr = window.devicePixelRatio || 1
      canvas.width = video.clientWidth * dpr
      canvas.height = video.clientHeight * dpr
      canvas.style.width = video.clientWidth + 'px'
      canvas.style.height = video.clientHeight + 'px'
    }

    video.addEventListener('loadedmetadata', syncSize)
    const ro = new ResizeObserver(syncSize)
    ro.observe(video)
    syncSize()

    return () => {
      video.removeEventListener('loadedmetadata', syncSize)
      ro.disconnect()
    }
  }, [hasVideo, videoRef])

  // RAF loop: update time overlay
  useEffect(() => {
    if (!hasVideo || !videoRef.current || !timeOverlayRef.current) return
    let rafId
    function tick() {
      const v = videoRef.current
      if (v && timeOverlayRef.current) {
        timeOverlayRef.current.textContent = `${formatTime(v.currentTime)} / ${formatTime(v.duration)}`
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [hasVideo, videoRef])

  // RAF loop: draw pose/tracker overlay for current video time
  useEffect(() => {
    if (!poseData || !canvasRef.current || !videoRef.current) return

    lastFrameRef.current = null
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    const { fps, frames, width: videoW, height: videoH } = poseData
    let rafId

    function tick() {
      const currentTime = videoRef.current?.currentTime ?? 0
      const frameIdx = Math.min(Math.round(currentTime * fps), frames.length - 1)
      const frameData = frames[frameIdx]
      if (frameData) lastFrameRef.current = frameData
      drawFrame(ctx, lastFrameRef.current, canvas.width, canvas.height, videoW, videoH)
      rafId = requestAnimationFrame(tick)
    }

    rafId = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(rafId)
      ctx.clearRect(0, 0, canvas.width, canvas.height)
    }
  }, [poseData, videoRef])

  return (
    <div className="flex flex-col items-center gap-4 w-full">
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => !hasVideo && fileInputRef.current.click()}
        className={[
          'w-full rounded-xl border-2 border-dashed transition-colors flex flex-col items-center justify-center gap-2 cursor-pointer',
          hasVideo ? 'border-transparent cursor-default' : 'p-8',
          dragging
            ? 'border-violet-400 bg-violet-950'
            : hasVideo
            ? ''
            : 'border-zinc-600 hover:border-violet-500 hover:bg-zinc-900',
        ].join(' ')}
      >
        {!hasVideo && (
          <>
            <svg xmlns="http://www.w3.org/2000/svg" className="w-10 h-10 text-zinc-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
            </svg>
            <p className="text-zinc-400 text-sm">
              {dragging ? 'Drop to upload' : 'Drag & drop a video, or click to browse'}
            </p>
          </>
        )}

        {/* Video + canvas overlay in a relative container */}
        <div style={{ position: 'relative', display: hasVideo ? 'inline-block' : 'none' }}>
          <video
            ref={videoRef}
            controls
            className="rounded-xl bg-black"
            style={{ display: 'block', height: '40vh', width: 'auto', maxWidth: '100%' }}
          />
          <canvas
            ref={canvasRef}
            style={{ position: 'absolute', top: 0, left: 0, pointerEvents: 'none', borderRadius: '0.75rem' }}
          />
          <div
            ref={timeOverlayRef}
            className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-white text-xs font-mono pointer-events-none select-none"
          />
        </div>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={handleFileChange}
      />
    </div>
  )
}
