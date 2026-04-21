import { useRef, useState, useEffect, useCallback } from 'react'
import VideoPlayer from './VideoPlayer'
import WaveformDisplay from './WaveformDisplay'
import StepTimeline from './StepTimeline'
import { extractAudioFromVideo } from './extractAudio'
import { analyzeLibrosa, analyzeMadmom, analyzePose } from './api'

const FEATURES = {
  librosa: false,
}

function InfoTooltip({ text }) {
  const [visible, setVisible] = useState(false)
  return (
    <span className="relative inline-flex items-center">
      <button
        onMouseEnter={() => setVisible(true)}
        onMouseLeave={() => setVisible(false)}
        onFocus={() => setVisible(true)}
        onBlur={() => setVisible(false)}
        className="w-4 h-4 rounded-full bg-zinc-700 hover:bg-zinc-600 text-zinc-300 text-[10px] font-bold leading-none flex items-center justify-center cursor-default focus:outline-none"
        aria-label="More information"
      >
        i
      </button>
      {visible && (
        <span className="absolute left-5 top-0 z-50 w-64 rounded bg-zinc-800 border border-zinc-700 text-zinc-300 text-xs normal-case tracking-normal font-normal p-2 shadow-lg">
          {text}
        </span>
      )}
    </span>
  )
}

function PlayheadOverlay({ videoRef, duration }) {
  const lineRef = useRef(null)

  useEffect(() => {
    let rafId
    function tick() {
      if (lineRef.current && videoRef.current && duration) {
        const pct = (videoRef.current.currentTime / duration) * 100
        lineRef.current.style.left = `${pct}%`
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [videoRef, duration])

  return (
    <div
      ref={lineRef}
      className="absolute top-0 bottom-0 w-px bg-white/70 pointer-events-none z-10"
      style={{ left: '0%' }}
    />
  )
}

export default function App() {
  const videoRef = useRef(null)
  const videoPlayerLoadRef = useRef(null)
  const [hasVideo, setHasVideo] = useState(false)
  const [audioMeta, setAudioMeta] = useState(null)

  // Librosa state
  const [librosaRawBeats, setLibrosaRawBeats] = useState(null)
  const [librosaBpm, setLibrosaBpm] = useState(null)
  const [librosaShift, setLibrosaShift] = useState(0)
  const [librosaStatus, setLibrosaStatus] = useState(null)

  // Madmom state
  const [madmomBeats, setMadmomBeats] = useState(null)
  const [madmomDownbeats, setMadmomDownbeats] = useState(null)
  const [madmomBpm, setMadmomBpm] = useState(null)
  const [madmomStatus, setMadmomStatus] = useState(null)
  const [doubleDownbeats, setDoubleDownbeats] = useState(false)

  // Pose state
  const [footTrackingEnabled, setFootTrackingEnabled] = useState(false)
  const [showDancerBorders, setShowDancerBorders] = useState(true)
  const [poseData, setPoseData] = useState(null)
  const [poseStatus, setPoseStatus] = useState(null)
  const [poseDuration, setPoseDuration] = useState(null)  // null = full video
  const currentVideoFileRef = useRef(null)

  function runPoseAnalysis(videoFile, duration = poseDuration) {
    setPoseStatus('analyzing')
    analyzePose(videoFile, duration)
      .then(result => { setPoseData(result); setPoseStatus('done') })
      .catch(err => { console.error('Pose analysis failed:', err); setPoseStatus('error') })
  }

  function toggleFootTracking() {
    setFootTrackingEnabled(prev => {
      const next = !prev
      if (next && currentVideoFileRef.current && !poseData && poseStatus !== 'analyzing') {
        runPoseAnalysis(currentVideoFileRef.current)
      }
      if (!next) {
        setPoseData(null)
        setPoseStatus(null)
      }
      return next
    })
  }

  async function handleVideoReady(videoFile) {
    currentVideoFileRef.current = videoFile
    setHasVideo(true)
    setAudioMeta(null)
    setLibrosaRawBeats(null)
    setLibrosaBpm(null)
    setLibrosaShift(0)
    setLibrosaStatus(null)
    setMadmomBeats(null)
    setMadmomDownbeats(null)
    setMadmomBpm(null)
    setMadmomStatus(null)
    setPoseData(null)
    setPoseStatus(null)

    // Pose analysis only if foot tracking is enabled
    if (footTrackingEnabled) {
      runPoseAnalysis(videoFile)
    }

    try {
      setLibrosaStatus('extracting')
      setMadmomStatus('extracting')
      const { wavBlob, samples, duration, sampleRate } = await extractAudioFromVideo(videoFile)
      setAudioMeta({ samples, duration, sampleRate })

      // Run analyses in parallel from the same WAV
      await Promise.allSettled([
        (async () => {
          if (!FEATURES.librosa) return
          try {
            setLibrosaStatus('analyzing')
            const result = await analyzeLibrosa(wavBlob)
            setLibrosaRawBeats(result.beats)
            setLibrosaBpm(result.bpm)
            setLibrosaStatus('done')
          } catch (err) {
            console.error('Librosa failed:', err)
            setLibrosaStatus('error')
          }
        })(),
        (async () => {
          try {
            setMadmomStatus('analyzing')
            const result = await analyzeMadmom(wavBlob)
            setMadmomBeats(result.beats)
            setMadmomDownbeats(result.downbeats)
            setMadmomBpm(result.bpm)
            setMadmomStatus('done')
          } catch (err) {
            console.error('Madmom failed:', err)
            setMadmomStatus('error')
          }
        })(),
      ])
    } catch (err) {
      console.error(err)
      setLibrosaStatus('error')
      setMadmomStatus('error')
    }
  }

  // ?dev=linda-mujer or ?dev=fast-song → auto-load test video from backend
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const dev = params.get('dev')
    if (!dev) return
    const url = `http://localhost:8000/api/dev/${dev}`
    setPoseDuration(10)
    fetch(url)
      .then(r => r.blob())
      .then(blob => {
        const file = new File([blob], 'test-video.mp4', { type: blob.type || 'video/mp4' })
        setFootTrackingEnabled(true)
        videoPlayerLoadRef.current?.(file)
      })
      .catch(err => console.error('Dev auto-load failed:', err))
  }, [])

  // Spacebar → play/pause
  useEffect(() => {
    function onKey(e) {
      if (e.code === 'Space' && videoRef.current) {
        e.preventDefault()
        videoRef.current.paused ? videoRef.current.play() : videoRef.current.pause()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Librosa beats: every 4th beat from shift gets count=1
  const librosaBeats = librosaRawBeats?.map((t, i) => ({
    time: t,
    count: ((i - librosaShift) % 4 + 4) % 4 === 0 ? 1 : 2,
  }))

  // Madmom beats: count=1 on every native downbeat; when doubleDownbeats is on, also 4 beats after each downbeat
  const madmomDownbeatSet = new Set((madmomDownbeats ?? []).map(t => Math.round(t * 1000)))
  const madmomDownbeatIndices = new Set()
  if (madmomBeats) {
    madmomBeats.forEach((t, i) => {
      if (madmomDownbeatSet.has(Math.round(t * 1000))) {
        madmomDownbeatIndices.add(i)
        if (doubleDownbeats) madmomDownbeatIndices.add(i + 4)
      }
    })
  }
  const madmomBeatsForDisplay = madmomBeats?.map((t, i) => ({
    time: t,
    count: madmomDownbeatIndices.has(i) ? 1 : 2,
  }))

  // Stub step data: one step per beat, alternating R/L
  const stubSteps = madmomBeatsForDisplay?.map((beat, i) => ({
    time: beat.time,
    foot: i % 2 === 0 ? 'R' : 'L',
  }))

  // Discrete 8-bar window anchored to actual beat-1 positions.
  // Groups phrase starts (beat count===1) in sets of 4 (4 salsa phrases = 8 bars of 4/4).
  // Window jumps when the playhead reaches the first beat-1 of the next group.
  const computeWindow = useCallback((t) => {
    if (!madmomBeatsForDisplay?.length || !audioMeta?.duration) return null

    const phraseStarts = madmomBeatsForDisplay
      .filter(b => b.count === 1)
      .map(b => b.time)

    if (!phraseStarts.length) return null

    const PHRASES_PER_WINDOW = 4  // 4 salsa phrases = 8 bars of 4/4

    // How many phrase starts have we passed (including the current one)?
    const passedCount = phraseStarts.filter(t2 => t2 <= t).length
    const windowIdx = Math.max(0, Math.floor((passedCount - 1) / PHRASES_PER_WINDOW))

    const startIdx = windowIdx * PHRASES_PER_WINDOW
    const endIdx = startIdx + PHRASES_PER_WINDOW

    // Shift window left by half a beat so the first "1" marker isn't flush with the edge
    const beatInterval = madmomBeatsForDisplay.length > 1
      ? (madmomBeatsForDisplay[madmomBeatsForDisplay.length - 1].time - madmomBeatsForDisplay[0].time) / (madmomBeatsForDisplay.length - 1)
      : 0.35
    const halfBeat = beatInterval / 2

    const start = Math.max(0, (phraseStarts[startIdx] ?? 0) - halfBeat)
    const end = phraseStarts[endIdx] ?? audioMeta.duration

    return { start, end: Math.min(end, audioMeta.duration) }
  }, [madmomBeatsForDisplay, audioMeta?.duration])

  const statusLabel = (s) => ({
    extracting: 'Extracting audio...',
    analyzing: 'Detecting beats...',
    error: 'Failed.',
  })[s] ?? null

  return (
    <div className="min-h-screen flex flex-col items-center px-4 py-10 gap-8">
      <header className="text-center">
        <h1 className="text-3xl font-bold text-white tracking-tight">Beat Dance Tracker</h1>
        <p className="text-zinc-400 mt-1 text-sm">Upload a dance video to check your timing</p>
      </header>

      <main className="w-full max-w-3xl flex flex-col items-center gap-6">
        <VideoPlayer videoRef={videoRef} onVideoReady={handleVideoReady} poseData={poseData} loadFileRef={videoPlayerLoadRef} showDancerBorders={showDancerBorders} />

        {/* Foot tracking toggle + duration selector */}
        <div className="self-start flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-2">
            <button
              onClick={toggleFootTracking}
              className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors focus:outline-none ${footTrackingEnabled ? 'bg-violet-600' : 'bg-zinc-700'}`}
              role="switch"
              aria-checked={footTrackingEnabled}
            >
              <span className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${footTrackingEnabled ? 'translate-x-[18px]' : 'translate-x-[2px]'}`} />
            </button>
            <span className="text-zinc-400 text-sm">Foot tracking</span>
            <InfoTooltip text="Sends the video to the backend for pose estimation (RTMW-x). Detects foot keypoints frame-by-frame. Slow — takes 10–30s depending on video length." />
          </div>
          {footTrackingEnabled && (
            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowDancerBorders(v => !v)}
                className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors focus:outline-none ${showDancerBorders ? 'bg-violet-600' : 'bg-zinc-700'}`}
                role="switch"
                aria-checked={showDancerBorders}
              >
                <span className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${showDancerBorders ? 'translate-x-[18px]' : 'translate-x-[2px]'}`} />
              </button>
              <span className="text-zinc-400 text-sm">Dancer borders</span>
            </div>
          )}
          {footTrackingEnabled && (
            <div className="flex items-center gap-1">
              {[10, 20, null].map((secs) => (
                <button
                  key={secs ?? 'full'}
                  onClick={() => {
                    setPoseDuration(secs)
                    if (currentVideoFileRef.current) {
                      setPoseData(null)
                      runPoseAnalysis(currentVideoFileRef.current, secs)
                    }
                  }}
                  className={[
                    'px-2 py-0.5 rounded text-xs font-medium transition-colors',
                    poseDuration === secs
                      ? 'bg-violet-600 text-white'
                      : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white',
                  ].join(' ')}
                >
                  {secs === null ? 'Full' : `${secs}s`}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Status spinners */}
        {poseStatus && poseStatus !== 'done' && (
          <div className="flex items-center gap-2 text-zinc-400 text-sm self-start">
            <span className="animate-spin inline-block">⏳</span>
            Pose: {poseStatus === 'analyzing' ? 'Detecting foot positions...' : 'Failed.'}
          </div>
        )}
        {FEATURES.librosa && librosaStatus && librosaStatus !== 'done' && (
          <div className="flex items-center gap-2 text-zinc-400 text-sm self-start">
            <span className="animate-spin inline-block">⏳</span>
            Librosa: {statusLabel(librosaStatus)}
          </div>
        )}
        {madmomStatus && madmomStatus !== 'done' && (
          <div className="flex items-center gap-2 text-zinc-400 text-sm self-start">
            <span className="animate-spin inline-block">⏳</span>
            Madmom: {statusLabel(madmomStatus)}
          </div>
        )}

        {/* Waveform rows — wrapped in a relative container so the playhead spans both */}
        {(FEATURES.librosa && librosaBeats || madmomBeatsForDisplay) && (
          <div className="w-full relative flex flex-col gap-6">
            {FEATURES.librosa && librosaBeats && (
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-zinc-500 text-xs uppercase tracking-wide flex items-center gap-1">
                    Librosa{librosaBpm ? ` — ${librosaBpm} BPM` : ''}
                    <InfoTooltip text="Librosa uses a spectral flux onset envelope + dynamic programming to find a globally consistent tempo and beat grid. The beat '1' is inferred by cycling the detected beats into 8-count salsa phrases — it picks whichever alignment best matches strong onset energy." />
                  </span>
                  <div className="flex items-center gap-1">
                    <span className="text-zinc-600 text-xs mr-1">Shift 1s</span>
                    <button
                      onClick={() => setLibrosaShift(s => ((s - 1) % 4 + 4) % 4)}
                      className="w-7 h-7 rounded bg-zinc-800 hover:bg-zinc-700 text-white text-sm font-bold transition-colors"
                    >
                      ←
                    </button>
                    <button
                      onClick={() => setLibrosaShift(s => (s + 1) % 4)}
                      className="w-7 h-7 rounded bg-zinc-800 hover:bg-zinc-700 text-white text-sm font-bold transition-colors"
                    >
                      →
                    </button>
                  </div>
                </div>
                <WaveformDisplay
                  label=""
                  samples={audioMeta?.samples}
                  duration={audioMeta?.duration}
                  beats={librosaBeats}
                  videoRef={videoRef}
                />
              </div>
            )}

            {madmomBeatsForDisplay && (
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-zinc-500 text-xs uppercase tracking-wide flex items-center gap-1">
                    Madmom — Neural Beat+Downbeat{madmomBpm ? ` — ${madmomBpm} BPM` : ''}
                    <InfoTooltip text="Madmom uses two recurrent neural networks: one detects individual beat positions, and a second (DBN-based) jointly tracks both the beat and the downbeat (beat 1 of each bar). The downbeat is the '1' shown in violet — it's predicted directly from audio, not inferred from a phrase offset." />
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="text-zinc-600 text-xs">Double downbeats</span>
                    <button
                      onClick={() => setDoubleDownbeats(d => !d)}
                      className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors focus:outline-none ${doubleDownbeats ? 'bg-violet-600' : 'bg-zinc-700'}`}
                      role="switch"
                      aria-checked={doubleDownbeats}
                    >
                      <span className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${doubleDownbeats ? 'translate-x-[18px]' : 'translate-x-[2px]'}`} />
                    </button>
                  </div>
                </div>
                {/* stepsRectangle: zoomed into the current 8-bar window */}
                <StepTimeline
                  beats={madmomBeatsForDisplay}
                  steps={stubSteps}
                  duration={audioMeta?.duration}
                  videoRef={videoRef}
                  computeWindow={computeWindow}
                />
                {/* beatRectangle: full timeline with discrete sliding window highlight */}
                <WaveformDisplay
                  label=""
                  samples={audioMeta?.samples}
                  duration={audioMeta?.duration}
                  beats={madmomBeatsForDisplay}
                  videoRef={videoRef}
                  computeWindow={computeWindow}
                />
              </div>
            )}

          </div>
        )}

        {!hasVideo && (
          <p className="text-zinc-600 text-sm">Upload a video to see the beat counter</p>
        )}
      </main>
    </div>
  )
}
