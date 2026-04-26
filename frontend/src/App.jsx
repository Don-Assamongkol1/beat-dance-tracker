import { useRef, useState, useEffect, useCallback } from 'react'
import VideoPlayer from './VideoPlayer'
import WaveformDisplay from './WaveformDisplay'
import StepTimeline from './StepTimeline'
import { extractAudioFromVideo } from './extractAudio'
import { analyzeLibrosa, analyzeMadmom, analyzePose, analyzeSkeleton, trackPeople } from './api'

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
  const [poseData, setPoseData] = useState(null)
  const [poseStatus, setPoseStatus] = useState(null)
  const [poseDuration, setPoseDuration] = useState(10)  // null = full video
  const [poseMode, setPoseMode] = useState('track-people')  // 'track-people' | 'pose'
  const [showBoundingBoxes, setShowBoundingBoxes] = useState(false)
  const [showSkeleton, setShowSkeleton] = useState(true)
  const currentVideoFileRef = useRef(null)
  const analysisGenerationRef = useRef(0)
  const poseDataRef = useRef(null)

  function runPoseAnalysis(videoFile, duration = poseDuration, mode = poseMode) {
    const generation = ++analysisGenerationRef.current
    setPoseStatus('analyzing')
    const apiFn = mode === 'track-people' ? trackPeople
               : mode === 'skeleton'      ? analyzeSkeleton
               :                           analyzePose
    apiFn(videoFile, duration)
      .then(result => {
        if (analysisGenerationRef.current !== generation) return
        setPoseData(result)
        setPoseStatus('done')
      })
      .catch(err => {
        if (analysisGenerationRef.current !== generation) return
        console.error('Analysis failed:', err)
        setPoseStatus('error')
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
        videoPlayerLoadRef.current?.(file)
      })
      .catch(err => console.error('Dev auto-load failed:', err))
  }, [])

  useEffect(() => { poseDataRef.current = poseData }, [poseData])

  // Spacebar → play/pause; arrow keys → step one frame forward/back
  useEffect(() => {
    const RESUME_AFTER_STEPPING_MS = 250
    let resumeTimer = null
    let wasPlayingBeforeStepping = null  // null = not in a stepping session

    function onKey(e) {
      if (e.code === 'Space' && videoRef.current) {
        e.preventDefault()
        clearTimeout(resumeTimer)
        resumeTimer = null
        wasPlayingBeforeStepping = null
        videoRef.current.paused ? videoRef.current.play() : videoRef.current.pause()
      }
      if ((e.code === 'ArrowRight' || e.code === 'ArrowLeft') && videoRef.current) {
        e.preventDefault()
        // Only snapshot play state on the first press; key-repeat must not re-read it
        // because the resume timer may have briefly started playback between repeats.
        if (wasPlayingBeforeStepping === null) {
          wasPlayingBeforeStepping = !videoRef.current.paused
        }
        videoRef.current.pause()
        const fps = poseDataRef.current?.fps ?? 30
        const frameDuration = 1 / fps
        videoRef.current.currentTime += e.code === 'ArrowRight' ? frameDuration : -frameDuration
        if (wasPlayingBeforeStepping) {
          clearTimeout(resumeTimer)
          resumeTimer = setTimeout(() => {
            videoRef.current?.play()
            wasPlayingBeforeStepping = null
          }, RESUME_AFTER_STEPPING_MS)
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      clearTimeout(resumeTimer)
    }
  }, [])

  // Librosa beats: every 4th beat from shift gets count=1; offset within each phrase gives 1-8
  const librosaBeats = librosaRawBeats?.map((t, i) => ({
    time: t,
    count: ((i - librosaShift) % 8 + 8) % 8 + 1,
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
  // Assign 1-8 count by walking beats and resetting to 1 at each downbeat index
  const madmomBeatsForDisplay = (() => {
    if (!madmomBeats) return undefined
    let phrasePos = 0
    return madmomBeats.map((t, i) => {
      if (madmomDownbeatIndices.has(i)) phrasePos = 0
      const count = phrasePos % 8 + 1
      phrasePos++
      return { time: t, count }
    })
  })()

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
    <div className="min-h-screen flex flex-col items-center px-4 py-4 gap-8">
      <main className="w-full max-w-3xl flex flex-col items-center gap-6">
        <VideoPlayer videoRef={videoRef} onVideoReady={handleVideoReady} poseData={poseData} showBoundingBoxes={showBoundingBoxes} showSkeleton={showSkeleton} loadFileRef={videoPlayerLoadRef} />

        {/* Visual analysis controls */}
        {hasVideo && (
          <div className="self-start flex items-center gap-3 flex-wrap">
            <button
              onClick={() => runPoseAnalysis(currentVideoFileRef.current)}
              disabled={poseStatus === 'analyzing'}
              className="px-3 py-1 rounded text-sm font-medium bg-violet-600 hover:bg-violet-500 disabled:opacity-50 disabled:cursor-not-allowed text-white transition-colors"
            >
              {poseStatus === 'analyzing' ? 'Analyzing...' : poseStatus ? 'Re-analyze Visuals' : 'Analyze Visuals'}
            </button>
            <div className="flex items-center gap-1">
              {['track-people', 'pose', 'skeleton'].map(mode => (
                <button key={mode}
                  onClick={() => setPoseMode(mode)}
                  className={`px-2 py-0.5 rounded text-xs font-medium transition-colors ${
                    poseMode === mode ? 'bg-violet-600 text-white' : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white'
                  }`}
                >
                  {mode === 'track-people' ? 'OC Sort' : mode === 'skeleton' ? 'Skeleton' : 'Pose'}
                </button>
              ))}
            </div>
            {poseData && (
              <div className="flex items-center gap-1">
                {[
                  { label: 'Boxes', state: showBoundingBoxes, set: setShowBoundingBoxes },
                  { label: 'Skeleton', state: showSkeleton, set: setShowSkeleton },
                ].map(({ label, state, set }) => (
                  <button
                    key={label}
                    onClick={() => set(v => !v)}
                    className={`px-2 py-0.5 rounded text-xs font-medium transition-colors ${
                      state ? 'bg-violet-600 text-white' : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
            <div className="flex items-center gap-1">
              {[10, 20, 30, 40, null].map((secs) => (
                <button
                  key={secs ?? 'full'}
                  onClick={() => setPoseDuration(secs)}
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
          </div>
        )}

        {/* Status spinners */}
        {poseStatus && poseStatus !== 'done' && (
          <div className="flex items-center gap-2 text-zinc-400 text-sm self-start">
            <span className="animate-spin inline-block">⏳</span>
            {poseStatus === 'analyzing'
              ? (poseMode === 'track-people' ? 'Tracking people...' : poseMode === 'skeleton' ? 'Detecting skeletons...' : 'Detecting foot positions...')
              : 'Failed.'}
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
