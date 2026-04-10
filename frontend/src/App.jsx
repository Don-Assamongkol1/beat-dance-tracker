import { useRef, useState, useEffect } from 'react'
import VideoPlayer from './VideoPlayer'
import WaveformDisplay from './WaveformDisplay'
import { extractAudioFromVideo } from './extractAudio'
import { analyzeLibrosa, analyzeMadmom } from './api'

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

  async function handleVideoReady(videoFile) {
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

    try {
      setLibrosaStatus('extracting')
      setMadmomStatus('extracting')
      const { wavBlob, samples, duration, sampleRate } = await extractAudioFromVideo(videoFile)
      setAudioMeta({ samples, duration, sampleRate })

      // Run both analyses in parallel from the same WAV
      await Promise.allSettled([
        (async () => {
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

  // Madmom beats: count=1 if the time is a native downbeat
  const madmomDownbeatSet = new Set((madmomDownbeats ?? []).map(t => Math.round(t * 1000)))
  const madmomBeatsForDisplay = madmomBeats?.map(t => ({
    time: t,
    count: madmomDownbeatSet.has(Math.round(t * 1000)) ? 1 : 2,
  }))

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
        <VideoPlayer videoRef={videoRef} onVideoReady={handleVideoReady} />

        {/* Status spinners */}
        {librosaStatus && librosaStatus !== 'done' && (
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
        {(librosaBeats || madmomBeatsForDisplay) && (
          <div className="w-full relative flex flex-col gap-6">
            {librosaBeats && (
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-zinc-500 text-xs uppercase tracking-wide">
                    Librosa{librosaBpm ? ` — ${librosaBpm} BPM` : ''}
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
                <span className="text-zinc-500 text-xs uppercase tracking-wide">
                  Madmom — Neural Beat+Downbeat{madmomBpm ? ` — ${madmomBpm} BPM` : ''}
                </span>
                <WaveformDisplay
                  label=""
                  samples={audioMeta?.samples}
                  duration={audioMeta?.duration}
                  beats={madmomBeatsForDisplay}
                  videoRef={videoRef}
                />
              </div>
            )}

            <PlayheadOverlay videoRef={videoRef} duration={audioMeta?.duration} />
          </div>
        )}

        {!hasVideo && (
          <p className="text-zinc-600 text-sm">Upload a video to see the beat counter</p>
        )}
      </main>
    </div>
  )
}
