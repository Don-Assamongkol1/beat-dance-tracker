import { useRef, useState } from 'react'

const SPEEDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

export default function VideoPlayer({ onVideoReady, videoRef }) {
  const fileInputRef = useRef(null)
  const [speed, setSpeed] = useState(1.0)

  function handleFileChange(e) {
    const file = e.target.files[0]
    if (!file) return
    const url = URL.createObjectURL(file)
    videoRef.current.src = url
    videoRef.current.load()
    onVideoReady(file)
  }

  function handleSpeedChange(s) {
    setSpeed(s)
    if (videoRef.current) videoRef.current.playbackRate = s
  }

  return (
    <div className="flex flex-col items-center gap-4 w-full">
      <button
        onClick={() => fileInputRef.current.click()}
        className="px-5 py-2 rounded-lg bg-violet-600 hover:bg-violet-500 text-white font-medium transition-colors cursor-pointer"
      >
        Upload Dance Video
      </button>
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={handleFileChange}
      />

      <video
        ref={videoRef}
        controls
        className="rounded-xl bg-black"
        style={{ display: 'block', height: '33vh', width: 'auto', maxWidth: '100%' }}
      />

      <div className="flex items-center gap-1">
        {SPEEDS.map((s) => (
          <button
            key={s}
            onClick={() => handleSpeedChange(s)}
            className={[
              'px-3 py-1 rounded-md text-sm font-medium transition-colors',
              speed === s
                ? 'bg-violet-600 text-white'
                : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white',
            ].join(' ')}
          >
            {s.toFixed(1)}x
          </button>
        ))}
      </div>
    </div>
  )
}
