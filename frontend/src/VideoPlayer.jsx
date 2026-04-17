import { useRef, useState } from 'react'

const SPEEDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

export default function VideoPlayer({ onVideoReady, videoRef }) {
  const fileInputRef = useRef(null)
  const [speed, setSpeed] = useState(1.0)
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

  function handleFileChange(e) {
    loadFile(e.target.files[0])
  }

  function handleDrop(e) {
    e.preventDefault()
    setDragging(false)
    loadFile(e.dataTransfer.files[0])
  }

  function handleDragOver(e) {
    e.preventDefault()
    setDragging(true)
  }

  function handleDragLeave() {
    setDragging(false)
  }

  function handleSpeedChange(s) {
    setSpeed(s)
    if (videoRef.current) videoRef.current.playbackRate = s
  }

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

        <video
          ref={videoRef}
          controls
          className="rounded-xl bg-black"
          style={{ display: hasVideo ? 'block' : 'none', height: '33vh', width: 'auto', maxWidth: '100%' }}
        />
      </div>

      {hasVideo && (
        <button
          onClick={() => fileInputRef.current.click()}
          className="text-xs text-zinc-500 hover:text-zinc-300 transition-colors"
        >
          Replace video
        </button>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={handleFileChange}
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
