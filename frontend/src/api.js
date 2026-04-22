const BASE = 'http://localhost:8000'

export async function analyzePose(videoFile, secondsToAnalyze = null) {
  const form = new FormData()
  form.append('video', videoFile, videoFile.name)
  if (secondsToAnalyze !== null) form.append('seconds_to_analyze', secondsToAnalyze)
  const res = await fetch(`${BASE}/api/pose`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Pose analysis failed')
  return res.json()
  // { fps, frame_count, width, height, keypoint_names, frames: [{t, persons: [[[x,y,score]×8]]}] }
}

export async function analyzeSkeleton(videoFile, secondsToAnalyze = null) {
  const form = new FormData()
  form.append('video', videoFile, videoFile.name)
  if (secondsToAnalyze !== null) form.append('seconds_to_analyze', secondsToAnalyze)
  const res = await fetch(`${BASE}/api/skeleton`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Skeleton analysis failed')
  return res.json()
}

export async function trackPeople(videoFile, secondsToAnalyze = null) {
  const form = new FormData()
  form.append('video', videoFile, videoFile.name)
  if (secondsToAnalyze !== null) form.append('seconds_to_analyze', secondsToAnalyze)
  const res = await fetch(`${BASE}/api/track-people`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Track people failed')
  return res.json()
}

export async function analyzeLibrosa(wavBlob) {
  const form = new FormData()
  form.append('audio', wavBlob, 'audio.wav')
  const res = await fetch(`${BASE}/api/analyze-librosa`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Librosa analysis failed')
  return res.json()  // { bpm, beats: [float, ...] }
}

export async function analyzeMadmom(wavBlob) {
  const form = new FormData()
  form.append('audio', wavBlob, 'audio.wav')
  const res = await fetch(`${BASE}/api/analyze-madmom`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Madmom analysis failed')
  return res.json()  // { beats: [float], downbeats: [float], bpm }
}

export async function submitAudio(wavBlob) {
  const form = new FormData()
  form.append('audio', wavBlob, 'audio.wav')
  const res = await fetch(`${BASE}/api/analyze`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Failed to submit audio')
  const { jobId } = await res.json()
  return jobId
}

export async function pollUntilDone(jobId, onProgress, intervalMs = 2000) {
  while (true) {
    const res = await fetch(`${BASE}/api/status/${jobId}`)
    if (!res.ok) throw new Error('Failed to poll status')
    const { status, step } = await res.json()
    // Report the step when processing, otherwise the status
    onProgress(step || status)
    if (status === 'done') break
    if (status === 'error') throw new Error('Analysis failed on server')
    await new Promise((r) => setTimeout(r, intervalMs))
  }
}

export async function fetchResult(jobId) {
  const res = await fetch(`${BASE}/api/result/${jobId}`)
  if (!res.ok) throw new Error('Failed to fetch result')
  return res.json()
}

export async function fetchDrumsStem(jobId) {
  const res = await fetch(`${BASE}/api/drums/${jobId}`)
  if (!res.ok) throw new Error('Failed to fetch drums stem')
  const arrayBuffer = await res.arrayBuffer()
  const audioCtx = new AudioContext()
  const decoded = await audioCtx.decodeAudioData(arrayBuffer)
  await audioCtx.close()
  return {
    samples: Float32Array.from(decoded.getChannelData(0)),
    duration: decoded.duration,
  }
}

export async function correctBeats(jobId, shift) {
  const res = await fetch(`${BASE}/api/correct/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ shift }),
  })
  if (!res.ok) throw new Error('Failed to apply correction')
  return res.json()
}
