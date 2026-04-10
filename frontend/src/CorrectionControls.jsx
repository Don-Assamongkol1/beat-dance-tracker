export default function CorrectionControls({ onShift, disabled }) {
  return (
    <div className="flex items-center gap-4 mt-2">
      <button
        onClick={() => onShift(-1)}
        disabled={disabled}
        className="w-10 h-10 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-white text-xl font-bold transition-colors"
      >
        −
      </button>
      <span className="text-zinc-500 text-xs uppercase tracking-wide">Beat</span>
      <button
        onClick={() => onShift(1)}
        disabled={disabled}
        className="w-10 h-10 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-white text-xl font-bold transition-colors"
      >
        +
      </button>
    </div>
  )
}
