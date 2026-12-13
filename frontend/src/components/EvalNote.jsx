// "How good is our reader?" next to every result. The numbers come from our own test (see backend/app/evaluation.py).
function EvalNote({ evaluation }) {
  if (!evaluation) return null
  return (
    <div className="mt-5 rounded-lg border border-rule bg-paper p-4 text-sm">
      <p className="font-semibold">How reliable is this reader?</p>
      <div className="mt-3 space-y-2">
        <Bar label="Our model (small, runs on your computer)" value={evaluation.ours} tone="bg-cobalt" />
        <Bar label="Large models (Claude Opus 5.5)" value={evaluation.larger} tone="bg-ink/50" />
      </div>
      <p className="mt-3 text-ink/70">{evaluation.text}</p>
    </div>
  )
}

function Bar({ label, value, tone }) {
  return (
    <div>
      <div className="flex justify-between text-xs text-ink/70">
        <span>{label}</span>
        <span className="tabular-nums">{value.toFixed(1)}% of values within 5%</span>
      </div>
      <div className="mt-1 h-2 rounded-full bg-rule">
        <div className={`h-2 rounded-full ${tone}`} style={{ width: `${Math.min(100, value)}%` }} />
      </div>
    </div>
  )
}

export default EvalNote
