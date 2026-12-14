// The answer for every sentence: how we understood it, and whether the chart agrees.
const STYLES = {
  match: { label: "Chart agrees", badge: "bg-green-100 text-green-800" },
  mismatch: { label: "Chart disagrees", badge: "bg-red-100 text-red-800" },
  not_sure: { label: "Not sure", badge: "bg-amber-100 text-amber-800" },
  not_understood: { label: "Not understood", badge: "bg-ink/10 text-ink/70" },
}

function ClaimsResult({ claims, tolerance, fake }) {
  if (!claims || claims.length === 0) return null
  return (
    <div className="rounded-lg border border-rule bg-white p-6">
      <p className="font-display text-lg font-semibold">Sentences</p>
      {fake && (
        <p className="mt-2 rounded border border-amber-300 bg-amber-50 p-2 text-sm text-amber-900">
          Demo reader: the sentences are checked against the table, not against a real reading of the chart.
        </p>
      )}
      <ul className="mt-3 divide-y divide-rule">
        {claims.map((c, i) => {
          const s = STYLES[c.verdict] || STYLES.not_sure
          return (
            <li key={i} className="py-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <p className="font-medium">{c.sentence}</p>
                <span className={`shrink-0 rounded-full px-3 py-0.5 text-xs font-semibold ${s.badge}`}>{s.label}</span>
              </div>
              {c.understood && <p className="mt-1 text-sm text-ink/60">Understood as: {c.understood}</p>}
              {c.error && <p className="mt-1 text-sm text-ink/60">{c.error}</p>}
            </li>
          )
        })}
      </ul>
      <p className="mt-3 text-xs text-ink/50">
        Checked against the values the model read from the chart, allowed gap {((tolerance ?? 0.03) * 100).toFixed(0)}%.
        "Not sure" means the reading is missing those values or the difference is inside the allowed gap. On our test of
        sentences about 195 paper charts, these checks were right about 88 to 90% of the time (balanced accuracy, chart names read
        correctly).
      </p>
    </div>
  )
}

export default ClaimsResult
