import EvalNote from "./EvalNote"

const STYLES = {
  match: {
    label: "Match",
    badge: "bg-green-100 text-green-800",
    stripe: "border-l-green-600",
  },
  mismatch: {
    label: "Possible mismatch",
    badge: "bg-red-100 text-red-800",
    stripe: "border-l-red-600",
  },
  not_sure: {
    label: "Not sure",
    badge: "bg-amber-100 text-amber-800",
    stripe: "border-l-amber-500",
  },
}

// A small CSV text ("a,b\n1,2") as a table.
function CsvTable({ text }) {
  return (
    <table className="mt-2 text-left text-sm tabular-nums">
      <tbody>
        {text.trim().split("\n").map((line, i) => (
          <tr key={i} className={i === 0 ? "border-b border-rule font-semibold" : ""}>
            {line.split(",").map((cell, j) => (
              <td key={j} className="py-1 pr-4">{cell}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function ResultCard({ result }) {
  const style = STYLES[result.verdict]
  const meta = result.meta || {}
  const fake = result.reader !== "model"
  const exact = result.exact_check
  const quality = result.reading_quality

  return (
    <div className={`rounded-lg border border-l-4 border-rule bg-white p-6 ${style.stripe}`}>
      <span className={`inline-block rounded-full px-4 py-1 text-sm font-semibold ${style.badge}`}>
        {style.label}
      </span>

      {fake && (
        <p className="mt-3 rounded border border-amber-300 bg-amber-50 p-2 text-sm text-amber-900">
          This answer comes from the demo reader, not from our model. It only shows how the page works.
        </p>
      )}

      <p className="mt-3 text-ink/70">{result.note}</p>

      {result.differences.length > 0 && (
        <div className="mt-4 overflow-x-auto">
          <p className="text-sm font-semibold">Values that differ</p>
          <table className="mt-1 w-full text-left text-sm tabular-nums">
            <thead>
              <tr className="border-b border-rule text-ink/60">
                <th className="py-2 font-medium">Label</th>
                <th className="font-medium">Chart says</th>
                <th className="font-medium">Table says</th>
                <th className="font-medium">Difference</th>
              </tr>
            </thead>
            <tbody>
              {result.differences.map((d) => (
                <tr key={d.label} className="border-b border-rule last:border-0">
                  <td className="py-2 font-medium">{d.label}</td>
                  <td>{d.chart}</td>
                  <td>{d.table}</td>
                  <td className="font-medium text-red-700">{(d.error * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* LaTeX option only: the exact numbers in the chart's code against the paper table (no model involved) */}
      {exact && (
        <div className="mt-4 rounded-lg border border-rule p-3 text-sm">
          <p className="font-semibold">
            Exact check: numbers in the chart's LaTeX code vs the table{" "}
            <span className={exact.verdict === "match" ? "text-green-700" : exact.verdict === "mismatch" ? "text-red-700" : "text-amber-700"}>
              ({STYLES[exact.verdict].label})
            </span>
          </p>
          <p className="mt-1 text-ink/70">
            {exact.note} This needs no model, because the paper's own code holds the exact numbers. The model's reading
            above shows what you would get if you only had the picture.
          </p>
          {exact.differences.length > 0 && (
            <ul className="mt-2 list-disc pl-5 tabular-nums">
              {exact.differences.map((d) => (
                <li key={d.label}>
                  {d.label}: code {d.chart}, table {d.table} ({(d.error * 100).toFixed(1)}% apart)
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {quality && (
        <p className="mt-3 text-sm text-ink/70">
          How well did the model read this chart? {quality.within_tolerance} of {quality.cells} values within{" "}
          {(quality.tolerance * 100).toFixed(0)}% of the exact numbers ({((quality.share || 0) * 100).toFixed(0)}%).
        </p>
      )}

      <EvalNote evaluation={result.evaluation} />

      <details className="mt-4 text-sm">
        <summary className="cursor-pointer text-ink/60">Details: every compared value</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left tabular-nums">
            <thead>
              <tr className="border-b border-rule text-ink/60">
                <th className="py-1 font-medium">Row</th>
                <th className="font-medium">Series</th>
                <th className="font-medium">Chart</th>
                <th className="font-medium">Table</th>
                <th className="font-medium">Gap</th>
                <th className="font-medium">Allowed</th>
                <th className="font-medium">Flag</th>
              </tr>
            </thead>
            <tbody>
              {(result.cells || []).map((c, i) => (
                <tr key={i} className="border-b border-rule last:border-0">
                  <td className="py-1">{c.row}</td>
                  <td>{c.series}</td>
                  <td>{c.chart}</td>
                  <td>{c.table}</td>
                  <td>{(c.error * 100).toFixed(1)}%</td>
                  <td>{(c.tol * 100).toFixed(0)}%</td>
                  <td className={c.flag ? "font-semibold text-red-700" : "text-green-700"}>{c.flag ? "differs" : "ok"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {result.scale !== 1 && (
          <p className="mt-2 text-ink/60">Unit factor found between chart and table: {result.scale}.</p>
        )}
      </details>

      {result.chart_table && (
        <details className="mt-3 text-sm">
          <summary className="cursor-pointer text-ink/60">
            What the {fake ? "demo reader" : "model"} read from the chart
          </summary>
          <CsvTable text={result.chart_table} />
        </details>
      )}

      {result.paper_table && (
        <details className="mt-3 text-sm">
          <summary className="cursor-pointer text-ink/60">The table it was compared with</summary>
          <CsvTable text={result.paper_table} />
        </details>
      )}

      <p className="mt-4 text-xs text-ink/50">
        {fake ? "Demo reader" : `Our model, ${meta.readings} readings on ${meta.device}, ${meta.seconds} s`}
        {" · "}allowed gap {((meta.tolerance ?? 0.05) * 100).toFixed(0)}% (larger when the chart is hard to read)
      </p>
    </div>
  )
}

export default ResultCard
