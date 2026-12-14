import { useState } from "react"
import { postForm } from "../api"
import ResultCard from "./ResultCard"
import ClaimsBox from "./ClaimsBox"
import ClaimsResult from "./ClaimsResult"
import UploadBox from "./UploadBox"

const VERDICT_DOT = { match: "bg-green-600", mismatch: "bg-red-600", not_sure: "bg-amber-500" }
const CONF_TEXT = {
  high: "Paired automatically: the numbers of the chart are in this table.",
  medium: "Paired automatically, but some numbers differ. Check that this is the right table.",
}

// A small CSV text as a table.
function CsvTable({ text }) {
  return (
    <table className="text-left text-sm tabular-nums">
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

// The LaTeX option: upload the paper, then go through its charts one by one.
function LatexFlow({ readings }) {
  const [file, setFile] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [step, setStep] = useState(0) // index of the chart we are looking at
  const [tableChoice, setTableChoice] = useState({}) // chart id -> table id chosen by the user
  const [csvFiles, setCsvFiles] = useState({}) // chart id -> CSV file uploaded by the user
  const [results, setResults] = useState({}) // chart id -> answer of the server
  const [claims, setClaims] = useState({}) // chart id -> sentences typed by the user, one per line
  const [checking, setChecking] = useState(false)

  function chooseFile(f) {
    setFile(f)
    setAnalysis(null)
    setResults({})
    setTableChoice({})
    setCsvFiles({})
    setStep(0)
    setError(null)
  }

  // the demo paper that ships with the page
  async function useDemo() {
    const res = await fetch("/sample_paper.tex")
    chooseFile(new File([await res.blob()], "sample_paper.tex", { type: "text/plain" }))
  }

  async function analyze() {
    setBusy(true)
    setError(null)
    const form = new FormData()
    form.append("paper", file)
    try {
      setAnalysis(await postForm("/latex/analyze", form))
      setStep(0)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function checkChart(chart) {
    setChecking(true)
    setError(null)
    const form = new FormData()
    form.append("session", analysis.session)
    form.append("chart_id", chart.id)
    if (csvFiles[chart.id]) form.append("table", csvFiles[chart.id])
    else form.append("table_id", tableChoice[chart.id] ?? chart.table_id)
    if ((claims[chart.id] || "").trim()) form.append("claims", claims[chart.id])
    form.append("readings", readings)
    try {
      const r = await postForm("/latex/check", form)
      setResults((old) => ({ ...old, [chart.id]: r }))
    } catch (e) {
      setError(e.message)
    } finally {
      setChecking(false)
    }
  }

  const charts = analysis?.charts ?? []
  const tables = analysis?.tables ?? []
  const chart = charts[step]
  const chosenId = chart ? (tableChoice[chart.id] ?? chart.table_id) : null
  const chosenTable = tables.find((t) => t.id === chosenId)
  const hasTable = chart && (csvFiles[chart.id] || chosenTable)

  return (
    <div>
      <div className="grid gap-4 md:grid-cols-2">
        <UploadBox
          title="1. Your paper"
          hint="A .tex file, or a .zip / .tar.gz with the .tex file and its data files"
          accept=".tex,.zip,.gz,.tgz,.tar"
          fileName={file?.name}
          onFile={chooseFile}
        />
        <div className="rounded-lg border border-rule bg-white p-6 text-sm text-ink/70">
          <p className="font-display text-lg font-semibold text-ink">What happens</p>
          <ol className="mt-2 list-decimal space-y-1 pl-5">
            <li>We find the charts drawn in your LaTeX and the tables of the paper.</li>
            <li>We draw every chart as a picture and pair it with its table.</li>
            <li>You go through the charts one by one. Our model reads each picture and we compare it with the table.</li>
          </ol>
          <button onClick={useDemo} className="mt-3 text-cobalt underline">Try with a demo paper</button>
        </div>
      </div>

      <div className="mt-6 flex items-center gap-4">
        <button
          onClick={analyze}
          disabled={!file || busy}
          className="rounded-lg bg-ink px-6 py-2.5 font-semibold text-white hover:bg-cobalt disabled:cursor-not-allowed disabled:bg-ink/25"
        >
          {busy ? "Reading your paper..." : "2. Find the charts"}
        </button>
        {!file && <p className="text-sm text-ink/60">Choose your paper to continue.</p>}
      </div>

      {error && (
        <p className="mt-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>
      )}

      {analysis && (
        <div className="mt-8">
          <p className="text-lg font-semibold">
            Found {charts.length} chart{charts.length === 1 ? "" : "s"} and {tables.length} table
            {tables.length === 1 ? "" : "s"}.
          </p>
          {analysis.notes.map((n, i) => (
            <p key={i} className="mt-2 rounded border border-amber-300 bg-amber-50 p-2 text-sm text-amber-900">{n}</p>
          ))}

          {charts.length > 0 && (
            <>
              {/* progress: one chip per chart, coloured by its verdict */}
              <ol className="mt-5 flex flex-wrap gap-2">
                {charts.map((c, i) => (
                  <li key={c.id}>
                    <button
                      onClick={() => setStep(i)}
                      className={`flex items-center gap-2 rounded-full border px-3 py-1 text-sm ${
                        i === step ? "border-cobalt bg-white font-semibold" : "border-ink/20 bg-white/60 hover:border-cobalt"
                      }`}
                    >
                      <span className={`h-2.5 w-2.5 rounded-full ${results[c.id] ? VERDICT_DOT[results[c.id].verdict] : "bg-ink/20"}`} />
                      Chart {i + 1}
                    </button>
                  </li>
                ))}
              </ol>

              <div className="mt-4 rounded-lg border border-rule bg-white p-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <p className="font-display text-xl font-semibold">
                    Chart {step + 1} of {charts.length}
                  </p>
                  <p className="text-xs text-ink/50">
                    {chart.chart_type.replace("_", " ")} · from {chart.source}
                  </p>
                </div>
                {chart.caption && <p className="mt-1 text-sm text-ink/70">“{chart.caption}”</p>}

                <div className="mt-4 grid gap-4 md:grid-cols-2">
                  <div className="rounded border border-rule p-3">
                    {chart.image ? (
                      <img src={chart.image} alt={`Chart ${step + 1}`} className="mx-auto max-h-72" />
                    ) : (
                      <p className="text-sm text-red-800">
                        {chart.error} Use the “Image + CSV” option for this chart.
                      </p>
                    )}
                  </div>

                  <div>
                    <label className="text-sm font-semibold" htmlFor="tablepick">Table of the paper to compare with</label>
                    <select
                      id="tablepick"
                      className="mt-1 w-full rounded border border-ink/20 bg-white p-2 text-sm"
                      value={csvFiles[chart.id] ? "" : (chosenId ?? "")}
                      disabled={Boolean(csvFiles[chart.id])}
                      onChange={(e) => setTableChoice({ ...tableChoice, [chart.id]: e.target.value })}
                    >
                      <option value="">— choose a table —</option>
                      {tables.map((t) => (
                        <option key={t.id} value={t.id}>
                          {t.id.replace("t", "Table ")} ({t.n_rows} rows{t.caption ? `: ${t.caption.slice(0, 50)}` : ""})
                        </option>
                      ))}
                    </select>
                    {!csvFiles[chart.id] && chart.table_id && chosenId === chart.table_id && (
                      <p className="mt-1 text-xs text-ink/60">{CONF_TEXT[chart.confidence]}</p>
                    )}
                    {!chart.table_id && !csvFiles[chart.id] && (
                      <p className="mt-1 text-xs text-amber-800">
                        No table of the paper holds the numbers of this chart. Choose one, or upload a CSV.
                      </p>
                    )}
                    <label className="mt-2 block text-xs text-ink/60">
                      or use your own CSV for this chart:{" "}
                      <input
                        type="file"
                        accept=".csv"
                        onChange={(e) => setCsvFiles({ ...csvFiles, [chart.id]: e.target.files[0] })}
                      />
                    </label>
                    <div className="mt-3 max-h-48 overflow-auto rounded border border-rule p-2">
                      {csvFiles[chart.id] ? (
                        <p className="text-sm text-ink/60">Using {csvFiles[chart.id].name}</p>
                      ) : chosenTable ? (
                        <CsvTable text={chosenTable.csv} />
                      ) : (
                        <p className="text-sm text-ink/50">No table chosen yet.</p>
                      )}
                    </div>
                  </div>
                </div>

                <div className="mt-5">
                  <ClaimsBox
                    title="Sentences about this chart (optional)"
                    value={claims[chart.id] || ""}
                    onChange={(v) => setClaims((old) => ({ ...old, [chart.id]: v }))}
                  />
                </div>

                <div className="mt-5 flex flex-wrap items-center gap-3">
                  <button
                    onClick={() => checkChart(chart)}
                    disabled={!chart.image || !hasTable || checking}
                    className="rounded-lg bg-ink px-6 py-2.5 font-semibold text-white hover:bg-cobalt disabled:cursor-not-allowed disabled:bg-ink/25"
                  >
                    {checking ? "The model is reading..." : results[chart.id] ? "Check again" : "3. Check this chart"}
                  </button>
                  <button
                    onClick={() => setStep(step - 1)}
                    disabled={step === 0}
                    className="rounded-lg border border-ink/20 px-4 py-2.5 text-sm hover:border-cobalt disabled:opacity-40"
                  >
                    ← Previous
                  </button>
                  <button
                    onClick={() => setStep(step + 1)}
                    disabled={step === charts.length - 1}
                    className="rounded-lg border border-ink/20 px-4 py-2.5 text-sm hover:border-cobalt disabled:opacity-40"
                  >
                    Next chart →
                  </button>
                </div>

                {results[chart.id] && (
                  <div className="mt-5">
                    <ResultCard result={results[chart.id]} />
                    <div className="mt-4">
                      <ClaimsResult
                        claims={results[chart.id].claims}
                        tolerance={results[chart.id].claim_tolerance}
                        fake={results[chart.id].reader !== "model"}
                      />
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  )
}

export default LatexFlow
