// How many times the model reads the chart. More readings = a steadier answer but more waiting time.
function ReadingsPicker({ value, onChange }) {
  const options = [
    { n: 3, label: "Fast", hint: "3 readings" },
    { n: 9, label: "Accurate", hint: "9 readings, like our experiments" },
  ]
  return (
    <fieldset className="flex flex-wrap items-center gap-3 text-sm">
      <legend className="sr-only">Number of readings</legend>
      <span className="text-ink/60">Reading mode:</span>
      {options.map((o) => (
        <label
          key={o.n}
          className={`cursor-pointer rounded-full border px-3 py-1 ${
            value === o.n ? "border-cobalt bg-cobalt text-white" : "border-ink/20 bg-white hover:border-cobalt"
          }`}
        >
          <input
            type="radio"
            name="readings"
            className="sr-only"
            checked={value === o.n}
            onChange={() => onChange(o.n)}
          />
          {o.label} <span className={value === o.n ? "text-white/80" : "text-ink/50"}>({o.hint})</span>
        </label>
      ))}
    </fieldset>
  )
}

export default ReadingsPicker
