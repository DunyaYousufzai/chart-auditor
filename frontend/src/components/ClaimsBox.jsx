// Sentences the paper says about the chart, one per line. They are checked against what the model reads.
const EXAMPLES = [
  "Swin is highest on ImageNet",
  "ViT beats ResNet-50 on every dataset",
  "Loss decreases as epochs grow",
  "At epoch 10, accuracy is 82.4",
]

function ClaimsBox({ value, onChange, title = "Sentences about the chart (optional)" }) {
  return (
    <div className="rounded-lg border border-rule bg-white p-6">
      <p className="font-display text-lg font-semibold">{title}</p>
      <p className="mt-1 text-sm text-ink/60">
        One sentence per line, as the paper writes it. Use the names shown on the chart. We understand values,
        highest / lowest, increases / decreases, and "A is higher than B" (at one point or everywhere).
      </p>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={4}
        placeholder={EXAMPLES.join("\n")}
        className="mt-3 w-full rounded border border-ink/20 p-3 text-sm focus:border-cobalt focus:outline-none"
      />
    </div>
  )
}

export default ClaimsBox
