import { useEffect, useState } from "react"
import { API_URL } from "../api"

// Small line that tells the user WHICH reader answers: our model (and on which chip) or the demo reader.
function ReaderBadge({ onInfo }) {
  const [info, setInfo] = useState(null)

  useEffect(() => {
    let stop = false
    let timer
    async function load() {
      try {
        const res = await fetch(`${API_URL}/health`)
        const data = await res.json()
        if (stop) return
        setInfo(data)
        onInfo?.(data)
        // while the model is still loading, ask again in 3 seconds
        if (data.mode === "local" && !data.loaded) timer = setTimeout(load, 3000)
      } catch {
        if (!stop) setInfo({ offline: true })
      }
    }
    load()
    return () => {
      stop = true
      clearTimeout(timer)
    }
  }, [onInfo])

  if (!info) return null
  let text, tone
  if (info.offline) {
    text = `Backend not reachable at ${API_URL}`
    tone = "border-red-200 bg-red-50 text-red-800"
  } else if (info.mode === "fake") {
    text = "Demo reader: no model is connected, the readings are NOT real"
    tone = "border-amber-300 bg-amber-50 text-amber-900"
  } else if (info.mode === "local" && !info.loaded) {
    text = "Loading our model on this computer… (the first start takes a minute)"
    tone = "border-amber-300 bg-amber-50 text-amber-900"
  } else {
    const where = { mps: "Apple GPU", cuda: "NVIDIA GPU", cpu: "CPU", "vllm server": "GPU server" }[info.device] || info.device
    text = `Our model is ready (${where})`
    tone = "border-green-200 bg-green-50 text-green-800"
  }
  return <p className={`mt-4 inline-block rounded-full border px-4 py-1 text-sm ${tone}`}>{text}</p>
}

export default ReaderBadge
