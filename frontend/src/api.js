// Address of the backend (FastAPI). Set VITE_API_URL when it runs somewhere else.
// An empty VITE_API_URL means "the same server as the page" (the Hugging Face Space serves both).
export const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000"

// Send a form (files and fields) to the backend and return the answer as an object.
// If something goes wrong, throw an Error with a message a person can understand.
export async function postForm(path, form) {
  let res
  try {
    res = await fetch(`${API_URL}${path}`, { method: "POST", body: form })
  } catch {
    throw new Error(`Cannot reach the server at ${API_URL}. Is the backend running?`)
  }
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.detail || `The server answered ${res.status}.`)
  return data
}
