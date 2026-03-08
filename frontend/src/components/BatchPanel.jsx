import { useState, useCallback } from "react"

const CLASS_COLORS = {
  ai_generated:  "ai",
  likely_ai:     "likely-ai",
  possibly_ai:   "possibly-ai",
  uncertain:     "uncertain",
  possibly_real: "possibly-real",
  likely_real:   "likely-real",
  real:          "real",
}

const SHORT_LABELS = {
  ai_generated:  "AI",
  likely_ai:     "Likely AI",
  possibly_ai:   "Possibly AI",
  uncertain:     "Uncertain",
  possibly_real: "Possibly Real",
  likely_real:   "Likely Real",
  real:          "Real",
}

export default function BatchPanel({ api_url }) {
  const [files, set_files] = useState([])
  const [results, set_results] = useState({})
  const [running, set_running] = useState(false)
  const [progress, set_progress] = useState(0)

  const handle_files = (e) => {
    const selected = Array.from(e.target.files).slice(0, 20)
    const items = selected.map(f => ({ file: f, preview: URL.createObjectURL(f) }))
    set_files(items)
    set_results({})
    set_progress(0)
  }

  const run_batch = useCallback(async () => {
    set_running(true)
    set_results({})
    set_progress(0)
    for (let i = 0; i < files.length; i++) {
      const { file } = files[i]
      try {
        const form = new FormData()
        form.append("file", file)
        const res = await fetch(`${api_url}/detect`, { method: "POST", body: form })
        const data = await res.json()
        set_results(prev => ({ ...prev, [i]: data }))
      } catch {
        set_results(prev => ({
          ...prev,
          [i]: {
            result: "Uncertain", result_class: "uncertain",
            confidence_pct: 50, filename: file.name
          }
        }))
      }
      set_progress(i + 1)
    }
    set_running(false)
  }, [files, api_url])

  const ai_count = Object.values(results).filter(r =>
    ["ai_generated","likely_ai","possibly_ai"].includes(r?.result_class)
  ).length
  const real_count = Object.values(results).filter(r =>
    ["real","likely_real","possibly_real"].includes(r?.result_class)
  ).length

  return (
    <div className="batch-panel">
      <div className="batch-header">
        <div>
          <h2 className="batch-title">batch analysis</h2>
          <p className="batch-sub">analyze up to 20 images · results processed sequentially</p>
        </div>
        <label className="batch-upload-btn">
          select images
          <input type="file" accept="image/*" multiple onChange={handle_files} style={{ display: "none" }} />
        </label>
      </div>

      {files.length === 0 && (
        <div className="batch-empty">
          <p>select images above to begin batch analysis</p>
        </div>
      )}

      {files.length > 0 && (
        <>
          {Object.keys(results).length > 0 && (
            <div className="batch-summary">
              <span className="batch-stat ai-stat">{ai_count} AI-origin</span>
              <span className="batch-sep">·</span>
              <span className="batch-stat real-stat">{real_count} real</span>
              <span className="batch-sep">·</span>
              <span className="batch-stat unc-stat">{Object.keys(results).length - ai_count - real_count} uncertain</span>
            </div>
          )}

          <div className="batch-grid">
            {files.map(({ file, preview }, i) => {
              const res = results[i]
              const rc = res?.result_class || null
              const cls = rc ? CLASS_COLORS[rc] : ""
              const short = rc ? SHORT_LABELS[rc] : null
              const is_loading = running && !res && i === progress

              return (
                <div key={i} className={`batch-card ${cls}`}>
                  <div className="batch-img-wrap">
                    <img src={preview} alt={file.name} className="batch-img" />
                    {is_loading && <div className="batch-card-loading"><div className="mini-scan" /></div>}
                  </div>
                  <div className="batch-card-info">
                    <p className="batch-name">{file.name.length > 18 ? file.name.slice(0, 18) + "…" : file.name}</p>
                    {res ? (
                      <span className={`batch-verdict ${cls}`}>
                        {short} · {res.confidence_pct}%
                      </span>
                    ) : (
                      <span className="batch-pending">{is_loading ? "analyzing…" : "pending"}</span>
                    )}
                  </div>
                </div>
              )
            })}
          </div>

          {running && (
            <div className="batch-progress">
              <div className="batch-prog-bar" style={{ width: `${(progress / files.length) * 100}%` }} />
            </div>
          )}

          <button className="run-batch-btn" onClick={run_batch} disabled={running}>
            {running ? `analyzing ${progress}/${files.length}…` : `analyze ${files.length} image${files.length !== 1 ? "s" : ""}`}
          </button>
        </>
      )}
    </div>
  )
}
