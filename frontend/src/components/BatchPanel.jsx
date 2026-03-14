import { useState, useCallback, useRef } from "react"
import { VERDICT_CONFIG, SIGNAL_META, _humanize_finding, _infer_class } from "./ResultPanel"

const CLASS_COLORS = {
  ai_generated:  "ai",
  likely_ai:     "likely-ai",
  possibly_ai:   "possibly-ai",
  uncertain:     "uncertain",
  error:         "uncertain",
  possibly_real: "possibly-real",
  likely_real:   "likely-real",
  real:          "real",
}

const SHORT_LABELS = {
  ai_generated:  "AI Generated",
  likely_ai:     "Likely AI",
  possibly_ai:   "Possibly AI",
  uncertain:     "Uncertain",
  error:         "Failed",
  possibly_real: "Possibly Real",
  likely_real:   "Likely Real",
  real:          "Real Photo",
}

export default function BatchPanel({ api_url }) {
  const [files, set_files] = useState([])
  const [results, set_results] = useState({})
  const [running, set_running] = useState(false)
  const [progress, set_progress] = useState(0)
  const [detail_modal, set_detail_modal] = useState(null) // {index, result, preview, filename}
  const [stopped, set_stopped] = useState(false) // Batch was stopped mid-way
  
  const abort_controller_ref = useRef(null)

  const handle_files = (e) => {
    const selected = Array.from(e.target.files).slice(0, 20)
    const items = selected.map(f => ({ file: f, preview: URL.createObjectURL(f) }))
    set_files(items)
    set_results({})
    set_progress(0)
    set_detail_modal(null)
    set_stopped(false)
  }

  const clear_all = () => {
    set_files([])
    set_results({})
    set_progress(0)
    set_detail_modal(null)
    set_stopped(false)
  }

  const open_detail = (index) => {
    const res = results[index]
    if (!res) return
    set_detail_modal({
      index,
      result: res,
      preview: files[index].preview,
      filename: files[index].file.name
    })
  }

  const stop_batch = useCallback(() => {
    if (abort_controller_ref.current) {
      abort_controller_ref.current.abort()
      abort_controller_ref.current = null
    }
    set_running(false)
    set_stopped(true)
  }, [])

  const run_batch = useCallback(async () => {
    abort_controller_ref.current = new AbortController()
    set_running(true)
    set_results({})
    set_progress(0)
    set_stopped(false)
    for (let i = 0; i < files.length; i++) {
      // Check if aborted
      if (abort_controller_ref.current?.signal.aborted) break
      
      const { file } = files[i]
      try {
        const form = new FormData()
        form.append("file", file)
        const res = await fetch(`${api_url}/detect`, { 
          method: "POST", 
          body: form,
          signal: abort_controller_ref.current?.signal
        })
        if (!res.ok) {
          throw new Error(await get_error_message(res))
        }
        const data = await res.json()
        set_results(prev => ({ ...prev, [i]: data }))
      } catch (err) {
        if (err.name === 'AbortError') break // User stopped
        set_results(prev => ({
          ...prev,
          [i]: {
            result: "Analysis Failed",
            result_class: "error",
            confidence_pct: 0,
            filename: file.name,
            error: err.message || "Analysis failed.",
          }
        }))
      }
      set_progress(i + 1)
    }
    set_running(false)
    abort_controller_ref.current = null
  }, [files, api_url])

  const ai_count = Object.values(results).filter(r =>
    ["ai_generated","likely_ai","possibly_ai"].includes(r?.result_class)
  ).length
  const real_count = Object.values(results).filter(r =>
    ["real","likely_real","possibly_real"].includes(r?.result_class)
  ).length
  const unc_count = Object.values(results).filter(r => r?.result_class === "uncertain").length
  const done = Object.keys(results).length

  return (
    <div className="batch-panel">
      <div className="batch-header">
        <div className="batch-header-left">
          <h2 className="batch-title">Multiple Image Analysis</h2>
          <p className="batch-sub">Upload up to 20 images for quick verification</p>
        </div>
        <div className="batch-header-actions">
          {files.length > 0 && (
            <button className="batch-clear-btn" onClick={clear_all}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M18 6L6 18M6 6l12 12"/>
              </svg>
              Clear All
            </button>
          )}
          <label className="batch-upload-btn">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
            Select Images
            <input type="file" accept="image/*" multiple onChange={handle_files} style={{ display: "none" }} />
          </label>
        </div>
      </div>

      {files.length === 0 && (
        <div className="batch-empty">
          <div className="batch-empty-icon">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <rect x="2" y="2" width="8" height="8" rx="1"/>
              <rect x="14" y="2" width="8" height="8" rx="1"/>
              <rect x="2" y="14" width="8" height="8" rx="1"/>
              <rect x="14" y="14" width="8" height="8" rx="1"/>
            </svg>
          </div>
          <p className="batch-empty-title">No images selected</p>
          <p className="batch-empty-desc">Click "Select Images" above to choose multiple files for batch analysis</p>
        </div>
      )}

      {files.length > 0 && (
        <>
          {/* Summary Report */}
          {done > 0 && (
            <div className="batch-report">
              <div className="report-header">
                <h3>Analysis Summary</h3>
                <span className="report-count">{done} of {files.length} analyzed</span>
              </div>
              <div className="report-stats">
                <div className="report-stat ai">
                  <span className="stat-number">{ai_count}</span>
                  <span className="stat-label">AI-Generated</span>
                </div>
                <div className="report-stat real">
                  <span className="stat-number">{real_count}</span>
                  <span className="stat-label">Real Photos</span>
                </div>
                <div className="report-stat uncertain">
                  <span className="stat-number">{unc_count}</span>
                  <span className="stat-label">Uncertain</span>
                </div>
              </div>
            </div>
          )}

          {/* Progress */}
          {running && (
            <div className="batch-progress">
              <div className="batch-prog-bar" style={{ width: `${(progress / files.length) * 100}%` }} />
            </div>
          )}

          {/* Image Grid */}
          <div className="batch-grid">
            {files.map(({ file, preview }, i) => {
              const res = results[i]
              const rc = res?.result_class || null
              const cls = rc ? CLASS_COLORS[rc] : ""
              const short = rc ? SHORT_LABELS[rc] : null
              const is_loading = running && !res && i === progress

              return (
                <div 
                  key={i} 
                  className={`batch-card ${cls} ${res ? 'clickable' : ''}`}
                  onClick={() => res && open_detail(i)}
                  title={res ? "Click to view detailed analysis" : ""}
                >
                  <div className="batch-img-wrap">
                    <img src={preview} alt={file.name} className="batch-img" />
                    {is_loading && <div className="batch-card-loading"><div className="mini-scan" /></div>}
                    {res && (
                      <div className={`batch-status-indicator ${cls}`}>
                        {["ai_generated","likely_ai","possibly_ai"].includes(rc) ? (
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1v1a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-1H2a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2"/></svg>
                        ) : rc === "uncertain" ? (
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                        ) : (
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
                        )}
                      </div>
                    )}
                    {res && (
                      <div className="batch-view-hint">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
                        </svg>
                        View Details
                      </div>
                    )}
                  </div>
                  <div className="batch-card-info">
                    <p className="batch-name">{file.name.length > 20 ? file.name.slice(0, 17) + "..." : file.name}</p>
                    {res ? (
                      <div className="batch-result">
                        <span className={`batch-verdict ${cls}`}>{short}</span>
                        <span className="batch-confidence">{get_confidence_pct(res)}%</span>
                      </div>
                    ) : (
                      <span className="batch-pending">{is_loading ? "Analyzing..." : "Waiting..."}</span>
                    )}
                  </div>
                  {/* Always visible details button */}
                  {res && (
                    <button className="batch-details-btn" onClick={(e) => { e.stopPropagation(); open_detail(i); }}>
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
                      </svg>
                      View Details
                    </button>
                  )}
                </div>
              )
            })}
          </div>

          {/* Hint text */}
          {done > 0 && !running && !stopped && (
            <p className="batch-hint">Click any image to view detailed analysis</p>
          )}

          {/* Stopped message */}
          {stopped && (
            <div className="batch-stopped-notice">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10"/>
                <rect x="9" y="9" width="6" height="6" rx="1"/>
              </svg>
              <span>Analysis stopped — {done} of {files.length} images analyzed</span>
            </div>
          )}

          {/* Action Button */}
          <div className="batch-actions">
            {running && (
              <button className="stop-batch-btn" onClick={stop_batch}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="6" y="6" width="12" height="12" rx="2"/>
                </svg>
                Stop Analysis
              </button>
            )}
            <button className="run-batch-btn" onClick={run_batch} disabled={running}>
              {running ? (
                <>
                  <span className="spinner-small"></span>
                  Analyzing {progress}/{files.length}...
                </>
              ) : stopped ? (
                <>
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
                    <path d="M3 3v5h5"/>
                  </svg>
                  Resume Analysis
                </>
              ) : done > 0 ? (
                <>
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
                    <path d="M3 3v5h5"/>
                  </svg>
                  Re-analyze All
                </>
              ) : (
                <>
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="10"/>
                    <polygon points="10 8 16 12 10 16 10 8"/>
                  </svg>
                  Analyze {files.length} Image{files.length !== 1 ? "s" : ""}
                </>
              )}
            </button>
          </div>
        </>
      )}

      {/* Detail Modal */}
      {detail_modal && (
        <DetailModal
          result={detail_modal.result}
          preview={detail_modal.preview}
          filename={detail_modal.filename}
          on_close={() => set_detail_modal(null)}
        />
      )}
    </div>
  )
}

// Detail Modal Component
function DetailModal({ result, preview, filename, on_close }) {
  const rc = result.result_class || _infer_class(result.result)
  const cfg = VERDICT_CONFIG[rc] || VERDICT_CONFIG["uncertain"]
  const confidence_pct = get_confidence_pct(result)
  const confidence_band = get_band_label("confidence", result.confidence_band || "medium")
  const reliability_band = get_band_label("reliability", result.reliability_band || "medium")
  const signal_agreement = get_band_label("agreement", result.signal_agreement || "mixed")
  const summary_text = result.assessment_summary || cfg.humanDesc

  return (
    <div className="detail-modal-backdrop" onClick={on_close}>
      <div className="detail-modal" onClick={e => e.stopPropagation()}>
        <button className="modal-close" onClick={on_close}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M18 6L6 18M6 6l12 12"/>
          </svg>
        </button>

        <div className="modal-content">
          {/* Image Preview */}
          <div className="modal-image-side">
            <img src={preview} alt={filename} className="modal-image" />
            <p className="modal-filename">{filename}</p>
          </div>

          {/* Analysis */}
          <div className="modal-analysis-side">
            {/* Verdict */}
            <div className={`modal-verdict ${cfg.cls}`}>
              <span className="modal-verdict-label">{cfg.label}</span>
              <span className="modal-verdict-conf">{confidence_pct}% confidence</span>
            </div>

            <p className="modal-summary">{summary_text}</p>

            <p className="modal-summary">
              {confidence_band} / {reliability_band} / {signal_agreement}
            </p>

            {result.error && (
              <p className="modal-summary">{result.error}</p>
            )}

            {/* Signal Breakdown */}
            <div className="modal-signals">
              <h4 className="modal-signals-title">Analysis Breakdown</h4>
              {Object.entries(result.signals || {}).map(([key, val]) => {
                const meta = SIGNAL_META[key]
                if (!meta) return null
                const score = val?.score ?? 0.5
                const pct = Math.round(score * 100)
                const status = pct > 60 ? "ai" : pct < 40 ? "real" : "uncertain"
                const explanation = pct > 60 ? meta.aiMeans : pct < 40 ? meta.realMeans : meta.unclearMeans

                return (
                  <div key={key} className={`modal-signal ${status}`}>
                    <div className="modal-signal-header">
                      <div className="modal-signal-title">
                        <span className="modal-signal-name">{meta.name}</span>
                        <span className="modal-signal-type">{meta.type}</span>
                      </div>
                      <span className={`modal-signal-score ${status}`}>{pct}%</span>
                    </div>
                    <p className="modal-signal-what">{meta.whatItDoes}</p>
                    <p className="modal-signal-result">{explanation}</p>
                    {val?.signal && (
                      <p className="modal-signal-raw">{_humanize_finding(val.signal)}</p>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function get_confidence_pct(result) {
  return Math.round(result?.confidence_pct ?? ((result?.confidence ?? 0.5) * 100))
}

function get_band_label(kind, value) {
  const labels = {
    confidence: {
      high: "High confidence",
      medium: "Moderate confidence",
      low: "Low confidence",
    },
    reliability: {
      high: "High reliability",
      medium: "Moderate reliability",
      low: "Reduced reliability",
    },
    agreement: {
      strong: "Strong agreement",
      mixed: "Mixed agreement",
      weak: "Weak agreement",
    },
  }

  return labels[kind]?.[value] || value
}

async function get_error_message(response) {
  try {
    const payload = await response.json()
    if (typeof payload?.detail === "string" && payload.detail.trim()) {
      return payload.detail
    }
  } catch {}

  if (response.status === 413) return "File too large to analyze."
  if (response.status === 415) return "Unsupported image format."
  if (response.status >= 500) return "Analysis failed on the server. Please try again."
  return "Analysis failed. Please try again."
}
