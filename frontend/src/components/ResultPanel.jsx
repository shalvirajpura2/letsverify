import { useEffect, useState } from "react"

// Analysis steps shown during loading
const ANALYSIS_STEPS = [
  { text: "Preprocessing image...", duration: 800 },
  { text: "Running AI classifier model...", duration: 2000 },
  { text: "Extracting EXIF metadata...", duration: 600 },
  { text: "Analyzing frequency domain patterns...", duration: 1200 },
  { text: "Computing noise statistics...", duration: 1000 },
  { text: "Fusing signals & calibrating...", duration: 1500 },
  { text: "Generating forensic report...", duration: 800 },
]

// Maps result_class from backend to display config
const VERDICT_CONFIG = {
  ai_generated:   { label: "AI Generated",           cls: "ai",           icon: "⬡", desc: "This image shows strong forensic indicators of AI synthesis. Multiple signals — spectral artifacts, noise uniformity, and/or classifier output — converge on AI origin." },
  likely_ai:      { label: "Likely AI Generated",     cls: "likely-ai",    icon: "◈", desc: "Forensic signals lean strongly toward AI generation. One or more detectors are highly confident, though some supporting signals are mixed." },
  possibly_ai:    { label: "Possibly AI Generated",   cls: "possibly-ai",  icon: "◇", desc: "Some forensic signals suggest AI generation, but the evidence is not definitive. This image may be real, heavily edited, or a synthetic-photo hybrid." },
  uncertain:      { label: "Uncertain",               cls: "uncertain",    icon: "○", desc: "Signals are balanced between AI and real. This image may be a hybrid, heavily edited, or simply difficult to classify. No strong conclusion can be drawn." },
  possibly_real:  { label: "Possibly Real Photograph",cls: "possibly-real", icon: "◇", desc: "Forensic signals lean toward a real photograph, but evidence is not conclusive. Some AI indicators are present — this may be an edited or composited image." },
  likely_real:    { label: "Likely Real Photograph",  cls: "likely-real",  icon: "◈", desc: "Multiple signals point to authentic photographic origin. Camera metadata and natural noise patterns are consistent with real capture." },
  real:           { label: "Real Photograph",         cls: "real",         icon: "⬡", desc: "Strong forensic evidence of authentic photographic origin. Camera metadata, natural frequency distribution, and sensor noise all point to a real camera." },
}

const SIGNAL_META = {
  ai_model:   { label: "AI Classifier",        unit: "P(AI)" },
  metadata:   { label: "Camera Metadata",      unit: "suspicion" },
  frequency:  { label: "Frequency Artifacts",  unit: "P(AI)" },
  noise:      { label: "Noise Patterns",       unit: "P(AI)" },
}

function AnalysisLoader() {
  const [step_index, set_step_index] = useState(0)
  const [progress, set_progress] = useState(0)
  
  useEffect(() => {
    let total_time = 0
    const timers = []
    
    ANALYSIS_STEPS.forEach((step, i) => {
      timers.push(setTimeout(() => set_step_index(i), total_time))
      total_time += step.duration
    })
    
    // Progress bar animation
    const interval = setInterval(() => {
      set_progress(p => Math.min(p + 1, 95))
    }, 80)
    
    return () => {
      timers.forEach(t => clearTimeout(t))
      clearInterval(interval)
    }
  }, [])
  
  return (
    <div className="analysis-loader">
      <div className="loader-header">
        <div className="loader-icon">
          <svg className="spinner" viewBox="0 0 50 50">
            <circle className="path" cx="25" cy="25" r="20" fill="none" strokeWidth="4"/>
          </svg>
        </div>
        <div className="loader-title">Forensic Analysis</div>
      </div>
      
      <div className="progress-bar-container">
        <div className="progress-bar" style={{ width: `${progress}%` }}></div>
      </div>
      
      <div className="steps-container">
        {ANALYSIS_STEPS.map((step, i) => (
          <div 
            key={i} 
            className={`step-item ${i < step_index ? 'completed' : i === step_index ? 'active' : 'pending'}`}
          >
            <span className="step-indicator">
              {i < step_index ? '✓' : i === step_index ? '◉' : '○'}
            </span>
            <span className="step-text">{step.text}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function ResultPanel({ result, loading }) {
  const [visible, set_visible] = useState(false)
  useEffect(() => {
    if (result) {
      set_visible(false)
      const t = setTimeout(() => set_visible(true), 60)
      return () => clearTimeout(t)
    }
  }, [result])

  if (loading) return (
    <div className="result-panel loading-panel">
      <AnalysisLoader />
    </div>
  )

  if (!result) return null

  const rc = result.result_class || _infer_class(result.result)
  const cfg = VERDICT_CONFIG[rc] || VERDICT_CONFIG["uncertain"]
  const pct = result.confidence_pct ?? Math.round((result.confidence ?? 0.5) * 100)
  const is_ai_side = ["ai_generated","likely_ai","possibly_ai"].includes(rc)
  const conflict = result.consensus_conflict

  return (
    <div className={`result-panel ${visible ? "visible" : ""}`}>

      {/* Verdict Badge */}
      <div className={`verdict-badge ${cfg.cls}`}>
        <span className="verdict-icon">{cfg.icon}</span>
        <span className="verdict-label">{cfg.label}</span>
      </div>

      {/* Consensus Conflict Warning */}
      {conflict && (
        <div className="conflict-banner">
          <span className="conflict-icon">⚠</span>
          <span className="conflict-text">
            Signals conflict — primary classifier and supporting detectors disagree.
            Result may be less reliable.
          </span>
        </div>
      )}

      {/* Confidence */}
      <div className="confidence-block">
        <div className="confidence-row">
          <span className="conf-label">AI probability score</span>
          <span className="conf-value">{Math.round((result.confidence ?? 0.5) * 100)}%</span>
        </div>
        <div className="conf-bar-track">
          <div
            className={`conf-bar-fill ${cfg.cls}`}
            style={{ width: `${Math.round((result.confidence ?? 0.5) * 100)}%` }}
          />
        </div>
        <div className="conf-scale">
          <span>real</span>
          <span>uncertain</span>
          <span>AI</span>
        </div>
      </div>

      {/* Signal breakdown */}
      <div className="signals-section">
        <div className="section-label">detector signals</div>
        <div className="signals-grid">
          {Object.entries(result.signals || {}).map(([key, val]) => {
            const meta = SIGNAL_META[key] || { label: key, unit: "score" }
            return (
              <SignalRow
                key={key}
                label={meta.label}
                score={val?.score ?? 0.5}
                signal={val?.signal ?? ""}
              />
            )
          })}
        </div>
      </div>

      {/* Why block */}
      <div className="why-block">
        <div className="section-label">forensic findings</div>
        <ul className="why-list">
          {(result.verdict || []).map((v, i) => (
            <li key={i} className="why-item">
              <span className={`why-dot ${is_ai_side ? "ai" : rc === "uncertain" ? "unc" : "real"}`} />
              {v}
            </li>
          ))}
        </ul>
      </div>

      {/* Plain explanation */}
      <div className="plain-explain">
        {cfg.desc}
      </div>

      {/* Share/Copy Result */}
      <div className="result-actions">
        <button 
          className="action-btn"
          onClick={() => {
            const text = `LetsVerify Analysis: ${cfg.label} (${Math.round((result.confidence ?? 0.5) * 100)}% AI probability)\n\nFindings:\n${(result.verdict || []).map(v => `• ${v}`).join('\n')}\n\nAnalyze your images at: ${window.location.origin}`
            navigator.clipboard.writeText(text).then(() => {
              const btn = document.querySelector('.action-btn')
              btn.classList.add('copied')
              setTimeout(() => btn.classList.remove('copied'), 2000)
            })
          }}
          aria-label="Copy results to clipboard"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
          </svg>
          <span className="btn-text">Copy Result</span>
          <span className="btn-copied">Copied!</span>
        </button>
      </div>

      {/* Model availability note */}
      {result.model_available === false && (
        <div className="model-note">
          ℹ AI classifier unavailable — verdict based on metadata, frequency, and noise analysis only.
        </div>
      )}
    </div>
  )
}

function SignalRow({ label, score, signal }) {
  const pct = Math.round(score * 100)
  // Color: high score = AI (red), mid = amber, low = real (green)
  const level = pct > 63 ? "high" : pct > 43 ? "mid" : "low"
  return (
    <div className="signal-row">
      <div className="signal-top">
        <span className="signal-name">{label}</span>
        <span className={`signal-score ${level}`}>{pct}%</span>
      </div>
      <div className="signal-bar-track">
        <div className={`signal-bar-fill ${level}`} style={{ width: `${pct}%` }} />
      </div>
      <p className="signal-text">{signal}</p>
    </div>
  )
}

// Fallback: infer result_class from legacy "result" string
function _infer_class(result_str) {
  if (!result_str) return "uncertain"
  const r = result_str.toLowerCase()
  if (r.includes("ai generated") && !r.includes("likely") && !r.includes("possibly")) return "ai_generated"
  if (r.includes("likely ai")) return "likely_ai"
  if (r.includes("possibly ai")) return "possibly_ai"
  if (r === "real photograph") return "real"
  if (r.includes("likely real")) return "likely_real"
  if (r.includes("possibly real")) return "possibly_real"
  return "uncertain"
}
