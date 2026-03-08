import { useState, useCallback, useEffect } from "react"
import UploadZone from "./components/UploadZone"
import ResultPanel from "./components/ResultPanel"
import BatchPanel from "./components/BatchPanel"
import Header from "./components/Header"
import "./index.css"

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000"

// Sample images for demo
const SAMPLE_IMAGES = [
  { url: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800", label: "Mountain (Real)", expected: "real" },
  { url: "https://images.unsplash.com/photo-1518791841217-8f162f1e1131?w=800", label: "Cat (Real)", expected: "real" },
]

export default function App() {
  const [mode, set_mode] = useState("single")
  const [result, set_result] = useState(null)
  const [loading, set_loading] = useState(false)
  const [preview, set_preview] = useState(null)
  const [api_status, set_api_status] = useState("checking") // checking | online | offline | waking
  const [is_demo, set_is_demo] = useState(false)
  const [wake_time, set_wake_time] = useState(0)

  // Check API health on mount
  useEffect(() => {
    check_api_health()
  }, [])

  const check_api_health = async () => {
    set_api_status("checking")
    const start = Date.now()
    try {
      const res = await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(60000) })
      if (res.ok) {
        set_api_status("online")
        set_wake_time(Math.round((Date.now() - start) / 1000))
      } else {
        set_api_status("offline")
      }
    } catch {
      set_api_status("offline")
    }
  }

  const analyze_image = useCallback(async (file) => {
    set_loading(true)
    set_result(null)
    set_is_demo(false)
    const reader = new FileReader()
    reader.onload = (e) => set_preview(e.target.result)
    reader.readAsDataURL(file)
    
    if (api_status !== "online") {
      set_api_status("waking")
    }
    
    try {
      const form = new FormData()
      form.append("file", file)
      const res = await fetch(`${API_URL}/detect`, { method: "POST", body: form })
      if (!res.ok) throw new Error("detection failed")
      const data = await res.json()
      set_result(data)
      set_api_status("online")
    } catch {
      set_is_demo(true)
      set_result(demo_result(file.name))
    } finally {
      set_loading(false)
    }
  }, [api_status])

  const analyze_url = useCallback(async (url, filename) => {
    set_loading(true)
    set_result(null)
    set_is_demo(false)
    set_preview(url)
    
    try {
      const response = await fetch(url)
      const blob = await response.blob()
      const file = new File([blob], filename, { type: blob.type })
      
      const form = new FormData()
      form.append("file", file)
      const res = await fetch(`${API_URL}/detect`, { method: "POST", body: form })
      if (!res.ok) throw new Error("detection failed")
      const data = await res.json()
      set_result(data)
      set_api_status("online")
    } catch {
      set_is_demo(true)
      set_result(demo_result(filename))
    } finally {
      set_loading(false)
    }
  }, [])

  const reset = () => { set_result(null); set_preview(null); set_is_demo(false) }

  return (
    <div className="app">
      <Header mode={mode} set_mode={set_mode} />
      
      {/* API Status Banner */}
      {api_status === "checking" && (
        <div className="status-banner checking">
          <span className="status-dot pulse"></span>
          Connecting to analysis server...
        </div>
      )}
      {api_status === "waking" && (
        <div className="status-banner waking">
          <span className="status-dot pulse"></span>
          Waking up server (free tier cold start ~30-60s)...
        </div>
      )}
      {api_status === "offline" && (
        <div className="status-banner offline">
          <span className="status-dot"></span>
          Server offline — demo mode active
          <button className="retry-btn" onClick={check_api_health}>retry</button>
        </div>
      )}
      
      <main className="main">
        {mode === "single" ? (
          <div className="single-layout">
            <div className="left-col">
              <UploadZone on_file={analyze_image} loading={loading} preview={preview} on_reset={reset} />
              
              {/* Sample Images */}
              {!preview && !loading && (
                <div className="sample-section">
                  <p className="sample-label">or try a sample image</p>
                  <div className="sample-grid">
                    {SAMPLE_IMAGES.map((img, i) => (
                      <button 
                        key={i} 
                        className="sample-btn"
                        onClick={() => analyze_url(img.url, img.label)}
                      >
                        <img src={img.url} alt={img.label} className="sample-thumb" />
                        <span className="sample-name">{img.label}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
            
            <div className="right-col">
              {(result || loading) && (
                <>
                  {is_demo && (
                    <div className="demo-banner">
                      <span>⚡</span> Demo mode — server unavailable, showing simulated result
                    </div>
                  )}
                  <ResultPanel result={result} loading={loading} />
                </>
              )}
              {!result && !loading && <HeroText />}
            </div>
          </div>
        ) : (
          <BatchPanel api_url={API_URL} />
        )}
        
        {/* How It Works Section */}
        {!result && !loading && mode === "single" && (
          <HowItWorks />
        )}
      </main>
      <Footer />
    </div>
  )
}

function HeroText() {
  return (
    <div className="hero-text">
      <div className="hero-label">multi-signal forensics</div>
      <h1 className="hero-title">Is this image<br /><em>real?</em></h1>
      <p className="hero-sub">
        Our forensic pipeline fuses four independent signals — a trained AI classifier,
        EXIF metadata analysis, frequency domain artifacts, and noise pattern statistics —
        to produce a calibrated verdict across seven confidence levels.
      </p>
      <div className="hero-signals">
        {["AI classifier", "metadata forensics", "frequency analysis", "noise patterns"].map(s => (
          <span key={s} className="signal-tag">{s}</span>
        ))}
      </div>
    </div>
  )
}

function HowItWorks() {
  const signals = [
    { icon: "🧠", title: "AI Classifier", desc: "HuggingFace transformer model trained to detect AI-generated images with temperature-scaled confidence." },
    { icon: "📷", title: "Metadata Analysis", desc: "Examines EXIF data for camera info, GPS, and AI software signatures. Real photos have rich metadata." },
    { icon: "📊", title: "Frequency Analysis", desc: "FFT spectral analysis detects diffusion artifacts and GAN periodic patterns invisible to human eye." },
    { icon: "🔬", title: "Noise Patterns", desc: "Real cameras produce characteristic sensor noise. AI images are often unnaturally smooth." },
  ]
  
  return (
    <section className="how-section">
      <h2 className="how-title">How It Works</h2>
      <p className="how-sub">Four independent detectors analyze your image in parallel, then our fusion algorithm combines their signals with adaptive weighting.</p>
      <div className="how-grid">
        {signals.map((s, i) => (
          <div key={i} className="how-card">
            <span className="how-icon">{s.icon}</span>
            <h3 className="how-card-title">{s.title}</h3>
            <p className="how-card-desc">{s.desc}</p>
          </div>
        ))}
      </div>
      <div className="how-verdict">
        <h3 className="how-verdict-title">7-Class Verdict System</h3>
        <p className="how-verdict-desc">Instead of binary real/fake, we provide nuanced confidence levels: AI Generated → Likely AI → Possibly AI → Uncertain → Possibly Real → Likely Real → Real Photograph</p>
      </div>
    </section>
  )
}

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-left">
        <span>letsverify</span>
        <span className="footer-sep">·</span>
        <span>ai image forensics</span>
      </div>
      <div className="footer-right">
        <a href="https://github.com/shalvirajpura2/letsverify" target="_blank" rel="noopener noreferrer" className="footer-link">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
          GitHub
        </a>
      </div>
    </footer>
  )
}

// Demo fallback — cycles through different verdicts by filename hash
function demo_result(filename) {
  const hash = filename.split("").reduce((a, c) => a + c.charCodeAt(0), 0)
  const bucket = hash % 4

  const demos = [
    {
      result: "AI Generated", result_class: "ai_generated",
      confidence: 0.91, confidence_pct: 91.0,
      model_available: true, consensus_conflict: false,
      verdict: ["trained AI detector strongly indicates synthetic origin", "no camera EXIF metadata — common in AI-generated images", "frequency spectrum shows AI generation artifacts"],
      signals: {
        ai_model:  { score: 0.92, signal: "model strongly indicates AI generation" },
        metadata:  { score: 0.72, signal: "no camera metadata — missing EXIF is common in AI images" },
        frequency: { score: 0.74, signal: "frequency spectrum strongly suggests AI generation" },
        noise:     { score: 0.68, signal: "noise pattern strongly suggests AI generation" },
      }
    },
    {
      result: "Real Photograph", result_class: "real",
      confidence: 0.11, confidence_pct: 89.0,
      model_available: true, consensus_conflict: false,
      verdict: ["trained AI detector strongly indicates authentic origin", "rich camera metadata strongly indicates real photograph", "frequency distribution follows natural 1/f² law"],
      signals: {
        ai_model:  { score: 0.08, signal: "model strongly indicates real photograph" },
        metadata:  { score: 0.12, signal: "rich camera metadata: 6 camera fields, GPS data" },
        frequency: { score: 0.22, signal: "frequency distribution consistent with real photograph" },
        noise:     { score: 0.19, signal: "noise pattern consistent with real camera sensor" },
      }
    },
    {
      result: "Uncertain", result_class: "uncertain",
      confidence: 0.50, confidence_pct: 50.0,
      model_available: true, consensus_conflict: true,
      verdict: ["AI classifier returned uncertain prediction", "partial metadata — some camera fields present", "frequency analysis inconclusive"],
      signals: {
        ai_model:  { score: 0.52, signal: "model prediction uncertain — borderline image" },
        metadata:  { score: 0.42, signal: "partial metadata — some camera fields present" },
        frequency: { score: 0.48, signal: "frequency analysis inconclusive" },
        noise:     { score: 0.55, signal: "noise analysis inconclusive" },
      }
    },
    {
      result: "Likely AI Generated", result_class: "likely_ai",
      confidence: 0.74, confidence_pct: 74.0,
      model_available: true, consensus_conflict: false,
      verdict: ["trained AI detector suggests possible AI generation", "no camera EXIF metadata", "noise pattern is unnaturally smooth — typical of AI images"],
      signals: {
        ai_model:  { score: 0.71, signal: "model suggests possible AI generation" },
        metadata:  { score: 0.72, signal: "no camera metadata" },
        frequency: { score: 0.58, signal: "frequency artifacts suggest possible AI generation" },
        noise:     { score: 0.67, signal: "noise pattern strongly suggests AI generation" },
      }
    },
  ]

  return { filename, ...demos[bucket] }
}
