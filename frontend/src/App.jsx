import { useState, useCallback, useEffect } from "react"
import UploadZone from "./components/UploadZone"
import ResultPanel from "./components/ResultPanel"
import BatchPanel from "./components/BatchPanel"
import Header from "./components/Header"
import "./index.css"

const API_URL = import.meta.env.VITE_API_URL || "https://rshalvi-letsverify-api.hf.space"

// Sample images for demo - mix of real and AI-generated
const SAMPLE_IMAGES = [
  { url: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800", label: "Mountain", type: "real" },
  { url: "https://www.artificialintelligence-news.com/wp-content/uploads/sites/9/2022/08/dall-e-2-openai-ai-artificial-intelligence-digital-art-painting.jpg", label: "Landscape Art", type: "ai" },
  { url: "https://images.unsplash.com/photo-1518791841217-8f162f1e1131?w=800", label: "Cat Portrait", type: "real" },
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
                  <p className="sample-label">Or try a sample image:</p>
                  <div className="sample-grid">
                    {SAMPLE_IMAGES.map((img, i) => (
                      <button 
                        key={i} 
                        className="sample-btn"
                        onClick={() => analyze_url(img.url, img.label)}
                        aria-label={`Test with ${img.label} (${img.type === 'ai' ? 'AI Generated' : 'Real Photo'})`}
                      >
                        <div className="sample-img-wrap">
                          <img src={img.url} alt={img.label} className="sample-thumb" loading="lazy" />
                          <span className={`sample-type-badge ${img.type}`}>
                            {img.type === 'ai' ? 'AI' : 'Real'}
                          </span>
                        </div>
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
                      Demo Mode — Server temporarily unavailable. Displaying simulated results for demonstration purposes.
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
        
        {/* Landing Page Sections */}
        {!result && !loading && mode === "single" && (
          <>
            <QuickSteps />
            <HowItWorks />
            <BetaNotice />
            <TrustIndicators />
          </>
        )}
      </main>
      <Footer />
    </div>
  )
}

function HeroText() {
  return (
    <div className="hero-text">
      <div className="hero-badge">
        <span className="badge-dot"></span>
        Free AI Detection Tool
      </div>
      <h1 className="hero-title">
        Is this image <em>real</em> or <em>AI-generated?</em>
      </h1>
      <p className="hero-sub">
        Upload any image and get an instant analysis. Our tool examines 4 different signals 
        to tell you whether an image was created by AI or captured by a real camera.
      </p>
      <div className="hero-features">
        <div className="feature-item">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="20 6 9 17 4 12"></polyline></svg>
          No sign-up required
        </div>
        <div className="feature-item">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="20 6 9 17 4 12"></polyline></svg>
          100% free to use
        </div>
        <div className="feature-item">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="20 6 9 17 4 12"></polyline></svg>
          Privacy-first (images not stored)
        </div>
      </div>
    </div>
  )
}

function QuickSteps() {
  return (
    <section className="quick-steps">
      <div className="steps-header">
        <h2 className="steps-title">How to Use</h2>
        <p className="steps-sub">Three simple steps to verify any image</p>
      </div>
      <div className="steps-grid">
        <div className="step-card">
          <div className="step-number">1</div>
          <h3 className="step-name">Upload Image</h3>
          <p className="step-desc">Drag and drop or click to select any JPG, PNG, or WebP image</p>
        </div>
        <div className="step-card">
          <div className="step-number">2</div>
          <h3 className="step-name">AI Analysis</h3>
          <p className="step-desc">Our system runs 4 different detection methods in parallel</p>
        </div>
        <div className="step-card">
          <div className="step-number">3</div>
          <h3 className="step-name">Get Results</h3>
          <p className="step-desc">Receive a detailed breakdown with confidence scores</p>
        </div>
      </div>
    </section>
  )
}

function BetaNotice() {
  return (
    <section className="beta-notice">
      <div className="beta-notice-icon">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="8" x2="12" y2="12"/>
          <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
      </div>
      <div className="beta-notice-content">
        <h3 className="beta-notice-title">Currently in Beta</h3>
        <p className="beta-notice-text">
          This tool is still in development. While we work hard on accuracy, no AI detector is 100% reliable. 
          Use results as a helpful guide, not definitive proof. We are improving every day based on your feedback.
        </p>
      </div>
    </section>
  )
}

function HowItWorks() {
  const signals = [
    { 
      icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>,
      title: "AI Detection Model", 
      desc: "Trained neural network that recognizes patterns unique to AI-generated images" 
    },
    { 
      icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>,
      title: "Metadata Check", 
      desc: "Examines hidden camera data that real photos contain but AI images typically lack" 
    },
    { 
      icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M3 3v18h18"/><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/></svg>,
      title: "Frequency Analysis", 
      desc: "Detects invisible patterns in color frequencies that AI tools often produce" 
    },
    { 
      icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>,
      title: "Noise Analysis", 
      desc: "Checks for natural camera sensor noise that real photographs always have" 
    },
  ]
  
  return (
    <section className="how-section">
      <div className="section-header">
        <h2 className="section-title">What We Analyze</h2>
        <p className="section-sub">Four independent methods working together for accurate results</p>
      </div>
      <div className="how-grid">
        {signals.map((s, i) => (
          <div key={i} className="how-card">
            <div className="how-icon">{s.icon}</div>
            <h3 className="how-card-title">{s.title}</h3>
            <p className="how-card-desc">{s.desc}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

function TrustIndicators() {
  const items = [
    {
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>,
      title: "Privacy First",
      desc: "Images are analyzed and immediately discarded. We never store your uploads."
    },
    {
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>,
      title: "Open Source",
      desc: "Full transparency. Review our code on GitHub anytime."
    },
    {
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>,
      title: "Community Driven",
      desc: "Have feedback? We actively respond to issues and suggestions."
    }
  ]
  
  return (
    <section className="trust-section" aria-labelledby="trust-heading">
      <h2 id="trust-heading" className="sr-only">Why Trust Us</h2>
      <div className="trust-grid">
        {items.map((item, i) => (
          <article key={i} className="trust-item">
            <div className="trust-icon" aria-hidden="true">{item.icon}</div>
            <div className="trust-text">
              <h3>{item.title}</h3>
              <p>{item.desc}</p>
            </div>
          </article>
        ))}
      </div>
    </section>
  )
}

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <div className="footer-brand">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2.5">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          <span>LetsVerify</span>
        </div>
        <div className="footer-links">
          <a href="https://github.com/shalvirajpura2/letsverify" target="_blank" rel="noopener noreferrer">GitHub</a>
          <span className="footer-dot"></span>
          <a href="https://github.com/shalvirajpura2/letsverify/issues" target="_blank" rel="noopener noreferrer">Report Bug</a>
          <span className="footer-dot"></span>
          <a href="https://github.com/shalvirajpura2/letsverify/discussions" target="_blank" rel="noopener noreferrer">Feedback</a>
        </div>
        <p className="footer-disclaimer">
          Results are informational only. Not definitive proof of authenticity.
        </p>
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
