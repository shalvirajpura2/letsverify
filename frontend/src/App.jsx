import { useState, useCallback, useEffect } from "react"
import UploadZone from "./components/UploadZone"
import ResultPanel from "./components/ResultPanel"
import BatchPanel from "./components/BatchPanel"
import Header from "./components/Header"
import "./index.css"

const API_URL = import.meta.env.VITE_API_URL || "https://rshalvi-letsverify-api.hf.space"

// Sample images for demo - mix of real and AI-generated
const SAMPLE_IMAGES = [
  { url: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800", label: "Mountain (Real)", expected: "real" },
  { url: "https://www.artificialintelligence-news.com/wp-content/uploads/sites/9/2022/08/dall-e-2-openai-ai-artificial-intelligence-digital-art-painting.jpg", label: "AI Art (DALL-E)", expected: "ai" },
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
        
        {/* How It Works Section */}
        {!result && !loading && mode === "single" && (
          <>
            <BetaNotice />
            <HowItWorks />
            <FeedbackSection />
            <GitHubCTA />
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
      <div className="hero-label-group">
        <span className="hero-label">Multi-Signal Forensics</span>
        <span className="beta-badge">Beta</span>
      </div>
      <h1 className="hero-title">Verify Image<br /><em>Authenticity</em></h1>
      <p className="hero-sub">
        Our forensic analysis combines four independent detection methods — AI classification,
        metadata examination, frequency spectrum analysis, and noise pattern evaluation —
        to deliver transparent, confidence-rated assessments of image authenticity.
      </p>
      <div className="hero-signals">
        {["AI Classification", "Metadata Forensics", "Frequency Analysis", "Noise Patterns"].map(s => (
          <span key={s} className="signal-tag">{s}</span>
        ))}
      </div>
    </div>
  )
}

function BetaNotice() {
  return (
    <section className="beta-notice">
      <div className="beta-notice-icon">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="8" x2="12" y2="12"/>
          <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
      </div>
      <div className="beta-notice-content">
        <h3 className="beta-notice-title">This Tool is Currently in Development</h3>
        <p className="beta-notice-text">
          LetsVerify is an evolving project, and while we strive for accuracy, results may not always be 
          perfectly reliable. AI detection is a challenging problem, and no tool can guarantee 100% accuracy. 
          We recommend using these results as one data point among many, rather than as definitive proof.
        </p>
        <p className="beta-notice-text">
          We are actively working to improve detection accuracy and expand our analysis capabilities. 
          Your patience and feedback help us build a better tool for everyone.
        </p>
      </div>
    </section>
  )
}

function HowItWorks() {
  const signals = [
    { 
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z"/><path d="M16 14a4 4 0 0 0-8 0v4h8v-4z"/><circle cx="12" cy="6" r="1"/></svg>,
      title: "AI Classification", 
      desc: "A machine learning model analyzes the image to identify patterns commonly found in AI-generated content, providing a confidence-weighted probability score." 
    },
    { 
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>,
      title: "Metadata Examination", 
      desc: "Inspects embedded EXIF data for camera information, editing history, and software signatures. Authentic photographs typically contain rich, consistent metadata." 
    },
    { 
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M3 3v18h18"/><path d="M18 9l-5 5-4-4-6 6"/></svg>,
      title: "Frequency Analysis", 
      desc: "Examines the image's frequency spectrum to detect subtle artifacts and periodic patterns that may indicate AI generation methods like diffusion or GANs." 
    },
    { 
      icon: <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>,
      title: "Noise Pattern Analysis", 
      desc: "Evaluates sensor noise characteristics. Real cameras produce distinct noise signatures, while AI-generated images often exhibit unnaturally uniform textures." 
    },
  ]
  
  return (
    <section className="how-section">
      <h2 className="how-title">How It Works</h2>
      <p className="how-sub">
        Our analysis pipeline processes your image through four independent detection systems simultaneously. 
        The results are then combined using an adaptive weighting algorithm that accounts for the reliability 
        of each signal based on image characteristics.
      </p>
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
        <h3 className="how-verdict-title">Seven-Level Confidence System</h3>
        <p className="how-verdict-desc">
          Rather than providing a simple yes or no answer, our system delivers nuanced assessments across 
          seven confidence levels: AI Generated, Likely AI, Possibly AI, Uncertain, Possibly Real, Likely Real, 
          and Real Photograph. This approach provides transparency about the certainty of each analysis.
        </p>
      </div>
    </section>
  )
}

function FeedbackSection() {
  return (
    <section className="feedback-section">
      <h2 className="feedback-title">Share Your Thoughts</h2>
      <p className="feedback-desc">
        Your feedback is invaluable in helping us improve LetsVerify. Whether you have encountered an 
        inaccurate result, have suggestions for new features, or simply want to share your experience, 
        we would be grateful to hear from you.
      </p>
      <div className="feedback-options">
        <a 
          href="https://github.com/shalvirajpura2/letsverify/issues/new" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="feedback-btn"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
          </svg>
          Report an Issue
        </a>
        <a 
          href="https://github.com/shalvirajpura2/letsverify/discussions" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="feedback-btn secondary"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
          Start a Discussion
        </a>
      </div>
    </section>
  )
}

function GitHubCTA() {
  return (
    <section className="github-cta">
      <div className="github-cta-content">
        <h3 className="github-cta-title">Find This Tool Useful?</h3>
        <p className="github-cta-desc">
          If LetsVerify has been helpful to you, consider starring the project on GitHub. 
          Your support helps others discover this tool and motivates continued development.
        </p>
        <a 
          href="https://github.com/shalvirajpura2/letsverify" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="github-star-btn"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 .587l3.668 7.568 8.332 1.151-6.064 5.828 1.48 8.279-7.416-3.967-7.417 3.967 1.481-8.279-6.064-5.828 8.332-1.151z"/>
          </svg>
          Star on GitHub
        </a>
      </div>
    </section>
  )
}

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-content">
        <div className="footer-brand">
          <span className="footer-logo">LetsVerify</span>
          <span className="footer-tagline">AI Image Forensics</span>
        </div>
        <div className="footer-links">
          <a href="https://github.com/shalvirajpura2/letsverify" target="_blank" rel="noopener noreferrer" className="footer-link">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
            Source Code
          </a>
          <a href="https://github.com/shalvirajpura2/letsverify/issues" target="_blank" rel="noopener noreferrer" className="footer-link">
            Report Issue
          </a>
        </div>
        <div className="footer-disclaimer">
          <p>This tool is provided for informational purposes only. Results should not be considered definitive proof of image authenticity.</p>
        </div>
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
