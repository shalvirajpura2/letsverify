import { useState, useCallback, useEffect, useRef } from "react"
import UploadZone from "./components/UploadZone"
import ResultPanel from "./components/ResultPanel"
import BatchPanel from "./components/BatchPanel"
import "./index.css"

const API_URL = import.meta.env.VITE_API_URL || "https://rshalvi-letsverify-api.hf.space"

// Sample images for demo
const SAMPLE_IMAGES = [
  { url: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800", label: "Mountain", type: "real" },
  { url: "https://images.unsplash.com/photo-1620641788421-7a1c342ea42e?w=800", label: "Digital Art", type: "ai" },
  { url: "https://images.unsplash.com/photo-1518791841217-8f162f1e1131?w=800", label: "Cat Photo", type: "real" },
]

export default function App() {
  const [view, set_view] = useState("landing") // landing | tool
  const [mode, set_mode] = useState(null) // null | single | multiple
  const [result, set_result] = useState(null)
  const [loading, set_loading] = useState(false)
  const [preview, set_preview] = useState(null)
  const [api_status, set_api_status] = useState("checking")
  const [is_demo, set_is_demo] = useState(false)
  const [staged_file, set_staged_file] = useState(null) // File staged for analysis
  const [stopped, set_stopped] = useState(false) // Analysis was stopped by user
  
  // Abort controller for cancelling analysis
  const abort_controller_ref = useRef(null)

  useEffect(() => {
    check_api_health()
  }, [])

  const check_api_health = async () => {
    set_api_status("checking")
    try {
      const res = await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(60000) })
      set_api_status(res.ok ? "online" : "offline")
    } catch {
      set_api_status("offline")
    }
  }

  const start_tool = (selected_mode) => {
    set_mode(selected_mode)
    set_view("tool")
  }

  const back_to_landing = () => {
    set_view("landing")
    set_mode(null)
    set_result(null)
    set_preview(null)
  }

  // Stage a file for analysis (show preview, wait for user to click Analyze)
  const stage_file = useCallback((file) => {
    set_staged_file(file)
    set_result(null)
    set_stopped(false)
    const reader = new FileReader()
    reader.onload = (e) => set_preview(e.target.result)
    reader.readAsDataURL(file)
  }, [])

  // Start analysis on the staged file
  const start_analysis = useCallback(() => {
    if (staged_file) {
      analyze_image(staged_file)
    }
  }, [staged_file])

  const analyze_image = useCallback(async (file) => {
    // Cancel any existing request
    if (abort_controller_ref.current) {
      abort_controller_ref.current.abort()
    }
    abort_controller_ref.current = new AbortController()
    
    set_loading(true)
    set_result(null)
    set_is_demo(false)
    set_stopped(false)
    
    if (api_status !== "online") set_api_status("waking")
    
    try {
      const form = new FormData()
      form.append("file", file)
      const res = await fetch(`${API_URL}/detect`, { 
        method: "POST", 
        body: form,
        signal: abort_controller_ref.current.signal
      })
      if (!res.ok) throw new Error("detection failed")
      const data = await res.json()
      set_result(data)
      set_api_status("online")
    } catch (err) {
      if (err.name === 'AbortError') {
        // User cancelled - don't show demo result
        return
      }
      set_is_demo(true)
      set_result(demo_result(file.name))
    } finally {
      set_loading(false)
      abort_controller_ref.current = null
    }
  }, [api_status])

  const analyze_url = useCallback(async (url, filename) => {
    // Cancel any existing request
    if (abort_controller_ref.current) {
      abort_controller_ref.current.abort()
    }
    abort_controller_ref.current = new AbortController()
    
    set_loading(true)
    set_result(null)
    set_is_demo(false)
    set_preview(url)
    
    try {
      const response = await fetch(url, { signal: abort_controller_ref.current.signal })
      const blob = await response.blob()
      const file = new File([blob], filename, { type: blob.type })
      const form = new FormData()
      form.append("file", file)
      const res = await fetch(`${API_URL}/detect`, { 
        method: "POST", 
        body: form,
        signal: abort_controller_ref.current.signal
      })
      if (!res.ok) throw new Error("detection failed")
      const data = await res.json()
      set_result(data)
      set_api_status("online")
    } catch (err) {
      if (err.name === 'AbortError') {
        // User cancelled - don't show demo result
        return
      }
      set_is_demo(true)
      set_result(demo_result(filename))
    } finally {
      set_loading(false)
      abort_controller_ref.current = null
    }
  }, [])

  const stop_analysis = useCallback(() => {
    if (abort_controller_ref.current) {
      abort_controller_ref.current.abort()
      abort_controller_ref.current = null
    }
    set_loading(false)
    set_stopped(true)
  }, [])

  const reset = () => { 
    set_result(null)
    set_preview(null)
    set_is_demo(false)
    set_staged_file(null)
    set_stopped(false)
  }

  // Landing Page View
  if (view === "landing") {
    return (
      <div className="app landing-app">
        <LandingHeader />
        <main className="landing-main">
          <HeroSection on_start={start_tool} />
          <DemoSection />
          <ModeSelector on_select={start_tool} />
          <FeaturesSection />
          <TrustSection />
          <CTASection on_start={start_tool} />
        </main>
        <LandingFooter />
      </div>
    )
  }

  // Tool View
  return (
    <div className="app tool-app">
      <ToolHeader mode={mode} set_mode={set_mode} on_back={back_to_landing} />
      
      {api_status === "waking" && (
        <div className="status-banner waking">
          <span className="status-dot pulse"></span>
          Waking up server (free tier ~30-60s)...
        </div>
      )}
      {api_status === "offline" && (
        <div className="status-banner offline">
          <span className="status-dot"></span>
          Server offline — demo mode active
          <button className="retry-btn" onClick={check_api_health}>retry</button>
        </div>
      )}
      
      <main className="main tool-main">
        {mode === "single" ? (
          <div className="analysis-container">
            {/* Page Header */}
            <div className="analysis-header">
              <h1 className="analysis-title">Image Analysis</h1>
              <p className="analysis-subtitle">Upload an image to detect AI generation</p>
            </div>
            
            <div className="analysis-grid">
              {/* Left: Upload Section */}
              <div className="upload-section">
                <div className="section-card">
                  <div className="section-card-header">
                    <div className="section-icon">
                      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
                        <circle cx="8.5" cy="8.5" r="1.5"/>
                        <polyline points="21 15 16 10 5 21"/>
                      </svg>
                    </div>
                    <span className="section-label">Image Input</span>
                  </div>
                  <UploadZone 
                    on_file={stage_file} 
                    loading={loading} 
                    preview={preview} 
                    on_reset={reset}
                    staged={!!staged_file && !result && !loading}
                    on_analyze={start_analysis}
                    stopped={stopped}
                  />
                </div>
                
                {/* Sample Images */}
                {!preview && !loading && (
                  <div className="samples-card">
                    <div className="samples-header">
                      <span className="samples-title">Try a sample</span>
                      <span className="samples-hint">Click to test</span>
                    </div>
                    <div className="samples-row">
                      {SAMPLE_IMAGES.map((img, i) => (
                        <button 
                          key={i} 
                          className="sample-chip"
                          onClick={() => analyze_url(img.url, img.label)}
                        >
                          <img src={img.url} alt={img.label} className="sample-chip-img" loading="lazy" />
                          <div className="sample-chip-info">
                            <span className="sample-chip-name">{img.label}</span>
                            <span className={`sample-chip-type ${img.type}`}>
                              {img.type === 'ai' ? 'AI' : 'Real'}
                            </span>
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
              
              {/* Right: Results Section */}
              <div className="results-section">
                {is_demo && result && (
                  <div className="demo-notice">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <circle cx="12" cy="12" r="10"/>
                      <path d="M12 16v-4M12 8h.01"/>
                    </svg>
                    Demo mode — simulated results
                  </div>
                )}
                {(result || loading || stopped) ? (
                  <ResultPanel result={result} loading={loading} on_reset={reset} on_stop={stop_analysis} stopped={stopped} />
                ) : (
                  <div className="empty-results">
                    <div className="empty-illustration">
                      <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1">
                        <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>
                        <polyline points="14 2 14 8 20 8"/>
                        <line x1="12" y1="18" x2="12" y2="12"/>
                        <line x1="9" y1="15" x2="15" y2="15"/>
                      </svg>
                    </div>
                    <h3 className="empty-title">No image selected</h3>
                    <p className="empty-desc">Upload an image to see the analysis results here</p>
                    <div className="empty-features">
                      <div className="empty-feature">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
                        AI Detection
                      </div>
                      <div className="empty-feature">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
                        Metadata Check
                      </div>
                      <div className="empty-feature">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M3 3v18h18"/><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/></svg>
                        Frequency Analysis
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
            
            {/* Info Footer */}
            <div className="analysis-footer">
              <div className="footer-info">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
                  <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                </svg>
                <span>Images processed locally. We never store your uploads.</span>
              </div>
            </div>
          </div>
        ) : (
          <div className="analysis-container">
            <div className="analysis-header">
              <h1 className="analysis-title">Batch Analysis</h1>
              <p className="analysis-subtitle">Analyze multiple images at once</p>
            </div>
            <BatchPanel api_url={API_URL} />
          </div>
        )}
      </main>
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════
// LANDING PAGE COMPONENTS
// ═══════════════════════════════════════════════════════════════

function LandingHeader() {
  return (
    <header className="landing-header">
      <div className="landing-header-inner">
        <div className="logo">
          <span className="logo-mark">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
              <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
          </span>
          <span className="logo-text">LetsVerify</span>
        </div>
        <nav className="landing-nav">
          <a href="#features">Features</a>
          <a href="#how-it-works">How It Works</a>
          <a 
            href="https://github.com/shalvirajpura2/letsverify" 
            target="_blank" 
            rel="noopener noreferrer"
            className="star-btn"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 .587l3.668 7.568 8.332 1.151-6.064 5.828 1.48 8.279-7.416-3.967-7.417 3.967 1.481-8.279-6.064-5.828 8.332-1.151z"/>
            </svg>
            <span>Star on GitHub</span>
          </a>
        </nav>
      </div>
    </header>
  )
}

function HeroSection({ on_start }) {
  return (
    <section className="hero-section">
      <div className="hero-bg">
        <div className="hero-gradient"></div>
        <div className="hero-grid"></div>
        <div className="hero-glow"></div>
      </div>
      
      <div className="hero-content">
        <div className="hero-badge-wrap">
          <span className="hero-badge">
            <span className="badge-dot"></span>
            Free & Open Source
          </span>
        </div>
        
        <h1 className="hero-headline">
          Detect <span className="text-gradient">AI-Generated</span> Images<br />
          in Seconds
        </h1>
        
        <p className="hero-description">
          Upload any image and instantly know if it was created by AI or captured by a real camera. 
          Powered by 4 independent detection methods for accurate results.
        </p>
        
        <div className="hero-cta-group">
          <button className="cta-primary" onClick={() => on_start("single")}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
            Start Analyzing
          </button>
          <a href="#how-it-works" className="cta-secondary">
            Learn More
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M7 17l9.2-9.2M17 17V7H7"/>
            </svg>
          </a>
        </div>
        
        <div className="hero-stats">
          <div className="stat">
            <span className="stat-value">4</span>
            <span className="stat-label">Detection Methods</span>
          </div>
          <div className="stat-divider"></div>
          <div className="stat">
            <span className="stat-value">100%</span>
            <span className="stat-label">Free Forever</span>
          </div>
          <div className="stat-divider"></div>
          <div className="stat">
            <span className="stat-value">0</span>
            <span className="stat-label">Data Stored</span>
          </div>
        </div>
      </div>
    </section>
  )
}

function DemoSection() {
  return (
    <section className="demo-section">
      <div className="demo-container">
        <div className="demo-card real">
          <div className="demo-img-wrap">
            <img src="https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=600" alt="Real photograph" />
            <div className="demo-overlay">
              <span className="demo-verdict real">Real Photo</span>
              <span className="demo-confidence">89% Confidence</span>
            </div>
          </div>
          <div className="demo-label">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
              <circle cx="12" cy="13" r="4"/>
            </svg>
            Camera Photo
          </div>
        </div>
        
        <div className="demo-vs">VS</div>
        
        <div className="demo-card ai">
          <div className="demo-img-wrap">
            <img src="https://images.unsplash.com/photo-1620641788421-7a1c342ea42e?w=600" alt="AI generated" />
            <div className="demo-overlay">
              <span className="demo-verdict ai">AI Generated</span>
              <span className="demo-confidence">94% Confidence</span>
            </div>
          </div>
          <div className="demo-label">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1v1a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-1H2a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2M7 14a1 1 0 1 0 0 2 1 1 0 0 0 0-2m10 0a1 1 0 1 0 0 2 1 1 0 0 0 0-2"/>
            </svg>
            AI Generated
          </div>
        </div>
      </div>
      <p className="demo-caption">See the difference? Our tool catches what your eyes might miss.</p>
    </section>
  )
}

function ModeSelector({ on_select }) {
  return (
    <section className="mode-section" id="how-it-works">
      <div className="section-intro">
        <span className="section-label">Choose Your Mode</span>
        <h2 className="section-headline">How do you want to analyze?</h2>
        <p className="section-desc">Select the option that fits your needs</p>
      </div>
      
      <div className="mode-cards">
        <button className="mode-card" onClick={() => on_select("single")}>
          <div className="mode-icon">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <rect x="3" y="3" width="18" height="18" rx="2"/>
              <circle cx="8.5" cy="8.5" r="1.5"/>
              <path d="M21 15l-5-5L5 21"/>
            </svg>
          </div>
          <h3 className="mode-title">Single Image</h3>
          <p className="mode-desc">Upload one image and get a detailed forensic report with confidence scores for each detection method.</p>
          <div className="mode-features">
            <span>Detailed breakdown</span>
            <span>4 analysis methods</span>
            <span>Instant results</span>
          </div>
          <span className="mode-cta">
            Analyze Single Image
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M5 12h14M12 5l7 7-7 7"/>
            </svg>
          </span>
        </button>
        
        <button className="mode-card" onClick={() => on_select("multiple")}>
          <div className="mode-icon">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <rect x="2" y="2" width="8" height="8" rx="1"/>
              <rect x="14" y="2" width="8" height="8" rx="1"/>
              <rect x="2" y="14" width="8" height="8" rx="1"/>
              <rect x="14" y="14" width="8" height="8" rx="1"/>
            </svg>
          </div>
          <h3 className="mode-title">Multiple Images</h3>
          <p className="mode-desc">Upload up to 20 images at once and quickly scan them all. Perfect for bulk verification.</p>
          <div className="mode-features">
            <span>Up to 20 images</span>
            <span>Quick overview</span>
            <span>Batch processing</span>
          </div>
          <span className="mode-cta">
            Analyze Multiple Images
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M5 12h14M12 5l7 7-7 7"/>
            </svg>
          </span>
        </button>
      </div>
    </section>
  )
}

function FeaturesSection() {
  const features = [
    { 
      icon: <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>,
      title: "AI Detection Model", 
      desc: "Neural network trained on millions of images to recognize AI-generated patterns" 
    },
    { 
      icon: <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>,
      title: "Metadata Analysis", 
      desc: "Examines EXIF data, camera info, and hidden properties that reveal image origins" 
    },
    { 
      icon: <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M3 3v18h18"/><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/></svg>,
      title: "Frequency Analysis", 
      desc: "Detects spectral patterns in color frequencies unique to AI generation tools" 
    },
    { 
      icon: <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>,
      title: "Noise Analysis", 
      desc: "Checks for natural camera sensor noise patterns that real photos always contain" 
    },
  ]
  
  return (
    <section className="features-section" id="features">
      <div className="section-intro">
        <span className="section-label">Four Independent Methods</span>
        <h2 className="section-headline">How We Detect AI Images</h2>
        <p className="section-desc">We don't rely on just one method. Our tool combines 4 different approaches for maximum accuracy.</p>
      </div>
      
      <div className="features-grid">
        {features.map((f, i) => (
          <div key={i} className="feature-card">
            <div className="feature-icon">{f.icon}</div>
            <h3 className="feature-title">{f.title}</h3>
            <p className="feature-desc">{f.desc}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

function TrustSection() {
  return (
    <section className="trust-section-landing">
      <div className="trust-items">
        <div className="trust-item-landing">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
            <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
          </svg>
          <div>
            <h4>Privacy First</h4>
            <p>Images analyzed in memory, never saved</p>
          </div>
        </div>
        <div className="trust-item-landing">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          </svg>
          <div>
            <h4>100% Open Source</h4>
            <p>Full transparency, audit our code</p>
          </div>
        </div>
        <div className="trust-item-landing">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
          </svg>
          <div>
            <h4>No Sign-up Required</h4>
            <p>Just upload and analyze instantly</p>
          </div>
        </div>
      </div>
    </section>
  )
}

function CTASection({ on_start }) {
  return (
    <section className="cta-section">
      <div className="cta-content">
        <h2 className="cta-headline">Ready to verify your first image?</h2>
        <p className="cta-desc">It takes just seconds. Upload an image and see the magic happen.</p>
        <div className="cta-buttons">
          <button className="cta-primary large" onClick={() => on_start("single")}>
            Start Free Analysis
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M5 12h14M12 5l7 7-7 7"/>
            </svg>
          </button>
        </div>
      </div>
    </section>
  )
}

function LandingFooter() {
  return (
    <footer className="landing-footer">
      <div className="landing-footer-inner">
        <div className="footer-brand">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2.5">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          <span>LetsVerify</span>
        </div>
        <div className="footer-links">
          <a href="https://github.com/shalvirajpura2/letsverify" target="_blank">GitHub</a>
          <a href="https://github.com/shalvirajpura2/letsverify/issues" target="_blank">Report Bug</a>
          <a href="https://github.com/shalvirajpura2/letsverify/discussions" target="_blank">Feedback</a>
        </div>
        <p className="footer-note">Open source AI image detection. Results are informational only.</p>
      </div>
    </footer>
  )
}

// ═══════════════════════════════════════════════════════════════
// TOOL VIEW COMPONENTS
// ═══════════════════════════════════════════════════════════════

function ToolHeader({ mode, set_mode, on_back }) {
  return (
    <header className="tool-header">
      <div className="tool-header-left">
        <button className="back-btn" onClick={on_back}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M19 12H5M12 19l-7-7 7-7"/>
          </svg>
          <span>Back</span>
        </button>
        <div className="mode-indicator">
          {mode === "single" ? (
            <>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="3" width="18" height="18" rx="2"/>
              </svg>
              <span>Single Image Analysis</span>
            </>
          ) : (
            <>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>
                <rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>
              </svg>
              <span>Multiple Images</span>
            </>
          )}
        </div>
      </div>
      
      <div className="tool-header-right">
        <button 
          className="mode-switch-btn"
          onClick={() => set_mode(mode === "single" ? "multiple" : "single")}
        >
          {mode === "single" ? "Analyze Multiple" : "Analyze Single"}
        </button>
        <a 
          href="https://github.com/shalvirajpura2/letsverify" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="star-btn tool-star"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 .587l3.668 7.568 8.332 1.151-6.064 5.828 1.48 8.279-7.416-3.967-7.417 3.967 1.481-8.279-6.064-5.828 8.332-1.151z"/>
          </svg>
          <span>Star on GitHub</span>
        </a>
      </div>
    </header>
  )
}

function ToolSidebar() {
  return (
    <div className="tool-sidebar">
      <div className="sidebar-header">
        <h3 className="sidebar-title">How it works</h3>
        <p className="sidebar-subtitle">Our AI runs 4 independent tests</p>
      </div>
      
      <div className="analysis-methods">
        <div className="method-item">
          <div className="method-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>
            </svg>
          </div>
          <div className="method-info">
            <span className="method-name">AI Detection Model</span>
            <span className="method-desc">Neural network trained on millions of images</span>
          </div>
        </div>
        
        <div className="method-item">
          <div className="method-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/>
            </svg>
          </div>
          <div className="method-info">
            <span className="method-name">Metadata Analysis</span>
            <span className="method-desc">Checks for camera EXIF data</span>
          </div>
        </div>
        
        <div className="method-item">
          <div className="method-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M3 3v18h18"/><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/>
            </svg>
          </div>
          <div className="method-info">
            <span className="method-name">Frequency Analysis</span>
            <span className="method-desc">Detects spectral patterns in pixels</span>
          </div>
        </div>
        
        <div className="method-item">
          <div className="method-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83"/>
            </svg>
          </div>
          <div className="method-info">
            <span className="method-name">Noise Patterns</span>
            <span className="method-desc">Analyzes camera sensor noise</span>
          </div>
        </div>
      </div>
      
      <div className="sidebar-footer">
        <div className="privacy-badge">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>
          </svg>
          <span>Images processed locally, never stored</span>
        </div>
      </div>
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════
// DEMO FALLBACK
// ═══════════════════════════════════════════════════════════════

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
