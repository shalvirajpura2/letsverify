import { useCallback, useState, useRef } from "react"

export default function UploadZone({ on_file, loading, preview, on_reset, staged, on_analyze, stopped }) {
  const [drag, set_drag] = useState(false)
  const input_ref = useRef(null)

  const handle_drop = useCallback((e) => {
    e.preventDefault()
    set_drag(false)
    const file = e.dataTransfer.files[0]
    if (file && file.type.startsWith("image/")) on_file(file)
  }, [on_file])

  const handle_change = (e) => {
    const file = e.target.files[0]
    if (file) on_file(file)
  }

  const handle_keydown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault()
      input_ref.current?.click()
    }
  }

  // Show preview with Analyze button when file is staged
  if (preview) return (
    <div className="upload-zone has-preview">
      <div className="preview-container">
        <img src={preview} alt="Image being analyzed" className="preview-img" />
        <div className="preview-overlay">
          <span className="preview-label">
            {loading ? "Analyzing..." : stopped ? "Analysis Stopped" : staged ? "Ready to Analyze" : "Uploaded Image"}
          </span>
        </div>
      </div>
      {/* Action buttons - show when staged (not analyzing) or stopped */}
      {(staged || stopped) && (
        <div className="upload-actions">
          {staged && (
            <button className="analyze-btn" onClick={on_analyze}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="11" cy="11" r="8"/>
                <path d="M21 21l-4.35-4.35"/>
              </svg>
              Analyze Image
            </button>
          )}
          {stopped && (
            <button className="analyze-btn" onClick={on_analyze}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4"/>
              </svg>
              Retry Analysis
            </button>
          )}
          <button className="reset-btn" onClick={on_reset}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M18 6L6 18M6 6l12 12"/>
            </svg>
            Try Another
          </button>
        </div>
      )}
    </div>
  )

  return (
    <div
      className={`upload-zone ${drag ? "drag-over" : ""} ${loading ? "loading" : ""}`}
      onDragOver={(e) => { e.preventDefault(); set_drag(true) }}
      onDragLeave={() => set_drag(false)}
      onDrop={handle_drop}
      onClick={() => input_ref.current?.click()}
      onKeyDown={handle_keydown}
      tabIndex={loading ? -1 : 0}
      role="button"
      aria-label="Upload image for AI detection analysis"
    >
      <input 
        ref={input_ref}
        type="file" 
        accept="image/*" 
        onChange={handle_change} 
        style={{ display: "none" }} 
        aria-hidden="true"
      />
      {loading ? (
        <div className="upload-loading">
          <div className="scan-line" />
          <p className="upload-hint">Analyzing your image...</p>
        </div>
      ) : (
        <div className="upload-content">
          <div className="upload-icon-wrap">
            <div className="upload-icon-bg"></div>
            <div className="upload-icon">
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
          </div>
          <div className="upload-text">
            <p className="upload-main">Drop image here or <span className="upload-link">browse</span></p>
            <p className="upload-formats">JPG, PNG, WebP, GIF up to 10MB</p>
          </div>
        </div>
      )}
    </div>
  )
}
