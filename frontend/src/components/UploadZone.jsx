import { useCallback, useState, useRef } from "react"

export default function UploadZone({ on_file, loading, preview, on_reset }) {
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

  if (preview) return (
    <div className="upload-zone has-preview">
      <img src={preview} alt="Image being analyzed" className="preview-img" />
      <button className="reset-btn" onClick={on_reset} aria-label="Analyze another image">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
          <path d="M3 3v5h5"/>
        </svg>
        Analyze another
      </button>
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
          <div className="upload-icon">
            <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
          </div>
          <p className="upload-main">Drop your image here</p>
          <p className="upload-sub">or click to browse your files</p>
          <p className="upload-hint">Supports JPG, PNG, WebP, GIF</p>
        </div>
      )}
    </div>
  )
}
