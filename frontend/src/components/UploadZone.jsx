import { useCallback, useState } from "react"

export default function UploadZone({ on_file, loading, preview, on_reset }) {
  const [drag, set_drag] = useState(false)
  const input_ref = { current: null }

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

  if (preview) return (
    <div className="upload-zone has-preview">
      <img src={preview} alt="preview" className="preview-img" />
      <button className="reset-btn" onClick={on_reset}>
        <span>↩</span> analyze another
      </button>
    </div>
  )

  return (
    <div
      className={`upload-zone ${drag ? "drag-over" : ""} ${loading ? "loading" : ""}`}
      onDragOver={(e) => { e.preventDefault(); set_drag(true) }}
      onDragLeave={() => set_drag(false)}
      onDrop={handle_drop}
      onClick={() => document.getElementById("file-input").click()}
    >
      <input id="file-input" type="file" accept="image/*" onChange={handle_change} style={{ display: "none" }} />
      {loading ? (
        <div className="upload-loading">
          <div className="scan-line" />
          <p className="upload-hint">scanning image...</p>
        </div>
      ) : (
        <div className="upload-content">
          <div className="upload-icon">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="17 8 12 3 7 8" /><line x1="12" y1="3" x2="12" y2="15" />
            </svg>
          </div>
          <p className="upload-main">drop image here</p>
          <p className="upload-hint">or click to browse · jpg, png, webp, gif</p>
        </div>
      )}
    </div>
  )
}
