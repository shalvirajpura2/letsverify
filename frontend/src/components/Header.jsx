export default function Header({ mode, set_mode }) {
  return (
    <header className="header">
      <div className="header-left">
        <div className="logo">
          <span className="logo-mark">L</span>
          <span className="logo-text">letsverify</span>
        </div>
        <div className="logo-tag">image forensics</div>
      </div>
      <nav className="header-nav">
        <button className={`nav-btn ${mode === "single" ? "active" : ""}`} onClick={() => set_mode("single")}>single</button>
        <button className={`nav-btn ${mode === "batch" ? "active" : ""}`} onClick={() => set_mode("batch")}>batch</button>
      </nav>
    </header>
  )
}
