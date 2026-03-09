export default function Header({ mode, set_mode }) {
  return (
    <header className="header">
      <div className="header-left">
        <div className="logo">
          <span className="logo-mark">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
              <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
          </span>
          <span className="logo-text">LetsVerify</span>
        </div>
      </div>
      <div className="header-center">
        <nav className="header-nav">
          <button className={`nav-btn ${mode === "single" ? "active" : ""}`} onClick={() => set_mode("single")}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/></svg>
            Single
          </button>
          <button className={`nav-btn ${mode === "batch" ? "active" : ""}`} onClick={() => set_mode("batch")}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></svg>
            Batch
          </button>
        </nav>
      </div>
      <div className="header-right">
        <a 
          href="https://github.com/shalvirajpura2/letsverify" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="star-btn"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 .587l3.668 7.568 8.332 1.151-6.064 5.828 1.48 8.279-7.416-3.967-7.417 3.967 1.481-8.279-6.064-5.828 8.332-1.151z"/>
          </svg>
          Star on GitHub
        </a>
      </div>
    </header>
  )
}
