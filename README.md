# LetsVerify — AI Image Forensics

Detect whether any image is real or AI-generated using a multi-signal forensic pipeline with 7-class confidence scoring.

## What It Does

Upload an image → runs 4 parallel detectors → returns a calibrated verdict across 7 confidence levels with plain-english explanation.

**Detectors:**
- `ai_model` — HuggingFace transformer-based AI classifier (primary signal, 55% weight)
- `metadata` — EXIF analysis for camera data (make, model, GPS, exposure). AI images typically lack this.
- `frequency` — FFT analysis to detect diffusion model artifacts in frequency space
- `noise` — Sensor noise distribution analysis. Real cameras have characteristic noise; AI images are too smooth.

**7-Class Verdict System:**
- AI Generated (>85%)
- Likely AI Generated (>70%)
- Possibly AI Generated (>57%)
- Uncertain (43-57%)
- Possibly Real Photograph (>30%)
- Likely Real Photograph (>15%)
- Real Photograph (≤15%)

## Project Structure

```
letsverify/
├── backend/
│   ├── api/main.py               — FastAPI app with /detect endpoint
│   ├── detectors/
│   │   ├── ai_detector.py        — HuggingFace AI classifier
│   │   ├── metadata_detector.py  — EXIF analysis
│   │   ├── frequency_detector.py — FFT artifact detection
│   │   └── noise_detector.py     — Sensor noise analysis
│   ├── pipeline/
│   │   └── inference_pipeline.py — Async parallel runner + adaptive weighting
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.css
│   │   ├── main.jsx
│   │   └── components/
│   │       ├── Header.jsx
│   │       ├── UploadZone.jsx
│   │       ├── ResultPanel.jsx
│   │       └── BatchPanel.jsx
│   ├── Dockerfile
│   ├── package.json
│   ├── vite.config.js
│   └── .env.example
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Quick Start

### Using Docker (Recommended)

```bash
docker-compose up --build
```

Open `http://localhost:5173`

### Manual Setup

**Backend:**
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`

## API

```
POST /detect  — Analyze single image
GET  /health  — Health check
```

**Request:** `multipart/form-data` with `file` field

**Response:**
```json
{
  "result": "AI Generated",
  "result_class": "ai_generated",
  "confidence": 0.87,
  "confidence_pct": 87.0,
  "model_available": true,
  "consensus_conflict": false,
  "signals": {
    "ai_model":  { "score": 0.92, "signal": "model strongly indicates AI generation" },
    "metadata":  { "score": 0.72, "signal": "no camera metadata" },
    "frequency": { "score": 0.74, "signal": "frequency spectrum suggests AI generation" },
    "noise":     { "score": 0.68, "signal": "noise pattern suggests AI generation" }
  },
  "verdict": ["trained AI detector strongly indicates synthetic origin", "no camera EXIF metadata"],
  "filename": "image.jpg"
}
```

## Deployment

### Frontend (Vercel)

1. Connect your GitHub repo to Vercel
2. Set build settings:
   - Framework: Vite
   - Build command: `npm run build`
   - Output directory: `dist`
   - Root directory: `frontend`
3. Add environment variable: `VITE_API_URL=https://your-backend-url.com`

### Backend (Railway / Render / Fly.io)

**Railway:**
1. Connect your GitHub repo
2. Set root directory: `backend`
3. Railway will auto-detect the Dockerfile
4. Set environment variables from `.env.example`

**Render:**
1. Create new Web Service
2. Set root directory: `backend`
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

**Fly.io:**
```bash
cd backend
fly launch
fly deploy
```

### Environment Variables

**Backend (`backend/.env`):**
```
PORT=8000
HOST=0.0.0.0
MAX_FILE_SIZE=10485760
CORS_ORIGINS=https://your-frontend-domain.com
```

**Frontend (`frontend/.env`):**
```
VITE_API_URL=https://your-backend-url.com
```

## Tech Stack

- **Backend:** FastAPI, PyTorch, Transformers, Pillow, NumPy, SciPy
- **Frontend:** React 18, Vite
- **Deployment:** Docker, nginx

## Expected Accuracy

- With AI classifier available: ~85-92% on common AI generators
- Best on: Stable Diffusion, Midjourney, DALL-E, Flux
- Weaker on: heavily edited real photos, very old AI models, screenshots

## License

MIT
