---
title: LetsVerify API
emoji: 🔍
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# LetsVerify - AI Image Forensics API

This is the backend API for LetsVerify, a multi-signal AI image detection tool.

## Features

- AI Classifier: HuggingFace transformer model for AI image detection
- Metadata Analysis: EXIF data examination
- Frequency Analysis: FFT spectral analysis for artifacts
- Noise Pattern Analysis: Sensor noise evaluation

## API Endpoints

- `GET /health` - Health check
- `POST /detect` - Analyze an image (multipart form upload)

## Usage

```bash
curl -X POST "https://YOUR-SPACE.hf.space/detect" \
  -F "file=@image.jpg"
```
