# PaintInsp AI — Industrial Paint Surface Defect Inspection System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![VLM](https://img.shields.io/badge/Gemini_3_Flash-VLM-orange.svg)](https://deepmind.google/technologies/gemini/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **AI-powered real-time paint surface quality inspection for automotive, aerospace, and high-end industrial manufacturing leveraging Gemini 3 Flash Visual Language Model (VLM).**

---

## High-Level Overview

PaintInsp AI is an automated, real-time paint defect detection and quality grading platform. Instead of relying on traditional object-detection pipelines that require massive local hardware, manual annotation, and model retrainings, PaintInsp AI utilizes the state-of-the-art **Gemini 3 Flash VLM** to perform zero-shot visual defect localization, classification, and severity analysis.

Combined with an OpenCV-based image preprocessing pipeline, camera-calibrated physical measurement engine, and a YAML-driven rule compiler, PaintInsp AI converts raw pixels into actionable manufacturing quality control decisions.

```
       [ Painted Part / Camera Capture ]
                       │
                       ▼
         [ Preprocessing (OpenCV) ]
    (CLAHE, Sharpening, Denoise Enhancement)
                       │
                       ▼ (Base64 JPEG Payload)
        [ Gemini 3 Flash VLM API ]
     (Zero-Shot Visual Inspection & JSON Schema)
                       │
                       ▼ (Structured JSON Predictions)
    [ Physical Measurement & Calibration ]
  (Converts Bounding Boxes to Millimeters & mm²)
                       │
                       ▼
       [ Decision Engine (rules.yaml) ]
       (PASS/FAIL & Quality Grading A-D)
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
     [ Local DB Sync ]   [ Live Dashboard UI ]
    (SQLAlchemy + ORM)   (Dark Glassmorphism SPA)
```

---

## Features

| Capability | Details |
|---|---|
| 🔍 **27 Defect Classes** | Zero-shot detection of scratches, blisters, runs, peeling, corrosion, pinholes, orange peel, and more. |
| 🤖 **Gemini 3 Flash VLM** | Real-time visual language model inference with native JSON schema responses. |
| 📐 **Physical Measurement** | Calibrated physical analysis calculating area ($mm^2$), length ($mm$), and width ($mm$) of defects. |
| ⚖️ **PASS/FAIL Decision** | Dynamic quality control evaluation using a YAML rule compiler (`rules.yaml`) with grades A to D. |
| 📊 **Web Dashboard** | Premium, real-time dark glassmorphism single-page app displaying real-time live inspections, historical trends, and quality metrics. |
| 🌐 **REST & WebSocket API** | FastAPI backend with low-latency endpoints and WebSockets for live video/camera inspection feeds. |
| 🐳 **Docker Orchestrated** | Production-ready stack with multi-stage Dockerfiles, Nginx reverse proxy, and PostgreSQL database. |

---

## The 6-Stage Core Inspection Pipeline

When an image is submitted for inspection (either uploaded via the dashboard or streamed from a high-resolution production camera), it travels through the following sequence:

### 1. Preprocessing (OpenCV)
To maximize the visibility of microscopic defects on reflective paint surfaces, the raw image is processed to enhance contrast and remove background noise:
* **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Evens out uneven ambient lighting.
* **Gaussian Denoising**: Smooths camera sensor noise.
* **Laplacian Sharpening**: Enhances edge definition around scratches and cracks.

### 2. Gemini 3 Flash VLM Inference
The preprocessed image is encoded into Base64 and sent to the Gemini API with a carefully structured prompt requesting the coordinates of paint defects. The VLM returns a validated JSON response containing:
* Bounding boxes normalized as percentages `[ymin, xmin, ymax, xmax]`
* Defect classes (e.g., `scratch`, `blister`, `orange_peel`)
* Model confidence scores
* Severity scores (0.0 to 5.0)
* Estimated repair cost (INR)

### 3. Metric Calibration & Physical Measurement
The normalized percentage coordinates from the VLM are converted into pixel boundaries. Using the camera's calibration scale ($pixels\_per\_mm$), the system calculates:
$$Length\ (mm) = \frac{\Delta Pixel\ Length}{Scale}$$
$$Area\ (mm^2) = \frac{\Delta Pixel\ Area}{Scale^2}$$

### 4. Decision Engine Evaluation (`rules.yaml`)
The metrics are compiled and evaluated against quality thresholds configured in `configs/rules.yaml`. The engine evaluates:
* Total defect count limits (e.g., maximum 3 scratches)
* Maximum allowable combined defect area
* Instant-fail classes (e.g., any presence of `corrosion` or `delamination` triggers an automatic `FAIL`)
* Severity limitations

### 5. Grading and Repair Cost Estimation
The panel is graded into a quality category:
* **Grade A**: Flawless coating, zero major defects.
* **Grade B**: Minor cosmetic defects within acceptable limits; PASS.
* **Grade C**: Significant defects requiring rework; conditional PASS.
* **Grade D**: Major failure; FAIL.
The system aggregates the estimated repair cost for rework planning.

### 6. Image Annotation & Database Logging
The backend overlay draws color-coded bounding boxes and defect labels on the image. The results (including the annotated image and full metrics metadata) are returned to the client and written asynchronously to the SQLite/PostgreSQL database for historical analytics.

---

## Quick Start

### 1. Setup Environment
Clone the repository, create a virtual environment, and install dependencies:

```powershell
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install package in editable mode
pip install -e .
pip install -r requirements.txt
```

### 2. Set your Gemini API Key
Provide your Gemini API key as an environment variable or input it directly through the settings panel in the Web Dashboard:

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key-here"
```

### 3. Start the Platform
Launch the FastAPI server and SPA dashboard:

```powershell
paint-api --host 0.0.0.0 --port 8000
```

* **Web Dashboard**: Open [http://localhost:8000/dashboard](http://localhost:8000/dashboard) to view the inspection interface.
* **API Documentation**: Open [http://localhost:8000/docs](http://localhost:8000/docs) to view interactive Swagger docs.

---

## CLI Reference

### Inspect a single image
Run inspection on an image using the CLI utility:
```powershell
paint-inspect --image path/to/panel.jpg --output results/ --format json
```

### Inspect a directory of images
Batch process a folder of paint surface captures:
```powershell
paint-inspect --folder path/to/panels/ --output results/
```

---

## Project Structure

```
paintInsp/
├── src/paintinsp/
│   ├── api/               # FastAPI routing and app setup
│   ├── inference/         # Pipeline orchestration and Gemini VLM client
│   ├── measurement/       # Physical metrics conversion modules
│   ├── decision/          # rules.yaml compiler and grading engine
│   ├── database/          # SQLAlchemy async ORM models & logs
│   ├── preprocessing/     # OpenCV filtering (CLAHE, denoise, sharpen)
│   ├── config/            # System configuration loader
│   ├── reports/           # Image annotation and JSON report exporters
│   └── cli/               # Command-line entry points
├── dashboard/             # Front-end SPA (HTML, CSS, JS)
├── configs/
│   ├── default.yaml       # Global system parameters
│   └── rules.yaml         # PASS/FAIL quality rules thresholds
├── tests/                 # Unit and integration test suites
├── Dockerfile             # Multi-stage Docker deployment setup
├── docker-compose.yml     # Multi-container orchestrator (API + PG + Nginx)
├── pyproject.toml         # Packaging config
└── requirements.txt       # Python dependencies
```

---

## Configuration

* **`configs/default.yaml`**: Configures the preprocessing toggles, camera scale (pixels/mm), database connection string, and fallback options.
* **`configs/rules.yaml`**: Allows quality assurance managers to modify thresholds (allowable scratches, auto-fail conditions) without changing a line of source code.

---

## Running Tests

Verify the codebase functionality using `pytest`:

```powershell
pytest tests/ -v --cov=src/paintinsp
```

---

