# Kinetix

Kinetix is an autonomous data-analysis workspace that accepts tabular datasets and turns them into a cleaned report, diagnostic charts, an analysis plan, and a downloadable Jupyter notebook. It combines a React frontend with a FastAPI backend and falls back to a local pandas-based engine when Gemini is unavailable or returns an error.

## Features

- Upload CSV, Excel (`.xlsx`/`.xls`), or JSON files up to 50 MB
- Automatic column normalization, type inference, missing-value cleanup, and data hygiene scoring
- Isolation Forest anomaly detection and up to five diagnostic charts
- Multi-stage analysis with planning, code execution, critique, report generation, and repair
- Gemini-powered analysis with an automatic local fallback engine
- Follow-up questions through **Ask Kinetix**
- Session history with saved reports, charts, and chat
- Password, email OTP, and optional Google Sign-In authentication
- Export cleaned CSV, Jupyter notebook, or a print-ready PDF report

## Tech stack

- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts
- **Backend:** Python, FastAPI, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **AI:** Google Gemini REST API
- **Storage:** Local session files under the system temp directory by default

## Project structure

```text
Kinetix/
├── backend/
│   ├── main.py                 # FastAPI application and API routes
│   ├── autonomous_analyst.py  # Gemini agents and local fallback engine
│   ├── file_agent.py           # Dataset loading, cleaning, profiling, and charts
│   ├── notebook_builder.py     # Jupyter notebook export
│   ├── env.example             # Backend environment variable template
│   └── data/customer.csv       # Example dataset
└── frontend/
    ├── src/App.tsx             # Main React application
    └── package.json            # Frontend scripts and dependencies
```

## Prerequisites

- Node.js 20 or newer
- npm
- Python 3.10 or newer

## Quick start

### 1. Start the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn python-dotenv pandas numpy requests matplotlib seaborn scikit-learn openpyxl xlrd
```

Create the backend environment file:

```bash
cp env.example .env
```

Start the API:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API health endpoint is available at `http://localhost:8000/api/health`.

### 2. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

The frontend uses `http://localhost:8000` by default. To use another API URL, create `frontend/.env`:

```dotenv
VITE_API_URL=http://localhost:8000
VITE_GOOGLE_CLIENT_ID=your-google-oauth-web-client-id
```

## Configuration

Backend settings can be placed in `backend/.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Enables Gemini-powered analysis |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model used for analysis |
| `GOOGLE_CLIENT_ID` | unset | Verifies Google Sign-In token audience |
| `KINETIX_CORS_ORIGINS` | Vite localhost URLs | Comma-separated allowed browser origins |
| `KINETIX_DATA_DIR` | system temp directory | Parent directory for session storage |
| `KINETIX_SESSION_TTL_HOURS` | `24` | Session lifetime |
| `KINETIX_MAX_UPLOAD_MB` | `50` | Maximum upload size |
| `KINETIX_OTP_SECRET` | unset | Pepper used while hashing password-reset OTPs |
| `KINETIX_LOG_OTP` | `1` | Print OTPs to the API console for local testing |

Without `GEMINI_API_KEY`, Kinetix uses the deterministic local analysis engine.

## Email delivery

Password-reset OTP email is optional. Configure an SMTP provider in `backend/.env`:

```dotenv
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USER=your.address@gmail.com
SMTP_PASSWORD=your-app-password
SMTP_FROM=Kinetix <your.address@gmail.com>
```

Test the configuration:

```bash
python main.py test-email you@example.com
```

For Gmail, use a Google App Password rather than the account password.

## Google Sign-In

Create a Google OAuth 2.0 Web Client ID and set the same client ID in both environments:

```dotenv
# backend/.env
GOOGLE_CLIENT_ID=your-google-o-client-id
```

```dotenv
# frontend/.env
VITE_GOOGLE_CLIENT_ID=your-google-o-client-id
```

Google Sign-In is optional. Password and OTP authentication remain available without it.

## Available commands

### Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
python main.py test-email you@example.com
```

### Frontend

```bash
cd frontend
npm run dev
npm run build
npm run lint
npm run preview
```

## API overview

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status and integration configuration |
| `POST` | `/api/auth/google` | Verify a Google Identity Services token |
| `POST` | `/api/auth/otp/request` | Send a password-reset OTP |
| `POST` | `/api/auth/otp/verify` | Verify an OTP and reset a password |
| `POST` | `/api/upload` | Upload a dataset and create a session |
| `GET` | `/api/sessions` | List sessions |
| `GET` | `/api/sessions/{id}` | Restore a session |
| `DELETE` | `/api/sessions/{id}` | Delete a session |
| `POST` | `/api/sessions/{id}/analyze` | Run streamed analysis |
| `POST` | `/api/sessions/{id}/chat` | Ask a follow-up question |
| `GET` | `/api/sessions/{id}/export/notebook` | Download a Jupyter notebook |
| `GET` | `/api/sessions/{id}/export/cleaned` | Download the cleaned CSV |

Interactive API documentation is available at `http://localhost:8000/docs`.
