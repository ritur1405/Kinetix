"""
main.py - Kinetix FastAPI service.

Run from the backend directory:
    uvicorn main:app --reload --port 8000

Environment
    GEMINI_API_KEY            optional; without it every request uses the local engine
    GEMINI_MODEL              default gemini-3.5-flash-lite
    GOOGLE_CLIENT_ID          optional; enables server-side audience check for Google Sign-In tokens
    KINETIX_DATA_DIR          where session files live (default: system temp dir)
    KINETIX_CORS_ORIGINS      comma separated (default: Vite dev server)
    KINETIX_SESSION_TTL_HOURS default 24
    KINETIX_MAX_UPLOAD_MB     default 50
    KINETIX_LOG_OTP           default 1: print password-reset OTPs to this console (local testing)
    SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASSWORD / SMTP_FROM / SMTP_SECURITY   real email delivery of OTPs
                              (SMTP_SECURITY = starttls | ssl | none; default starttls, or ssl on port 465)
    Test email setup:         python main.py test-email you@example.com
    KINETIX_OTP_SECRET        optional pepper for OTP hashing

Routes
    GET    /api/health
    POST   /api/auth/google                   verify Google Identity Services ID token
    POST   /api/auth/otp/request              email -> sends a 6-digit code (never returned to the browser)
    POST   /api/auth/otp/verify               email + code
    POST   /api/upload                        multipart file          -> session
    GET    /api/sessions                      history for the user
    GET    /api/sessions/{id}                 full state (click-to-restore)
    DELETE /api/sessions/{id}
    POST   /api/sessions/{id}/analyze         Server-Sent Events stream
    GET    /api/sessions/{id}/charts/{file}   PNG (session id acts as an unguessable capability)
    POST   /api/sessions/{id}/chat            Q&A
    GET    /api/sessions/{id}/export/notebook .ipynb download
    GET    /api/sessions/{id}/export/cleaned  cleaned .csv download
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import shutil
import smtplib
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd
import requests
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

try:  # optional: lets you keep SMTP / API keys in backend/.env instead of exporting them
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass

import autonomous_analyst as analyst
import file_agent
import notebook_builder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("kinetix.api")


def _env(primary: str, legacy: str, default: str) -> str:
    return os.getenv(primary) or os.getenv(legacy) or default


DATA_ROOT = Path(_env("KINETIX_DATA_DIR", "VORTEX_DATA_DIR", tempfile.gettempdir())) / "kinetix_sessions"
TTL_SECONDS = float(_env("KINETIX_SESSION_TTL_HOURS", "VORTEX_SESSION_TTL_HOURS", "24")) * 3600
MAX_UPLOAD_BYTES = int(float(_env("KINETIX_MAX_UPLOAD_MB", "VORTEX_MAX_UPLOAD_MB", "50")) * 1_048_576)
MAX_CACHED_DATAFRAMES = 8
MAX_CHAT_MESSAGES = 60
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_CHART_RE = re.compile(r"^chart_\d+_[a-z_]+\.png$")
_USER_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


# =========================================================================== sessions
class Session:
    """Metadata lives in meta.json; the cleaned DataFrame lives in df.pkl (loaded lazily)."""

    FIELDS = ("owner", "filename", "created_at", "updated_at", "profile", "cleaning_notes", "charts",
              "chart_warnings", "goal", "plan", "code", "critic", "report", "engine", "fallback_reason", "chat")

    def __init__(self, sid: str, **data: Any):
        self.id = sid
        self.owner = ""
        self.filename = ""
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.profile: Dict[str, Any] = {}
        self.cleaning_notes: List[str] = []
        self.charts: List[Dict[str, Any]] = []
        self.chart_warnings: List[Dict[str, str]] = []
        self.goal = ""
        self.plan: List[Dict[str, str]] = []
        self.code = ""
        self.critic: Optional[Dict[str, Any]] = None
        self.report = ""
        self.engine = ""
        self.fallback_reason = ""
        self.chat: List[Dict[str, Any]] = []
        self.run_lock = threading.Lock()
        for key in self.FIELDS:
            if key in data:
                setattr(self, key, data[key])

    def meta(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.FIELDS}


class SessionStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._mem: Dict[str, Session] = {}
        self._frames: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
        self._lock = threading.RLock()

    def dir(self, sid: str) -> Path:
        return self.root / sid

    def chart_dir(self, sid: str) -> Path:
        return self.dir(sid) / "charts"

    def create(self, owner: str, filename: str, df: pd.DataFrame, profile: Dict[str, Any], notes: List[str]) -> Session:
        sid = uuid.uuid4().hex
        self.dir(sid).mkdir(parents=True, exist_ok=True)
        df.to_pickle(self.dir(sid) / "df.pkl")
        session = Session(sid, owner=owner, filename=filename, profile=profile, cleaning_notes=notes)
        with self._lock:
            self._mem[sid] = session
            self._frames[sid] = df
            self._trim_frames()
        self.save(session)
        return session

    def save(self, session: Session) -> None:
        session.updated_at = time.time()
        path = self.dir(session.id) / "meta.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(session.meta(), default=str), encoding="utf-8")
        tmp.replace(path)

    def get(self, sid: str, owner: Optional[str]) -> Session:
        if not _ID_RE.match(sid):
            raise HTTPException(404, "Session not found.")
        with self._lock:
            session = self._mem.get(sid)
            if session is None:
                meta_path = self.dir(sid) / "meta.json"
                if not meta_path.exists():
                    raise HTTPException(404, "Session not found or expired.")
                try:
                    session = Session(sid, **json.loads(meta_path.read_text(encoding="utf-8")))
                except (OSError, ValueError) as exc:
                    logger.error("Corrupt session %s: %s", sid, exc)
                    raise HTTPException(500, "Session data is corrupted.") from exc
                self._mem[sid] = session
        if owner is not None and session.owner != owner:
            raise HTTPException(404, "Session not found.")
        return session

    def frame(self, session: Session) -> pd.DataFrame:
        with self._lock:
            if session.id in self._frames:
                self._frames.move_to_end(session.id)
                return self._frames[session.id]
        path = self.dir(session.id) / "df.pkl"
        if not path.exists():
            raise HTTPException(410, "The dataset for this session has expired. Please upload it again.")
        df = pd.read_pickle(path)
        with self._lock:
            self._frames[session.id] = df
            self._trim_frames()
        return df

    def _trim_frames(self) -> None:
        while len(self._frames) > MAX_CACHED_DATAFRAMES:
            self._frames.popitem(last=False)

    def list_for(self, owner: str) -> List[Session]:
        sessions: List[Session] = []
        for path in self.root.iterdir():
            if path.is_dir() and _ID_RE.match(path.name):
                try:
                    s = self.get(path.name, None)
                except HTTPException:
                    continue
                if s.owner == owner:
                    sessions.append(s)
        return sorted(sessions, key=lambda s: s.created_at, reverse=True)

    def delete(self, sid: str) -> None:
        with self._lock:
            self._mem.pop(sid, None)
            self._frames.pop(sid, None)
        shutil.rmtree(self.dir(sid), ignore_errors=True)

    def purge_expired(self) -> None:
        cutoff = time.time() - TTL_SECONDS
        for path in self.root.iterdir():
            try:
                if path.is_dir() and path.stat().st_mtime < cutoff:
                    self.delete(path.name)
            except OSError:
                continue


store = SessionStore(DATA_ROOT)


def chart_public(sid: str, chart: Dict[str, Any]) -> Dict[str, Any]:
    return {**chart, "url": f"/api/sessions/{sid}/charts/{chart['filename']}"}


def session_public(s: Session, full: bool = False) -> Dict[str, Any]:
    shape = s.profile.get("shape", {})
    data: Dict[str, Any] = {
        "id": s.id,
        "filename": s.filename,
        "created_at": s.created_at,
        "rows": shape.get("rows", 0),
        "columns": shape.get("columns", 0),
        "hygiene_score": s.profile.get("hygiene", {}).get("score"),
        "has_report": bool(s.report),
        "goal": s.goal,
    }
    if full:
        data.update(
            profile=s.profile,
            cleaning_notes=s.cleaning_notes,
            charts=[chart_public(s.id, c) for c in s.charts],
            chart_warnings=s.chart_warnings,
            report=s.report,
            engine=s.engine,
            plan=s.plan,
            critic=s.critic,
            chat=s.chat,
            fallback_reason=s.fallback_reason,
        )
    return data


def require_user(x_user_id: Optional[str]) -> str:
    user = (x_user_id or "").strip().lower()
    if not _USER_RE.match(user) or len(user) > 254:
        raise HTTPException(401, "Missing or invalid X-User-Id header.")
    return user


# =========================================================================== app
@asynccontextmanager
async def lifespan(_: FastAPI):
    store.purge_expired()
    logger.info("Kinetix API ready. LLM configured: %s. Data dir: %s", analyst.llm_configured(), DATA_ROOT)
    yield


app = FastAPI(title="Kinetix Autonomous Data Analyst", version="2.1.0", lifespan=lifespan)
_cors_raw = _env("KINETIX_CORS_ORIGINS", "VORTEX_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_raw.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "brand": "Kinetix",
        "llm_configured": analyst.llm_configured(),
        "email_configured": smtp_configured(),
        "google_oauth_configured": bool(os.getenv("GOOGLE_CLIENT_ID", "").strip()),
    }


# --------------------------------------------------------------------------- Google Sign-In verification
class GoogleAuthRequest(BaseModel):
    credential: str = Field(min_length=20, max_length=8192)


@app.post("/api/auth/google")
def google_auth(body: GoogleAuthRequest) -> Dict[str, Any]:
    """Verify a Google Identity Services ID token with Google's tokeninfo endpoint."""
    try:
        resp = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": body.credential},
            timeout=10,
        )
    except requests.RequestException as exc:
        raise HTTPException(503, f"Could not reach Google to verify token ({type(exc).__name__}).") from exc

    if resp.status_code != 200:
        raise HTTPException(401, "Google sign-in token is invalid or expired.")

    info = resp.json()
    expected_aud = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    if expected_aud and info.get("aud") != expected_aud:
        raise HTTPException(401, "Google token audience does not match GOOGLE_CLIENT_ID.")

    email = str(info.get("email") or "").strip().lower()
    verified = str(info.get("email_verified") or "").lower() == "true" or info.get("email_verified") is True
    if not _USER_RE.match(email) or not verified:
        raise HTTPException(401, "Google account email is missing or unverified.")

    name = str(info.get("name") or email.split("@")[0]).strip()
    return {
        "verified": True,
        "user": {
            "name": name,
            "email": email,
            "picture": info.get("picture", ""),
            "provider": "google",
        },
    }


# --------------------------------------------------------------------------- password-reset OTP
OTP_TTL_SECONDS = 300
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_SECONDS = 30
OTP_PEPPER = _env("KINETIX_OTP_SECRET", "VORTEX_OTP_SECRET", "kinetix-dev-pepper")
_otps: Dict[str, Dict[str, Any]] = {}
_otp_lock = threading.Lock()


class OtpRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class OtpVerify(OtpRequest):
    code: str = Field(min_length=6, max_length=6)


def _otp_digest(email: str, code: str) -> str:
    return hashlib.sha256(f"{email}:{code}:{OTP_PEPPER}".encode()).hexdigest()


def smtp_configured() -> bool:
    return bool(os.getenv("SMTP_HOST", "").strip())


def _send_smtp(to_email: str, subject: str, body: str) -> None:
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").replace(" ", "")
    security = os.getenv("SMTP_SECURITY", "ssl" if port == 465 else "starttls").lower()

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.getenv("SMTP_FROM", "").strip() or user or "no-reply@kinetix.local"
    msg["To"] = to_email
    msg.set_content(body)

    smtp: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=15) if security == "ssl" else smtplib.SMTP(host, port, timeout=15)
    with smtp:
        smtp.ehlo()
        if security == "starttls":
            smtp.starttls()
            smtp.ehlo()
        if user:
            smtp.login(user, password)
        smtp.send_message(msg)


def _deliver_otp(email: str, code: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {"delivered": False, "logged": False, "detail": ""}
    if not smtp_configured():
        result["detail"] = "Email is not set up on the server (SMTP_HOST is missing)."
    else:
        try:
            _send_smtp(email, "Your Kinetix verification code",
                       f"Your Kinetix verification code is {code}.\n\nIt expires in {OTP_TTL_SECONDS // 60} minutes. "
                       "If you did not request it, you can ignore this email.")
            result["delivered"] = True
        except smtplib.SMTPAuthenticationError:
            result["detail"] = "The mail server rejected the login. Check SMTP_USER and SMTP_PASSWORD (Gmail needs an App Password)."
        except smtplib.SMTPRecipientsRefused:
            result["detail"] = "The mail server refused the recipient address."
        except (smtplib.SMTPException, OSError, ValueError) as exc:
            result["detail"] = f"Could not reach the mail server ({type(exc).__name__}). Check SMTP_HOST, SMTP_PORT and SMTP_SECURITY."
    if not result["delivered"]:
        logger.error("OTP email to %s was NOT delivered: %s", email, result["detail"])
    if _env("KINETIX_LOG_OTP", "VORTEX_LOG_OTP", "1") != "0":
        logger.warning("[LOCAL TESTING] Password-reset OTP for %s is %s (valid %d min)", email, code, OTP_TTL_SECONDS // 60)
        result["logged"] = True
    return result


@app.post("/api/auth/otp/request")
def otp_request(body: OtpRequest) -> Dict[str, Any]:
    email = body.email.strip().lower()
    if not _USER_RE.match(email):
        raise HTTPException(422, "Enter a valid email address.")
    now = time.time()
    with _otp_lock:
        for key in [k for k, v in _otps.items() if v["expires"] < now]:
            _otps.pop(key, None)
        existing = _otps.get(email)
        if existing and now - existing["sent_at"] < OTP_RESEND_SECONDS:
            raise HTTPException(429, "Please wait a few seconds before requesting another code.")
        code = f"{secrets.randbelow(1_000_000):06d}"
        _otps[email] = {"digest": _otp_digest(email, code), "expires": now + OTP_TTL_SECONDS, "attempts": 0, "sent_at": now}
    outcome = _deliver_otp(email, code)
    return {"sent": outcome["delivered"], "delivered": outcome["delivered"], "logged": outcome["logged"],
            "detail": outcome["detail"], "expires_in": OTP_TTL_SECONDS}


@app.post("/api/auth/otp/verify")
def otp_verify(body: OtpVerify) -> Dict[str, bool]:
    email, code = body.email.strip().lower(), body.code.strip()
    if not re.fullmatch(r"\d{6}", code):
        raise HTTPException(422, "The code is 6 digits.")
    with _otp_lock:
        entry = _otps.get(email)
        if not entry or time.time() > entry["expires"]:
            _otps.pop(email, None)
            raise HTTPException(410, "That code expired. Request a new one.")
        entry["attempts"] += 1
        if entry["attempts"] > OTP_MAX_ATTEMPTS:
            _otps.pop(email, None)
            raise HTTPException(429, "Too many attempts. Request a new code.")
        if not hmac.compare_digest(entry["digest"], _otp_digest(email, code)):
            raise HTTPException(400, f"That code is not right. {OTP_MAX_ATTEMPTS - entry['attempts']} attempts left.")
        _otps.pop(email, None)
    return {"verified": True}


# --------------------------------------------------------------------------- upload
@app.post("/api/upload")
async def upload(file: UploadFile = File(...), x_user_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    user = require_user(x_user_id)
    filename = os.path.basename(file.filename or "upload")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1_048_576} MB.")

    def work() -> Session:
        df, profile, notes = file_agent.ingest(content, filename)
        return store.create(user, filename, df, profile, notes)

    try:
        session = await run_in_threadpool(work)
    except file_agent.DataLoadError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload failed")
        raise HTTPException(500, f"Could not process the file ({type(exc).__name__}).") from exc

    await run_in_threadpool(store.purge_expired)
    return session_public(session, full=True)


# --------------------------------------------------------------------------- history
@app.get("/api/sessions")
def list_sessions(x_user_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    user = require_user(x_user_id)
    return {"sessions": [session_public(s) for s in store.list_for(user)]}


@app.get("/api/sessions/{sid}")
def get_session(sid: str, x_user_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    return session_public(store.get(sid, require_user(x_user_id)), full=True)


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str, x_user_id: Optional[str] = Header(None)) -> Dict[str, bool]:
    session = store.get(sid, require_user(x_user_id))
    store.delete(session.id)
    return {"deleted": True}


# --------------------------------------------------------------------------- analysis (SSE)
class AnalyzeRequest(BaseModel):
    goal: str = Field(default=analyst.DEFAULT_GOAL, max_length=2000)


def sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def stream_markdown(markdown: str, size: int = 350) -> Iterator[str]:
    buf = ""
    for block in markdown.split("\n\n"):
        buf += block + "\n\n"
        if len(buf) >= size:
            yield buf
            buf = ""
    if buf:
        yield buf


@app.post("/api/sessions/{sid}/analyze")
def analyze(sid: str, body: AnalyzeRequest, x_user_id: Optional[str] = Header(None)) -> StreamingResponse:
    session = store.get(sid, require_user(x_user_id))
    goal = body.goal.strip() or analyst.DEFAULT_GOAL

    def events() -> Iterator[str]:
        if not session.run_lock.acquire(blocking=False):
            yield sse({"type": "error", "message": "An analysis is already running for this session."})
            return
        report_sent = False
        try:
            yield sse({"type": "status", "stage": "load", "message": "Loading the cleaned dataset"})
            df = store.frame(session)
            session.goal = goal

            if not session.charts:
                yield sse({"type": "status", "stage": "charts", "message": "Rendering diagnostic charts"})
                try:
                    rendered = file_agent.generate_charts(df, store.chart_dir(session.id))
                    session.charts, session.chart_warnings = rendered["charts"], rendered["skipped"]
                except Exception:
                    logger.exception("Chart generation failed")
                    session.charts, session.chart_warnings = [], [{"title": "All charts", "reason": "Chart rendering failed."}]
            yield sse({"type": "charts", "charts": [chart_public(session.id, c) for c in session.charts]})

            for ev in analyst.run_analysis(df, session.profile, goal, session.charts):
                if ev["type"] == "report":
                    session.report = ev["markdown"]
                    session.engine = ev["engine"]
                    session.plan = ev.get("plan", [])
                    session.code = ev.get("code", "")
                    session.critic = ev.get("critic")
                    session.fallback_reason = ev.get("fallback_reason", "")
                    yield sse({"type": "report_start", "engine": session.engine})
                    for chunk in stream_markdown(session.report):
                        yield sse({"type": "report_chunk", "text": chunk})
                    report_sent = True
                else:
                    yield sse(ev)

            if not report_sent or not session.report.strip():
                reason = "Analysis completed without report payload; generated locally."
                md = analyst.build_local_report(df, session.profile, goal, session.charts, reason)
                session.report, session.engine, session.fallback_reason = md, "local", reason
                if not session.plan:
                    session.plan = analyst.local_plan(goal, session.profile)
                yield sse({"type": "fallback", "reason": reason, "message": "Switched to the local engine."})
                yield sse({"type": "report_start", "engine": "local"})
                for chunk in stream_markdown(md):
                    yield sse({"type": "report_chunk", "text": chunk})
                report_sent = True

            store.save(session)
            yield sse({"type": "done", "session": session_public(session)})
        except GeneratorExit:
            raise
        except Exception as exc:
            logger.exception("Analysis stream failed")
            if not report_sent:
                try:
                    reason = f"Unexpected server error ({type(exc).__name__})."
                    md = analyst.build_local_report(store.frame(session), session.profile, goal, session.charts, reason)
                    session.report, session.engine, session.fallback_reason = md, "local", reason
                    store.save(session)
                    yield sse({"type": "fallback", "reason": reason, "message": "Switched to the local engine."})
                    yield sse({"type": "report_start", "engine": "local"})
                    for chunk in stream_markdown(md):
                        yield sse({"type": "report_chunk", "text": chunk})
                    yield sse({"type": "done", "session": session_public(session)})
                    return
                except Exception:
                    logger.exception("Local fallback also failed")
            yield sse({"type": "error", "message": "The analysis could not be completed. Please try again."})
        finally:
            session.run_lock.release()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# --------------------------------------------------------------------------- charts
@app.get("/api/sessions/{sid}/charts/{filename}")
def get_chart(sid: str, filename: str) -> FileResponse:
    if not _ID_RE.match(sid) or not _CHART_RE.match(filename):
        raise HTTPException(404, "Chart not found.")
    path = store.chart_dir(sid) / filename
    if not path.is_file():
        raise HTTPException(404, "Chart not found.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


# --------------------------------------------------------------------------- chat Q&A
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.post("/api/sessions/{sid}/chat")
def chat(sid: str, body: ChatRequest, x_user_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    session = store.get(sid, require_user(x_user_id))
    df = store.frame(session)
    recent_turns = "\n".join(f"{m['role']}: {m['content']}" for m in session.chat[-6:])
    combined_context = f"{session.report}\n\nRecent conversation:\n{recent_turns}" if recent_turns else session.report
    try:
        result = analyst.answer_question(df, session.profile, body.question, combined_context)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Q&A failed")
        raise HTTPException(500, f"Could not answer ({type(exc).__name__}).") from exc

    session.chat.append({"role": "user", "content": body.question})
    session.chat.append({"role": "assistant", "content": result["answer"], "engine": result["engine"]})
    session.chat = session.chat[-MAX_CHAT_MESSAGES:]
    store.save(session)
    return {"answer": result["answer"], "engine": result["engine"], "fallback_reason": result.get("fallback_reason", "")}


# --------------------------------------------------------------------------- notebook export
@app.get("/api/sessions/{sid}/export/notebook")
def export_notebook(sid: str, x_user_id: Optional[str] = Header(None)) -> Response:
    session = store.get(sid, require_user(x_user_id))
    try:
        nb = notebook_builder.build_notebook(
            filename=session.filename,
            profile=session.profile,
            goal=session.goal or analyst.DEFAULT_GOAL,
            cleaning_notes=session.cleaning_notes,
            report_md=session.report,
        )
        payload = json.dumps(nb, indent=1, default=str)
    except Exception as exc:
        logger.exception("Notebook export failed")
        raise HTTPException(500, f"Could not build the notebook ({type(exc).__name__}).") from exc
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(session.filename).stem) or "kinetix"
    return Response(
        payload,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{stem}_kinetix.ipynb"'},
    )


@app.get("/api/sessions/{session_id}/export/cleaned")
def export_cleaned_csv(session_id: str, x_user_id: Optional[str] = Header(None)) -> StreamingResponse:
    session = store.get(session_id, require_user(x_user_id))
    df = store.frame(session)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    raw_name = Path(session.filename or "dataset.csv").stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_") or "dataset"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="cleaned_{safe_stem}.csv"'},
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "test-email":
        out = _deliver_otp(sys.argv[2].strip().lower(), "123456")
        print("Delivered by email:", out["delivered"], "|", out["detail"] or "OK")
        sys.exit(0 if out["delivered"] else 1)
    print("Usage: python main.py test-email you@example.com   (start the API with: uvicorn main:app --reload)")