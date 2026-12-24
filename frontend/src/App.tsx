/**
 * App.tsx - Kinetix Autonomous Data Analyst frontend (React + Vite + TypeScript)
 *
 * Optional env:
 *   VITE_API_URL=http://localhost:8000
 *   VITE_GOOGLE_CLIENT_ID=<Google OAuth Web Client ID>
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, DragEvent, FormEvent, KeyboardEvent, ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || "http://localhost:8000";
const GOOGLE_CLIENT_ID = (import.meta.env.VITE_GOOGLE_CLIENT_ID as string | undefined)?.trim() || "";
const DEFAULT_GOAL =
  "Give me a complete analysis of this dataset: data quality, key patterns, relationships and anomalies.";

const USERS_KEY = "kinetix.users";
const LEGACY_USERS_KEY = "vortex.users";
const CURRENT_KEY = "kinetix.currentUser";
const LEGACY_CURRENT_KEY = "vortex.currentUser";
const ENGINES_KEY = "kinetix.sessionEngines";

/* ------------------------------------------------------------------ types */
interface User {
  name: string;
  email: string;
  provider?: "password" | "google";
}
interface StoredUser extends User {
  passwordHash: string;
}
interface PlanStep {
  title: string;
  description: string;
}
interface ChartInfo {
  number: number;
  title: string;
  filename: string;
  description?: string;
  url: string;
}
interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  engine?: string;
}
interface SessionSummary {
  id: string;
  filename: string;
  created_at: number;
  rows: number;
  columns: number;
  hygiene_score: number | null;
  has_report: boolean;
  goal?: string;
}
interface Profile {
  shape: { rows: number; columns: number };
  hygiene: { score: number; grade: string };
  duplicates: { count: number; pct: number };
  anomalies: { count?: number; pct?: number; status: string };
  total_missing: number;
}
interface SessionFull extends SessionSummary {
  profile: Profile;
  charts: ChartInfo[];
  report: string;
  engine?: string;
  plan: PlanStep[];
  chat: ChatMessage[];
  cleaning_notes: string[];
  fallback_reason?: string;
}
interface StreamEvent {
  type: string;
  stage?: string;
  message?: string;
  steps?: PlanStep[];
  charts?: ChartInfo[];
  text?: string;
  engine?: string;
  reason?: string;
  verdict?: string;
  round?: number;
  issues?: { severity: string; message: string }[];
  results?: Record<string, string>;
  session?: SessionSummary;
}
interface LogEntry {
  id: number;
  stage: string;
  text: string;
  tone: "info" | "warn" | "ok";
}

interface GoogleCredentialResponse {
  credential?: string;
}
interface GoogleAccountsId {
  initialize: (cfg: {
    client_id: string;
    callback: (resp: GoogleCredentialResponse) => void;
    auto_select?: boolean;
  }) => void;
  renderButton: (
    parent: HTMLElement,
    options: { theme?: string; size?: string; width?: number; text?: string; shape?: string },
  ) => void;
}
declare global {
  interface Window {
    google?: { accounts?: { id?: GoogleAccountsId } };
  }
}

/* ------------------------------------------------------------------ api helpers */
async function apiJson<T>(path: string, headers: Record<string, string>, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...headers, ...((init.headers as Record<string, string> | undefined) ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep status text */
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

async function streamSSE(url: string, init: RequestInit, onEvent: (e: StreamEvent) => void): Promise<void> {
  const res = await fetch(url, init);
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      const b = await res.json();
      detail = typeof b.detail === "string" ? b.detail : detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail || "Could not start the analysis stream.");
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const flushFrames = (finalFlush: boolean) => {
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    if (!finalFlush) {
      buffer = parts.pop() ?? "";
    } else {
      buffer = "";
    }
    for (const raw of parts) {
      const payload = raw
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim())
        .join("");
      if (payload) {
        try {
          onEvent(JSON.parse(payload) as StreamEvent);
        } catch {
          /* skip malformed frame */
        }
      }
    }
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
      flushFrames(false);
    }
    if (done) {
      buffer += decoder.decode();
      flushFrames(true);
      break;
    }
  }
}

const absUrl = (c: ChartInfo): ChartInfo => ({
  ...c,
  url: c.url.startsWith("http") ? c.url : `${API_BASE}${c.url}`,
});

/* ------------------------------------------------------------------ local auth helpers */
function loadUsers(): StoredUser[] {
  try {
    const raw = localStorage.getItem(USERS_KEY) ?? localStorage.getItem(LEGACY_USERS_KEY);
    return raw ? (JSON.parse(raw) as StoredUser[]) : [];
  } catch {
    return [];
  }
}

function saveUsers(users: StoredUser[]) {
  localStorage.setItem(USERS_KEY, JSON.stringify(users));
}

async function hashPassword(email: string, password: string): Promise<string> {
  const data = new TextEncoder().encode(`${email.toLowerCase()}::${password}`);
  if (globalThis.crypto?.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  return btoa(`${email}::${password}`);
}

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

/* ------------------------------------------------------------------ root */
type AppView = "dashboard" | "workspace" | "history" | "profile" | "auth";

export default function App() {
  const [user, setUser] = useState<User | null>(() => {
    try {
      const raw = localStorage.getItem(CURRENT_KEY) ?? localStorage.getItem(LEGACY_CURRENT_KEY);
      if (raw) {
        localStorage.setItem(CURRENT_KEY, raw);
        return JSON.parse(raw) as User;
      }
      return null;
    } catch {
      return null;
    }
  });
  const [view, setView] = useState<AppView>("dashboard");
  const [authInitialMode, setAuthInitialMode] = useState<AuthMode>("login");
  const [pendingTarget, setPendingTarget] = useState<AppView | null>(null);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const openAuth = useCallback((mode: AuthMode, after?: AppView) => {
    setAuthInitialMode(mode);
    setPendingTarget(after ?? null);
    setDrawerOpen(false);
    setView("auth");
  }, []);

  const navigate = useCallback(
    (target: AppView) => {
      setDrawerOpen(false);
      if (target === "dashboard" || target === "auth") {
        setView(target);
        return;
      }
      if (!user) {
        openAuth("login", target);
        return;
      }
      setView(target);
    },
    [openAuth, user],
  );

  const handleGetAnalysis = useCallback(() => {
    navigate("workspace");
  }, [navigate]);

  const signIn = useCallback(
    (u: User) => {
      localStorage.setItem(CURRENT_KEY, JSON.stringify(u));
      setUser(u);
      const next = pendingTarget ?? "workspace";
      setPendingTarget(null);
      setView(next);
    },
    [pendingTarget],
  );

  const signOut = useCallback(() => {
    localStorage.removeItem(CURRENT_KEY);
    localStorage.removeItem(LEGACY_CURRENT_KEY);
    setUser(null);
    setSelectedSessionId(null);
    setDrawerOpen(false);
    setView("dashboard");
  }, []);

  return (
    <>
      <style>{STYLES}</style>
      {view === "auth" && !user ? (
        <div className="shell">
          <TopBar
            user={null}
            view="auth"
            onNavigate={navigate}
            onOpenAuth={openAuth}
            onSignOut={signOut}
            onToggleDrawer={() => setDrawerOpen((o) => !o)}
            drawerOpen={drawerOpen}
          />
          <NavDrawer
            open={drawerOpen}
            user={null}
            view="auth"
            onClose={() => setDrawerOpen(false)}
            onNavigate={navigate}
            onOpenAuth={openAuth}
            onSignOut={signOut}
          />
          <AuthScreen
            key={authInitialMode}
            initialMode={authInitialMode}
            onAuthed={signIn}
            onBack={() => setView("dashboard")}
          />
        </div>
      ) : (
        <AppShell
          user={user}
          view={view === "auth" ? "dashboard" : view}
          selectedSessionId={selectedSessionId}
          onClearSelectedSession={() => setSelectedSessionId(null)}
          onSelectSession={(id) => {
            setSelectedSessionId(id);
            setView("workspace");
          }}
          drawerOpen={drawerOpen}
          onToggleDrawer={() => setDrawerOpen((o) => !o)}
          onCloseDrawer={() => setDrawerOpen(false)}
          onNavigate={navigate}
          onOpenAuth={openAuth}
          onGetAnalysis={handleGetAnalysis}
          onSignOut={signOut}
        />
      )}
    </>
  );
}

/* ------------------------------------------------------------------ shared topbar & drawer */
interface TopBarProps {
  user: User | null;
  view: AppView;
  onNavigate: (v: AppView) => void;
  onOpenAuth: (mode: AuthMode, after?: AppView) => void;
  onSignOut: () => void;
  onToggleDrawer: () => void;
  drawerOpen: boolean;
  exportSlot?: ReactNode;
}

function TopBar({
  user,
  view,
  onNavigate,
  onOpenAuth,
  onSignOut,
  onToggleDrawer,
  drawerOpen,
  exportSlot,
}: TopBarProps) {
  const firstName = user ? user.name.trim().split(/\s+/)[0] || user.name : "";
  return (
    <header className="topbar no-print">
      <div className="topbar-left">
        <button
          type="button"
          className="btn ghost menu-btn"
          onClick={onToggleDrawer}
          aria-expanded={drawerOpen}
          aria-label="Open navigation menu"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M4 6h16M4 12h16M4 18h16" strokeLinecap="round" />
          </svg>
        </button>
        <button type="button" className="brand-btn" onClick={() => onNavigate("dashboard")}>
          <LogoMark size={26} />
          <span>Kinetix</span>
        </button>
        <nav className="top-nav" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-link ${view === "dashboard" ? "active" : ""}`}
            onClick={() => onNavigate("dashboard")}
          >
            Dashboard
          </button>
          <button
            type="button"
            className={`nav-link ${view === "history" ? "active" : ""}`}
            onClick={() => onNavigate("history")}
          >
            History
          </button>
          <button
            type="button"
            className={`nav-link ${view === "profile" ? "active" : ""}`}
            onClick={() => onNavigate("profile")}
          >
            Profile
          </button>
        </nav>
      </div>

      <div className="topbar-actions">
        {exportSlot}
        {user ? (
          <>
            <span className="user-pill">{firstName}</span>
            <button type="button" className="btn ghost" onClick={onSignOut}>
              Sign out
            </button>
          </>
        ) : (
          <>
            <button type="button" className="btn ghost" onClick={() => onOpenAuth("login")}>
              Sign in
            </button>
            <button type="button" className="btn primary small" onClick={() => onOpenAuth("signup")}>
              Create account
            </button>
          </>
        )}
      </div>
    </header>
  );
}

interface NavDrawerProps {
  open: boolean;
  user: User | null;
  view: AppView;
  onClose: () => void;
  onNavigate: (v: AppView) => void;
  onOpenAuth: (mode: AuthMode, after?: AppView) => void;
  onSignOut: () => void;
}

function NavDrawer({ open, user, view, onClose, onNavigate, onOpenAuth, onSignOut }: NavDrawerProps) {
  if (!open) return null;
  return (
    <div className="drawer-backdrop no-print" onClick={onClose}>
      <aside className="nav-drawer" aria-label="Navigation menu" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-head">
          <span className="brand">
            <LogoMark size={24} />
            <span>Kinetix</span>
          </span>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close menu">
            ×
          </button>
        </div>
        <div className="drawer-links">
          <button
            type="button"
            className={`drawer-item ${view === "dashboard" ? "active" : ""}`}
            onClick={() => onNavigate("dashboard")}
          >
            Dashboard
          </button>
          <button
            type="button"
            className={`drawer-item ${view === "workspace" ? "active" : ""}`}
            onClick={() => onNavigate("workspace")}
          >
            Get Analysis+
          </button>
          <button
            type="button"
            className={`drawer-item ${view === "history" ? "active" : ""}`}
            onClick={() => onNavigate("history")}
          >
            History
          </button>
          <button
            type="button"
            className={`drawer-item ${view === "profile" ? "active" : ""}`}
            onClick={() => onNavigate("profile")}
          >
            Profile
          </button>
        </div>
        <div className="drawer-foot">
          {user ? (
            <>
              <div className="drawer-user">
                <strong>{user.name}</strong>
                <span>{user.email}</span>
              </div>
              <button type="button" className="btn" onClick={onSignOut}>
                Sign out
              </button>
            </>
          ) : (
            <div className="drawer-auth">
              <button type="button" className="btn" onClick={() => onOpenAuth("login")}>
                Sign in
              </button>
              <button type="button" className="btn primary" onClick={() => onOpenAuth("signup")}>
                Create account
              </button>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}

/* ------------------------------------------------------------------ landing dashboard */
const HERO_PHRASES = [
  "Autonomous Data Analyst",
  "Deterministic Pandas Engine",
  "Instant Visual Dashboards",
  "Auditable Notebook Exports",
];

const WORKFLOW_STEPS = [
  {
    num: "01",
    title: "Upload Dataset",
    detail: "CSV, Excel, or JSON up to 50 MB",
    desc: "Drop a tabular file to begin. Kinetix normalizes headers, infers numeric and datetime types, and prepares a clean DataFrame.",
  },
  {
    num: "02",
    title: "Clean & Profile",
    detail: "Hygiene Score + Isolation Forest",
    desc: "Checks missingness, duplicates, skewness, and constant columns, computes a 0–100 hygiene grade, and flags multivariate anomalies.",
  },
  {
    num: "03",
    title: "Audited Analysis & Visual Dashboard",
    detail: "Gemini + Critic + Charts",
    desc: "Plans and runs verified pandas code with an Agent Execution Trace and builds heatmaps, distributions, boxplots, and category charts.",
  },
  {
    num: "04",
    title: "Interactive Q&A & Exports",
    detail: ".ipynb, PDF, CSV",
    desc: "Ask follow-up questions in Ask Kinetix and download a runnable Jupyter notebook, cleaned CSV, or clean print-ready PDF report.",
  },
];

const COMPARISON_ITEMS = [
  {
    title: "Deterministic pandas stats",
    kinetix: "Every count, mean, IQR, correlation, and anomaly is computed directly in pandas—never guessed.",
    wrapper: "Sends raw snippets to an LLM that can miscalculate sums, averages, or row counts.",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M4 19h16" />
        <path d="M7 15v-4" />
        <path d="M12 15V7" />
        <path d="M17 15v-6" />
      </svg>
    ),
  },
  {
    title: "Automatic local fallback",
    kinetix: "Gracefully switches to the deterministic local pandas engine on API 429/503 outages or bad JSON.",
    wrapper: "Breaks outright with cryptic error messages whenever the AI provider is rate-limited or down.",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
        <path d="m9 12 2 2 4-4" />
      </svg>
    ),
  },
  {
    title: "Anomaly & hygiene scoring",
    kinetix: "Built-in Isolation Forest outlier detection and a transparent 0–100 hygiene score on every upload.",
    wrapper: "Rarely detects multivariate anomalies or audits missingness, skew, and duplicates systematically.",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="9" />
        <path d="M12 8v4l2.5 2.5" />
      </svg>
    ),
  },
  {
    title: "Full reproducible exports",
    kinetix: "One-click runnable .ipynb notebook, cleaned CSV, and print-ready PDF with diagnostic charts.",
    wrapper: "Traps findings inside a chat bubble with no reusable code, cleaned file, or structured report.",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
        <path d="M14 2v6h6" />
        <path d="M12 18v-6" />
        <path d="m9 15 3 3 3-3" />
      </svg>
    ),
  },
];

function DashboardView({
  user,
  sessionCount,
  onGetAnalysis,
  onOpenHistory,
  onOpenAuth,
}: {
  user: User | null;
  sessionCount: number;
  onGetAnalysis: () => void;
  onOpenHistory: () => void;
  onOpenAuth: (mode: AuthMode, after?: AppView) => void;
}) {
  const [phraseIdx, setPhraseIdx] = useState(0);
  const [typed, setTyped] = useState(HERO_PHRASES[0]);
  const [deleting, setDeleting] = useState(false);
  const [visibleSteps, setVisibleSteps] = useState<Record<number, boolean>>({});
  const stepRefs = useRef<(HTMLLIElement | null)[]>([]);

  useEffect(() => {
    const full = HERO_PHRASES[phraseIdx];
    let delay = deleting ? 32 : 58;
    if (!deleting && typed === full) {
      delay = 1900;
    } else if (deleting && typed.length === 0) {
      delay = 300;
    }

    const timer = window.setTimeout(() => {
      if (!deleting) {
        if (typed.length < full.length) {
          setTyped(full.slice(0, typed.length + 1));
        } else {
          setDeleting(true);
        }
      } else if (typed.length > 0) {
        setTyped(full.slice(0, typed.length - 1));
      } else {
        setDeleting(false);
        setPhraseIdx((i) => (i + 1) % HERO_PHRASES.length);
      }
    }, delay);

    return () => window.clearTimeout(timer);
  }, [deleting, phraseIdx, typed]);

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") {
      setVisibleSteps({ 0: true, 1: true, 2: true, 3: true });
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const idx = Number((entry.target as HTMLElement).dataset.stepIdx);
            if (!Number.isNaN(idx)) {
              setVisibleSteps((prev) => (prev[idx] ? prev : { ...prev, [idx]: true }));
              observer.unobserve(entry.target);
            }
          }
        });
      },
      { threshold: 0.2, rootMargin: "0px 0px -30px 0px" },
    );
    stepRefs.current.forEach((el) => {
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, []);

  return (
    <main className="dash-page">
      <section className="dash-hero">
        <div className="dash-hero-content">
          <span className="dash-eyebrow">Deterministic pandas + Gemini pipeline</span>
          <h1>
            <span className="dash-h1-prefix">Your </span>
            <span className="tw-line" aria-live="polite">
              <span className="tw-text">{typed}</span>
              <span className="tw-cursor" aria-hidden="true" />
            </span>
            <span className="dash-h1-sub">built for verifiable results.</span>
          </h1>
          <p className="dash-lead">
            Upload a CSV, Excel, or JSON dataset. Kinetix cleans types, scores data hygiene, executes audited pandas
            analysis, builds a visual dashboard, and answers follow-up questions in real time.
          </p>
          <div className="dash-cta-row">
            <button type="button" className="btn dash-cta" onClick={onGetAnalysis}>
              <span>Get Analysis+</span>
              <span aria-hidden="true">→</span>
            </button>
            {user ? (
              <button type="button" className="btn dash-secondary" onClick={onOpenHistory}>
                View History{sessionCount > 0 ? ` (${sessionCount})` : ""}
              </button>
            ) : (
              <button
                type="button"
                className="btn dash-secondary"
                onClick={() => onOpenAuth("login", "workspace")}
              >
                Sign in to workspace
              </button>
            )}
          </div>
        </div>
      </section>

      <section className="dash-section">
        <div className="dash-section-head">
          <h2>How Kinetix works</h2>
          <p className="hint">Four connected stages from raw upload to reproducible artifacts.</p>
        </div>
        <ol className="pathway" aria-label="Kinetix analysis workflow">
          {WORKFLOW_STEPS.map((step, idx) => (
            <li
              key={step.num}
              data-step-idx={idx}
              ref={(el) => {
                stepRefs.current[idx] = el;
              }}
              className={`pathway-step ${visibleSteps[idx] ? "in-view" : ""}`}
              style={{ transitionDelay: `${idx * 90}ms` }}
            >
              <div className="pathway-marker" aria-hidden="true">
                <span className="pathway-num">{step.num}</span>
              </div>
              <div className="pathway-card">
                <div className="pathway-card-head">
                  <h3>{step.title}</h3>
                  <span className="pathway-meta">{step.detail}</span>
                </div>
                <p>{step.desc}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="dash-section dash-surface">
        <div className="dash-section-head">
          <h2>Why Kinetix is different</h2>
          <p className="hint">
            Purpose-built analytical engineering compared with typical &ldquo;Chat with CSV&rdquo; LLM wrappers.
          </p>
        </div>
        <div className="compare-grid">
          {COMPARISON_ITEMS.map((item) => (
            <article key={item.title} className="compare-card">
              <div className="compare-head">
                <span className="compare-icon" aria-hidden="true">
                  {item.icon}
                </span>
                <h3>{item.title}</h3>
              </div>
              <div className="compare-rows">
                <div className="compare-row is-kinetix">
                  <span className="compare-label">Kinetix</span>
                  <p>{item.kinetix}</p>
                </div>
                <div className="compare-row is-other">
                  <span className="compare-label">Typical CSV wrappers</span>
                  <p>{item.wrapper}</p>
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}

/* ------------------------------------------------------------------ history view */
function hygieneGradeInfo(score: number | null): { grade: string; tone: string } | null {
  if (score == null || Number.isNaN(score)) return null;
  if (score >= 90) return { grade: "A", tone: "grade-a" };
  if (score >= 80) return { grade: "B", tone: "grade-b" };
  if (score >= 70) return { grade: "C", tone: "grade-c" };
  if (score >= 60) return { grade: "D", tone: "grade-d" };
  return { grade: "F", tone: "grade-f" };
}

function HistoryView({
  sessions,
  sessionEngines,
  error,
  onClearError,
  onOpenSession,
  onDeleteSession,
  onGetAnalysis,
}: {
  sessions: SessionSummary[];
  sessionEngines: Record<string, string>;
  error: string;
  onClearError: () => void;
  onOpenSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onGetAnalysis: () => void;
}) {
  const [query, setQuery] = useState("");
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter((s) => s.filename.toLowerCase().includes(q));
  }, [query, sessions]);

  return (
    <main className="page-container">
      <div className="page-head page-hero-head">
        <div>
          <span className="eyebrow">Saved Sessions</span>
          <h1>Analysis History</h1>
          <p className="hint">Reopen any dataset to restore its report, Visual Dashboard charts, and Ask Kinetix conversation.</p>
        </div>
        <button type="button" className="btn btn-grad" onClick={onGetAnalysis}>
          + New Analysis
        </button>
      </div>

      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button type="button" className="link" onClick={onClearError}>
            Dismiss
          </button>
        </div>
      )}

      {sessions.length > 0 && (
        <div className="history-toolbar">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter sessions by filename…"
            aria-label="Filter sessions by filename"
          />
        </div>
      )}

      {filtered.length === 0 ? (
        <div className="empty-card card">
          <h2>{sessions.length === 0 ? "No analyses yet" : "No matching sessions"}</h2>
          <p className="hint">
            {sessions.length === 0
              ? "Click + New Analysis to upload your first CSV, Excel, or JSON dataset."
              : "Try clearing the search filter to see all saved runs."}
          </p>
          {sessions.length === 0 && (
            <button type="button" className="btn btn-grad" onClick={onGetAnalysis}>
              + New Analysis
            </button>
          )}
        </div>
      ) : (
        <div className="history-grid">
          {filtered.map((s) => {
            const eng = sessionEngines[s.id];
            const statusLabel = eng
              ? eng === "local"
                ? "Local"
                : /gemini/i.test(eng)
                  ? "Gemini"
                  : eng
              : s.has_report
                ? "Analyzed"
                : "Pending";
            const statusTone = eng === "local" ? "local" : s.has_report ? "ok" : "pending";
            const grade = hygieneGradeInfo(s.hygiene_score);
            return (
              <article key={s.id} className="history-card card">
                <div className="history-card-top">
                  <h3 title={s.filename}>{s.filename}</h3>
                </div>
                <div className="history-pills">
                  <span className={`hist-badge ${statusTone}`}>{statusLabel}</span>
                  {grade && s.hygiene_score != null && (
                    <span className={`hygiene-pill ${grade.tone}`}>
                      Hygiene {s.hygiene_score} · {grade.grade}
                    </span>
                  )}
                </div>
                <p className="hist-meta">
                  {s.rows.toLocaleString()} rows × {s.columns} cols
                </p>
                <p className="hist-date">{new Date(s.created_at * 1000).toLocaleString()}</p>
                <div className="history-card-actions">
                  <button type="button" className="btn small btn-grad" onClick={() => onOpenSession(s.id)}>
                    Open analysis
                  </button>
                  <button type="button" className="btn small ghost danger" onClick={() => onDeleteSession(s.id)}>
                    Delete
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </main>
  );
}

/* ------------------------------------------------------------------ profile view */
function ProfileView({
  user,
  sessions,
  sessionEngines,
  onOpenHistory,
  onGetAnalysis,
  onSignOut,
}: {
  user: User;
  sessions: SessionSummary[];
  sessionEngines: Record<string, string>;
  onOpenHistory: () => void;
  onGetAnalysis: () => void;
  onSignOut: () => void;
}) {
  const scored = sessions.filter((s) => s.hygiene_score != null);
  const avgHygiene =
    scored.length > 0
      ? (scored.reduce((acc, s) => acc + (s.hygiene_score ?? 0), 0) / scored.length).toFixed(1)
      : "—";
  const initial = (user.name.trim()[0] || user.email[0] || "K").toUpperCase();

  const geminiCount = sessions.filter((s) => /gemini/i.test(sessionEngines[s.id] || "")).length;
  const localCount = sessions.filter((s) => sessionEngines[s.id] === "local").length;
  const preferredEngine =
    geminiCount === 0 && localCount === 0
      ? "Auto (Gemini → Local)"
      : geminiCount >= localCount
        ? "Gemini"
        : "Local pandas";

  return (
    <main className="page-container narrow">
      <div className="page-head page-hero-head">
        <div>
          <span className="eyebrow">Account</span>
          <h1>Profile</h1>
          <p className="hint">Manage your Kinetix session identity and review your workspace summary.</p>
        </div>
      </div>

      <section className="profile-card card">
        <div className="profile-hero">
          <div className="profile-identity">
            <div className="avatar" aria-hidden="true">
              {initial}
            </div>
            <div>
              <h2>{user.name}</h2>
              <p className="hint">{user.email}</p>
              <span className={`provider-badge ${user.provider === "google" ? "google" : "email"}`}>
                {user.provider === "google" ? "Google Sign-In" : "Email & Password"}
              </span>
            </div>
          </div>
        </div>

        <div className="profile-stats">
          <div className="profile-stat-card">
            <span className="kpi-label">Saved analyses</span>
            <span className="kpi-val">{sessions.length}</span>
          </div>
          <div className="profile-stat-card">
            <span className="kpi-label">Reports generated</span>
            <span className="kpi-val">{sessions.filter((s) => s.has_report).length}</span>
          </div>
          <div className="profile-stat-card">
            <span className="kpi-label">Avg. hygiene score</span>
            <span className="kpi-val">{avgHygiene}</span>
          </div>
          <div className="profile-stat-card">
            <span className="kpi-label">Preferred engine</span>
            <span className="kpi-val kpi-val-sm">{preferredEngine}</span>
          </div>
        </div>

        <div className="profile-actions">
          <button type="button" className="btn btn-grad" onClick={onGetAnalysis}>
            Get Analysis+
          </button>
          <button type="button" className="btn" onClick={onOpenHistory}>
            Open History
          </button>
          <button type="button" className="btn ghost danger" onClick={onSignOut}>
            Sign out
          </button>
        </div>
      </section>
    </main>
  );
}

/* ------------------------------------------------------------------ brand mark */
function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 48 48" role="img" aria-label="Kinetix logo">
      <rect width="48" height="48" rx="12" fill="#0F172A" />
      <path d="M13 11H19V37H13V11Z" fill="#F8FAFC" />
      <path d="M20 24L32.5 11H39.5L26.5 24L39.5 37H32.5L20 24Z" fill="#3B82F6" />
      <path d="M20 24L26.5 17.5L30.5 21.5L24.5 24L30.5 26.5L26.5 30.5L20 24Z" fill="#93C5FD" />
    </svg>
  );
}

function GoogleIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
      />
      <path
        fill="#34A853"
        d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
      />
      <path
        fill="#FBBC05"
        d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
      />
      <path
        fill="#EA4335"
        d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
      />
    </svg>
  );
}

/* ------------------------------------------------------------------ auth screen */
type AuthMode = "login" | "signup" | "forgot";
type ForgotStep = "email" | "otp" | "reset";

function AuthScreen({
  initialMode = "login",
  onAuthed,
  onBack,
}: {
  initialMode?: AuthMode;
  onAuthed: (u: User) => void;
  onBack?: () => void;
}) {
  const [mode, setMode] = useState<AuthMode>(initialMode);
  const [step, setStep] = useState<ForgotStep>("email");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [otp, setOtp] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [resetEmail, setResetEmail] = useState("");
  const [googleNote, setGoogleNote] = useState("");
  const googleBtnRef = useRef<HTMLDivElement | null>(null);

  const switchMode = (m: AuthMode) => {
    setMode(m);
    setStep("email");
    setError("");
    setNotice("");
    setPassword("");
    setConfirm("");
    setOtp("");
    setGoogleNote("");
  };

  const friendly = (err: unknown) =>
    err instanceof TypeError
      ? "Could not reach the server. Check that the backend is running."
      : (err as Error).message;

  const verifyGoogleCredential = useCallback(
    async (credential: string) => {
      setError("");
      setBusy(true);
      try {
        const res = await apiJson<{ verified: boolean; user: User }>(
          "/api/auth/google",
          { "Content-Type": "application/json" },
          { method: "POST", body: JSON.stringify({ credential }) },
        );
        onAuthed({ ...res.user, provider: "google" });
      } catch (err) {
        setError(friendly(err));
      } finally {
        setBusy(false);
      }
    },
    [onAuthed],
  );

  useEffect(() => {
    if (!GOOGLE_CLIENT_ID || mode === "forgot") return;
    let cancelled = false;

    const initButton = () => {
      if (cancelled || !googleBtnRef.current || !window.google?.accounts?.id) return;
      googleBtnRef.current.innerHTML = "";
      window.google.accounts.id.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: (resp) => {
          if (resp.credential) {
            void verifyGoogleCredential(resp.credential);
          } else {
            setError("Google sign-in did not return a credential.");
          }
        },
      });
      window.google.accounts.id.renderButton(googleBtnRef.current, {
        theme: "outline",
        size: "large",
        width: 360,
        text: mode === "signup" ? "signup_with" : "continue_with",
        shape: "rectangular",
      });
    };

    if (window.google?.accounts?.id) {
      initButton();
      return;
    }

    const scriptId = "kinetix-gsi-script";
    let script = document.getElementById(scriptId) as HTMLScriptElement | null;
    if (!script) {
      script = document.createElement("script");
      script.id = scriptId;
      script.src = "https://accounts.google.com/gsi/client";
      script.async = true;
      script.defer = true;
      document.head.appendChild(script);
    }
    script.addEventListener("load", initButton);
    return () => {
      cancelled = true;
      script?.removeEventListener("load", initButton);
    };
  }, [mode, verifyGoogleCredential]);

  async function handleLogin(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const addr = email.trim().toLowerCase();
      const found = loadUsers().find((u) => u.email === addr);
      const hash = await hashPassword(addr, password);
      if (!found || found.passwordHash !== hash) {
        setError("Email or password is incorrect.");
        return;
      }
      onAuthed({ name: found.name, email: found.email, provider: "password" });
    } finally {
      setBusy(false);
    }
  }

  async function handleSignup(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const addr = email.trim().toLowerCase();
      if (name.trim().length < 2) return setError("Enter your name.");
      if (!EMAIL_RE.test(addr)) return setError("Enter a valid email address.");
      if (password.length < 8) return setError("Use a password of at least 8 characters.");
      if (password !== confirm) return setError("The two passwords do not match.");
      const users = loadUsers();
      if (users.some((u) => u.email === addr)) {
        return setError("An account with this email already exists. Sign in instead.");
      }
      users.push({ name: name.trim(), email: addr, passwordHash: await hashPassword(addr, password) });
      saveUsers(users);
      onAuthed({ name: name.trim(), email: addr, provider: "password" });
    } finally {
      setBusy(false);
    }
  }

  async function sendOtp(e?: FormEvent) {
    e?.preventDefault();
    setError("");
    const addr = email.trim().toLowerCase();
    if (!EMAIL_RE.test(addr)) return setError("Enter a valid email address.");
    if (!loadUsers().some((u) => u.email === addr)) return setError("No account found for that email.");
    setBusy(true);
    try {
      const res = await apiJson<{ delivered: boolean; logged: boolean; detail: string }>(
        "/api/auth/otp/request",
        { "Content-Type": "application/json" },
        { method: "POST", body: JSON.stringify({ email: addr }) },
      );
      setResetEmail(addr);
      setOtp("");
      if (res.delivered) {
        setNotice(`A 6-digit verification code has been sent to ${addr}. Check your inbox (and spam folder).`);
      } else if (res.logged) {
        setNotice(`No email was sent: ${res.detail} For local testing, read the code in the backend console.`);
      } else {
        return setError(`The code could not be emailed. ${res.detail}`);
      }
      setStep("otp");
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  }

  async function verifyOtp(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (!/^\d{6}$/.test(otp)) return setError("Enter the 6-digit code.");
    setBusy(true);
    try {
      await apiJson(
        "/api/auth/otp/verify",
        { "Content-Type": "application/json" },
        { method: "POST", body: JSON.stringify({ email: resetEmail, code: otp }) },
      );
      setNotice("");
      setStep("reset");
    } catch (err) {
      const msg = friendly(err);
      setError(msg);
      if (/expired|too many/i.test(msg)) {
        setStep("email");
        setNotice("");
      }
    } finally {
      setBusy(false);
    }
  }

  async function resetPassword(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (!resetEmail) return setError("Your session expired. Request a new code.");
    if (password.length < 8) return setError("Use a password of at least 8 characters.");
    if (password !== confirm) return setError("The two passwords do not match.");
    setBusy(true);
    try {
      const users = loadUsers();
      const idx = users.findIndex((u) => u.email === resetEmail);
      if (idx < 0) return setError("Account not found.");
      users[idx].passwordHash = await hashPassword(resetEmail, password);
      saveUsers(users);
      setResetEmail("");
      switchMode("login");
      setNotice("Password updated. Sign in with your new password.");
    } finally {
      setBusy(false);
    }
  }

  const title =
    mode === "login"
      ? "Sign in to Kinetix"
      : mode === "signup"
        ? "Create your Kinetix account"
        : "Reset your password";

  return (
    <main className="auth">
      <section className="auth-aside" aria-hidden="true">
        <div className="auth-brand-row">
          <LogoMark size={44} />
          <div>
            <h1 className="brand-lg">Kinetix</h1>
            <span className="brand-sub">Autonomous Data Analyst</span>
          </div>
        </div>
        <p className="aside-line">
          Upload a dataset and receive a structured plan, audited pandas execution, diagnostic visuals, and a verifiable report.
        </p>
        <ul className="aside-facts">
          <li>Every metric is computed directly with pandas — never hallucinated.</li>
          <li>Seamless local pandas engine fallback if the AI provider is unavailable.</li>
          <li>Persistent history, interactive dataset Q&amp;A, PDF reports, and full Jupyter notebooks.</li>
        </ul>
      </section>

      <section className="auth-panel">
        <div className="auth-card">
          {onBack && (
            <button type="button" className="link auth-back" onClick={onBack}>
              ← Back to Dashboard
            </button>
          )}
          <h2>{title}</h2>
          <p className="auth-subtitle">
            {mode === "login"
              ? "Access your saved analyses and interactive Q&A sessions."
              : mode === "signup"
                ? "Start analyzing CSV, Excel, and JSON datasets in seconds."
                : "Verify your email address with a one-time 6-digit code."}
          </p>

          {notice && <div className="notice" role="status">{notice}</div>}
          {error && <div className="error" role="alert">{error}</div>}

          {mode !== "forgot" && (
            <div className="oauth-block">
              {GOOGLE_CLIENT_ID ? (
                <div className="gsi-wrap" ref={googleBtnRef} />
              ) : (
                <>
                  <button
                    type="button"
                    className="btn google-btn"
                    onClick={() => {
                      setError("");
                      setGoogleNote("Google Sign-In is not configured yet (set VITE_GOOGLE_CLIENT_ID).");
                    }}
                    disabled={busy}
                  >
                    <GoogleIcon />
                    <span>Continue with Google</span>
                  </button>
                  {googleNote && <p className="google-note" role="status">{googleNote}</p>}
                </>
              )}
              <div className="divider"><span>or continue with email</span></div>
            </div>
          )}

          {mode === "login" && (
            <form onSubmit={handleLogin} className="form">
              <label>
                Email
                <input
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>
              <label>
                Password
                <input
                  type="password"
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                />
              </label>
              <button className="btn primary" disabled={busy}>
                Sign in
              </button>
              <div className="links">
                <button type="button" className="link" onClick={() => switchMode("forgot")}>
                  Forgot password?
                </button>
                <button type="button" className="link" onClick={() => switchMode("signup")}>
                  Create an account
                </button>
              </div>
            </form>
          )}

          {mode === "signup" && (
            <form onSubmit={handleSignup} className="form">
              <label>
                Full name
                <input autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} required />
              </label>
              <label>
                Email
                <input
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>
              <label>
                Password
                <input
                  type="password"
                  autoComplete="new-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  minLength={8}
                  required
                />
              </label>
              <label>
                Confirm password
                <input
                  type="password"
                  autoComplete="new-password"
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  required
                />
              </label>
              <button className="btn primary" disabled={busy}>
                Create account
              </button>
              <div className="links">
                <button type="button" className="link" onClick={() => switchMode("login")}>
                  I already have an account
                </button>
              </div>
            </form>
          )}

          {mode === "forgot" && step === "email" && (
            <form onSubmit={sendOtp} className="form">
              <p className="hint">Enter your email and we will send a 6-digit verification code.</p>
              <label>
                Email
                <input
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>
              <button className="btn primary" disabled={busy}>
                {busy ? "Sending…" : "Send code"}
              </button>
              <div className="links">
                <button type="button" className="link" onClick={() => switchMode("login")}>
                  Back to sign in
                </button>
              </div>
            </form>
          )}

          {mode === "forgot" && step === "otp" && (
            <form onSubmit={verifyOtp} className="form">
              <label>
                6-digit code
                <input
                  inputMode="numeric"
                  pattern="[0-9]{6}"
                  maxLength={6}
                  autoComplete="one-time-code"
                  value={otp}
                  onChange={(e) => setOtp(e.target.value.replace(/\D/g, ""))}
                  required
                />
              </label>
              <button className="btn primary" disabled={busy}>
                Verify code
              </button>
              <div className="links">
                <button type="button" className="link" onClick={() => void sendOtp()} disabled={busy}>
                  Resend code
                </button>
                <button
                  type="button"
                  className="link"
                  onClick={() => {
                    setStep("email");
                    setNotice("");
                    setError("");
                  }}
                >
                  Use a different email
                </button>
              </div>
            </form>
          )}

          {mode === "forgot" && step === "reset" && (
            <form onSubmit={resetPassword} className="form">
              <label>
                New password
                <input
                  type="password"
                  autoComplete="new-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  minLength={8}
                  required
                />
              </label>
              <label>
                Confirm new password
                <input
                  type="password"
                  autoComplete="new-password"
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  required
                />
              </label>
              <button className="btn primary" disabled={busy}>
                Set new password
              </button>
            </form>
          )}
        </div>
      </section>
    </main>
  );
}

/* ------------------------------------------------------------------ markdown */
function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
    </div>
  );
}

/* ------------------------------------------------------------------ workspace */
const QUICK_GOALS = [
  "Full diagnostic: data quality, distributions, correlations & anomalies",
  "Identify data-cleaning priorities and outlier risks",
  "Find strongest relationships and segment differences",
];

const QUICK_QUESTIONS = [
  "Summarize the key findings",
  "Show missing values and data quality",
  "What are the strongest correlations?",
  "How many anomalies were detected?",
];

interface AppShellProps {
  user: User | null;
  view: Exclude<AppView, "auth">;
  selectedSessionId: string | null;
  onClearSelectedSession: () => void;
  onSelectSession: (id: string) => void;
  drawerOpen: boolean;
  onToggleDrawer: () => void;
  onCloseDrawer: () => void;
  onNavigate: (v: AppView) => void;
  onOpenAuth: (mode: AuthMode, after?: AppView) => void;
  onGetAnalysis: () => void;
  onSignOut: () => void;
}

function AppShell({
  user,
  view,
  selectedSessionId,
  onClearSelectedSession,
  onSelectSession,
  drawerOpen,
  onToggleDrawer,
  onCloseDrawer,
  onNavigate,
  onOpenAuth,
  onGetAnalysis,
  onSignOut,
}: AppShellProps) {
  const headers = useMemo<Record<string, string>>(
    () => (user ? { "X-User-Id": user.email } : {} as Record<string, string>),
    [user],
  );

  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [current, setCurrent] = useState<SessionFull | null>(null);
  const [goal, setGoal] = useState(DEFAULT_GOAL);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [plan, setPlan] = useState<PlanStep[]>([]);
  const [report, setReport] = useState("");
  const [charts, setCharts] = useState<ChartInfo[]>([]);
  const [engine, setEngine] = useState("");
  const [fallback, setFallback] = useState("");
  const [running, setRunning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [chat, setChat] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [traceOpen, setTraceOpen] = useState(false);
  const [analysisTab, setAnalysisTab] = useState<"report" | "visuals">("report");
  const [zoomChart, setZoomChart] = useState<ChartInfo | null>(null);
  const [printing, setPrinting] = useState(false);
  const [printTime, setPrintTime] = useState("");
  const [exportOpen, setExportOpen] = useState(false);
  const [sessionEngines, setSessionEngines] = useState<Record<string, string>>(() => {
    try {
      const raw = localStorage.getItem(ENGINES_KEY);
      return raw ? (JSON.parse(raw) as Record<string, string>) : {};
    } catch {
      return {};
    }
  });

  const abortRef = useRef<AbortController | null>(null);
  const logId = useRef(0);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const reportAreaRef = useRef<HTMLDivElement | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);
  const goalInputRef = useRef<HTMLTextAreaElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);

  const recordSessionEngine = useCallback((sessionId: string, eng: string) => {
    if (!sessionId || !eng) return;
    setSessionEngines((prev) => {
      if (prev[sessionId] === eng) return prev;
      const next = { ...prev, [sessionId]: eng };
      try {
        localStorage.setItem(ENGINES_KEY, JSON.stringify(next));
      } catch {
        /* ignore storage quota errors */
      }
      return next;
    });
  }, []);

  const syncTextareaHeight = (el: HTMLTextAreaElement | null, maxHeight = 132) => {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, maxHeight)}px`;
  };

  useEffect(() => {
    syncTextareaHeight(goalInputRef.current, 120);
  }, [goal]);

  useEffect(() => {
    syncTextareaHeight(chatInputRef.current, 120);
  }, [question]);

  useEffect(() => {
    if (!exportOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setExportOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [exportOpen]);

  const refreshHistory = useCallback(async () => {
    if (!user) {
      setSessions([]);
      return;
    }
    try {
      const data = await apiJson<{ sessions: SessionSummary[] }>("/api/sessions", headers);
      setSessions(data.sessions);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [headers, user]);

  useEffect(() => {
    void refreshHistory();
  }, [refreshHistory]);

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [chat]);

  const pushLog = useCallback((stage: string, text: string, tone: LogEntry["tone"] = "info") => {
    logId.current += 1;
    setLog((l) => [...l, { id: logId.current, stage, text, tone }]);
  }, []);

  const handleEvent = useCallback(
    (ev: StreamEvent) => {
      switch (ev.type) {
        case "status":
          pushLog(ev.stage ?? "step", ev.message ?? "");
          break;
        case "plan":
          setPlan(ev.steps ?? []);
          pushLog("planner", `Plan ready: ${(ev.steps ?? []).length} steps`, "ok");
          break;
        case "code":
          pushLog("coder", "Analysis code written", "ok");
          break;
        case "critic": {
          const blockers = (ev.issues ?? []).filter((i) => i.severity === "blocker");
          const warns = (ev.issues ?? []).length - blockers.length;
          pushLog(
            "critic",
            blockers.length
              ? `Critic found ${blockers.length} blocking issue${blockers.length > 1 ? "s" : ""}: ${blockers[0].message}`
              : `Critic approved the code${warns ? ` with ${warns} warning${warns > 1 ? "s" : ""}` : ""}`,
            blockers.length ? "warn" : "ok",
          );
          break;
        }
        case "results":
          pushLog("executor", `Computed ${Object.keys(ev.results ?? {}).length} result tables`, "ok");
          break;
        case "warning":
          pushLog("executor", ev.message ?? "Warning", "warn");
          break;
        case "charts":
          setCharts((ev.charts ?? []).map(absUrl));
          if ((ev.charts ?? []).length) {
            pushLog("charts", `${ev.charts?.length} charts rendered`, "ok");
          }
          break;
        case "fallback":
          setFallback(ev.reason ?? "AI provider unavailable");
          pushLog("local", ev.message ?? "Using the local engine", "warn");
          break;
        case "report_start":
          setReport("");
          setEngine(ev.engine ?? "");
          pushLog("report", "Streaming analysis report", "info");
          break;
        case "report_chunk":
          setReport((r) => r + (ev.text ?? ""));
          break;
        case "error":
          setError(ev.message ?? "Analysis failed");
          pushLog("error", ev.message ?? "Analysis failed", "warn");
          break;
        case "done":
          pushLog("done", "Analysis complete and saved to history", "ok");
          break;
        default:
          break;
      }
    },
    [pushLog],
  );

  const applySession = useCallback(
    (s: SessionFull) => {
      setCurrent(s);
      setGoal(s.goal || DEFAULT_GOAL);
      setReport(s.report ?? "");
      setPlan(s.plan ?? []);
      setCharts((s.charts ?? []).map(absUrl));
      setChat(s.chat ?? []);
      setEngine(s.engine ?? "");
      setFallback(s.fallback_reason ?? "");
      setLog([]);
      if (s.engine) recordSessionEngine(s.id, s.engine);
    },
    [recordSessionEngine],
  );

  const runAnalysis = useCallback(
    async (sessionId: string, goalText: string) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setRunning(true);
      setError("");
      setLog([]);
      setPlan([]);
      setReport("");
      setCharts([]);
      setFallback("");
      setEngine("");

      let receivedReport = false;
      try {
        await streamSSE(
          `${API_BASE}/api/sessions/${sessionId}/analyze`,
          {
            method: "POST",
            signal: ctrl.signal,
            headers: { ...headers, "Content-Type": "application/json" },
            body: JSON.stringify({ goal: goalText }),
          },
          (ev) => {
            if (ev.type === "report_start" && ev.engine) {
              recordSessionEngine(sessionId, ev.engine);
            }
            if (ev.type === "report_chunk" && ev.text) receivedReport = true;
            handleEvent(ev);
          },
        );
        if (!receivedReport) {
          const synced = await apiJson<SessionFull>(`/api/sessions/${sessionId}`, headers);
          if (synced.report) applySession(synced);
        }
        await refreshHistory();
      } catch (e) {
        if ((e as Error).name !== "AbortError") {
          setError((e as Error).message);
        }
      } finally {
        setRunning(false);
      }
    },
    [applySession, handleEvent, headers, recordSessionEngine, refreshHistory],
  );

  async function uploadFile(file: File) {
    setError("");
    if (!/\.(csv|xlsx|xls|json)$/i.test(file.name)) {
      return setError("Choose a .csv, .xlsx, .xls, or .json file.");
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const session = await apiJson<SessionFull>("/api/upload", headers, { method: "POST", body: form });
      applySession(session);
      setSidebarOpen(false);
      void refreshHistory();
      await runAnalysis(session.id, DEFAULT_GOAL);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  const onPick = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) void uploadFile(f);
    e.target.value = "";
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) void uploadFile(f);
  };

  const restore = useCallback(
    async (id: string) => {
      abortRef.current?.abort();
      setError("");
      setSidebarOpen(false);
      setAnalysisTab("report");
      try {
        applySession(await apiJson<SessionFull>(`/api/sessions/${id}`, headers));
      } catch (e) {
        setError((e as Error).message);
      }
    },
    [applySession, headers],
  );

  useEffect(() => {
    if (view === "workspace" && selectedSessionId && user) {
      void restore(selectedSessionId);
      onClearSelectedSession();
    }
  }, [onClearSelectedSession, restore, selectedSessionId, user, view]);

  async function removeSession(id: string) {
    if (!window.confirm("Delete this analysis and its dataset?")) return;
    try {
      await apiJson(`/api/sessions/${id}`, headers, { method: "DELETE" });
      if (current?.id === id) {
        setCurrent(null);
        setReport("");
        setCharts([]);
        setPlan([]);
        setChat([]);
      }
      await refreshHistory();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function submitQuestion(text: string) {
    const q = text.trim();
    if (!q || !current || asking) return;
    setAsking(true);
    setQuestion("");
    setError("");
    setChat((c) => [...c, { role: "user", content: q }]);
    try {
      const res = await apiJson<{ answer: string; engine: string }>(`/api/sessions/${current.id}/chat`, headers, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      setChat((c) => [...c, { role: "assistant", content: res.answer, engine: res.engine }]);
    } catch (err) {
      setChat((c) => [
        ...c,
        { role: "assistant", content: `**Could not answer:** ${(err as Error).message}`, engine: "error" },
      ]);
    } finally {
      setAsking(false);
    }
  }

  function ask(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  async function exportNotebook() {
    if (!current) return;
    try {
      const res = await fetch(`${API_BASE}/api/sessions/${current.id}/export/notebook`, { headers });
      if (!res.ok) throw new Error("Notebook export failed.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${current.filename.replace(/\.[^.]+$/, "")}_kinetix.ipynb`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function handleDownloadCleanedCsv() {
    if (!current) return;
    try {
      const res = await fetch(`${API_BASE}/api/sessions/${current.id}/export/cleaned`, { headers });
      if (!res.ok) throw new Error("Cleaned CSV export failed.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `cleaned_${current.filename.replace(/\.[^.]+$/, "")}.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function printPdf() {
    setPrinting(true);
    setPrintTime(new Date().toLocaleString());
    try {
      const imgs = Array.from(reportAreaRef.current?.querySelectorAll("img") ?? []);
      await Promise.all(
        imgs.map(
          (img) =>
            img.complete
              ? img.decode?.().catch(() => undefined)
              : new Promise<void>((resolve) => {
                  img.addEventListener("load", () => resolve(), { once: true });
                  img.addEventListener("error", () => resolve(), { once: true });
                }),
        ),
      );
      window.print();
    } finally {
      setPrinting(false);
    }
  }

  const profile = current?.profile;
  const hasContent = Boolean(report || charts.length || log.length || running || current);
  const gradeTone =
    profile?.hygiene.grade === "A" || profile?.hygiene.grade === "B"
      ? "good"
      : profile?.hygiene.grade === "C"
        ? "warn"
        : "bad";

  const formatEngineTag = (raw?: string) => {
    if (!raw) return "";
    return raw === "local" ? "Local" : /gemini/i.test(raw) ? "Gemini" : raw;
  };

  const handleGoalKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (current && !running && !uploading) {
        void runAnalysis(current.id, goal);
      }
    }
  };

  const handleChatKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitQuestion(question);
    }
  };

  const exportControl =
    view === "workspace" && user ? (
      <div className="export-menu" ref={exportMenuRef}>
        <button
          type="button"
          className="btn ghost export-trigger"
          onClick={() => setExportOpen((o) => !o)}
          disabled={!current}
          aria-expanded={exportOpen}
          aria-haspopup="menu"
        >
          <span>Export</span>
          <span className="caret" aria-hidden="true">▾</span>
        </button>
        {exportOpen && current && (
          <div className="export-popover" role="menu" aria-label="Export options">
            <button
              type="button"
              role="menuitem"
              className="export-item"
              disabled={printing}
              onClick={() => {
                setExportOpen(false);
                void printPdf();
              }}
            >
              <span>{printing ? "Preparing PDF…" : "Download PDF"}</span>
              <span className="export-ext">.pdf</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="export-item"
              onClick={() => {
                setExportOpen(false);
                void exportNotebook();
              }}
            >
              <span>Download Notebook</span>
              <span className="export-ext">.ipynb</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="export-item"
              onClick={() => {
                setExportOpen(false);
                void handleDownloadCleanedCsv();
              }}
            >
              <span>Download Cleaned CSV</span>
              <span className="export-ext">.csv</span>
            </button>
          </div>
        )}
      </div>
    ) : null;

  return (
    <div className="shell">
      <TopBar
        user={user}
        view={view}
        onNavigate={onNavigate}
        onOpenAuth={onOpenAuth}
        onSignOut={onSignOut}
        onToggleDrawer={onToggleDrawer}
        drawerOpen={drawerOpen}
        exportSlot={exportControl}
      />
      <NavDrawer
        open={drawerOpen}
        user={user}
        view={view}
        onClose={onCloseDrawer}
        onNavigate={onNavigate}
        onOpenAuth={onOpenAuth}
        onSignOut={onSignOut}
      />

      {view === "dashboard" && (
        <DashboardView
          user={user}
          sessionCount={sessions.length}
          onGetAnalysis={onGetAnalysis}
          onOpenHistory={() => onNavigate("history")}
          onOpenAuth={onOpenAuth}
        />
      )}

      {view === "history" && user && (
        <HistoryView
          sessions={sessions}
          sessionEngines={sessionEngines}
          error={error}
          onClearError={() => setError("")}
          onOpenSession={onSelectSession}
          onDeleteSession={(id) => void removeSession(id)}
          onGetAnalysis={onGetAnalysis}
        />
      )}

      {view === "profile" && user && (
        <ProfileView
          user={user}
          sessions={sessions}
          sessionEngines={sessionEngines}
          onOpenHistory={() => onNavigate("history")}
          onGetAnalysis={onGetAnalysis}
          onSignOut={onSignOut}
        />
      )}

      {view === "workspace" && user && (
        <div className="body">
          <aside className={`sidebar no-print ${sidebarOpen ? "open" : ""}`} aria-label="Analysis history">
            <div className="side-head">
              <h2>History</h2>
              <button
                className="btn small btn-grad"
                onClick={() => fileRef.current?.click()}
                disabled={uploading}
              >
                + New
              </button>
            </div>
          {sessions.length === 0 ? (
            <p className="hint pad">
              Your analyzed datasets appear here. Click any session to restore its report, charts, and chat history.
            </p>
          ) : (
            <ul className="history">
              {sessions.map((s) => {
                const eng =
                  (current?.id === s.id ? engine : undefined) || sessionEngines[s.id];
                const statusLabel = eng
                  ? formatEngineTag(eng)
                  : s.has_report
                    ? "Analyzed"
                    : "Pending";
                const statusTone = eng === "local" ? "local" : s.has_report ? "ok" : "pending";
                const timeStr = new Date(s.created_at * 1000).toLocaleString([], {
                  month: "short",
                  day: "numeric",
                  hour: "2-digit",
                  minute: "2-digit",
                });
                return (
                  <li key={s.id} className={current?.id === s.id ? "active" : ""}>
                    <button
                      className="hist-item"
                      onClick={() => void restore(s.id)}
                      aria-current={current?.id === s.id ? "true" : undefined}
                    >
                      <span className="hist-name" title={s.filename}>
                        {s.filename}
                      </span>
                      <span className="hist-meta">
                        {s.rows.toLocaleString()} rows × {s.columns} cols
                        {s.hygiene_score != null && ` · ${s.hygiene_score}/100`}
                      </span>
                      <span className="hist-sub">
                        <span className="hist-date">{timeStr}</span>
                        <span className={`hist-badge ${statusTone}`}>{statusLabel}</span>
                      </span>
                    </button>
                    <button
                      className="icon-btn"
                      title={`Delete ${s.filename}`}
                      aria-label={`Delete ${s.filename}`}
                      onClick={() => void removeSession(s.id)}
                    >
                      ×
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        <main className={`main ${current ? "wide" : ""}`} id="print-area" ref={reportAreaRef}>
          <input ref={fileRef} type="file" hidden accept=".csv,.xlsx,.xls,.json" onChange={onPick} />

          {error && (
            <div className="error no-print" role="alert">
              <span>{error}</span>
              <button type="button" className="link" onClick={() => setError("")}>
                Dismiss
              </button>
            </div>
          )}

          {!current && (
            <div
              className={`drop ${dragging ? "over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              <div className="drop-icon" aria-hidden="true">
                <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" strokeWidth="1.6">
                  <path d="M12 16V4m0 0-4 4m4-4 4 4" strokeLinecap="round" strokeLinejoin="round" />
                  <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" strokeLinecap="round" />
                </svg>
              </div>
              <h2>{uploading ? "Ingesting and profiling dataset…" : "Drop a dataset to analyze"}</h2>
              <p>
                Supports CSV, Excel (.xlsx, .xls), and JSON up to 50 MB. Kinetix cleans types, scores hygiene, renders
                diagnostic charts, and streams a full analytical report.
              </p>
              <div className="drop-actions">
                <button className="btn primary" onClick={() => fileRef.current?.click()} disabled={uploading}>
                  {uploading ? "Uploading…" : "Upload dataset"}
                </button>
              </div>
              <div className="drop-tags">
                <span>Schema &amp; Hygiene Audit</span>
                <span>Isolation Forest Anomalies</span>
                <span>Notebook &amp; PDF Export</span>
              </div>
            </div>
          )}

          {current && (
            <div className="work-grid">
              <div className="work-main">
                <div className="print-only print-banner">
                  <div className="print-brand">
                    <strong>KINETIX</strong> · Autonomous Data Analysis Report
                  </div>
                  <div className="print-meta">
                    Generated {printTime || new Date(current.created_at * 1000).toLocaleString()} · Goal: {goal}
                  </div>
                </div>

                <section className="dataset card">
                  <div className="dataset-top">
                    <div>
                      <span className="eyebrow">Active Dataset</span>
                      <h2>{current.filename}</h2>
                    </div>
                    {profile && (
                      <div className={`score-badge ${gradeTone}`} title="Data hygiene score">
                        <span className="score-num">{profile.hygiene.score}</span>
                        <span className="score-meta">
                          <strong>Grade {profile.hygiene.grade}</strong>
                          <span>Hygiene</span>
                        </span>
                      </div>
                    )}
                  </div>

                  {profile && (
                    <div className="kpi-row">
                      <div className="kpi">
                        <span className="kpi-label">Rows</span>
                        <span className="kpi-val">{profile.shape.rows.toLocaleString()}</span>
                      </div>
                      <div className="kpi">
                        <span className="kpi-label">Columns</span>
                        <span className="kpi-val">{profile.shape.columns.toLocaleString()}</span>
                      </div>
                      <div className="kpi">
                        <span className="kpi-label">Missing cells</span>
                        <span className="kpi-val">{profile.total_missing.toLocaleString()}</span>
                      </div>
                      <div className="kpi">
                        <span className="kpi-label">Duplicates</span>
                        <span className="kpi-val">{profile.duplicates.count.toLocaleString()}</span>
                      </div>
                      <div className="kpi">
                        <span className="kpi-label">Anomalies</span>
                        <span className="kpi-val">
                          {profile.anomalies.status === "ok"
                            ? (profile.anomalies.count ?? 0).toLocaleString()
                            : "n/a"}
                        </span>
                      </div>
                    </div>
                  )}
                </section>

                <div className="view-tabs no-print" role="tablist" aria-label="Dataset analysis views">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={analysisTab === "report"}
                    className={`tab-btn ${analysisTab === "report" ? "active" : ""}`}
                    onClick={() => setAnalysisTab("report")}
                  >
                    Report &amp; Analysis
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={analysisTab === "visuals"}
                    className={`tab-btn ${analysisTab === "visuals" ? "active" : ""}`}
                    onClick={() => setAnalysisTab("visuals")}
                  >
                    Visual Dashboard{charts.length > 0 ? ` (${charts.length})` : ""}
                  </button>
                  <button
                    type="button"
                    className="btn small ghost mobile-hist-btn"
                    onClick={() => setSidebarOpen((o) => !o)}
                  >
                    {sidebarOpen ? "Hide history" : "Sessions"}
                  </button>
                </div>

                <div className={analysisTab === "report" ? "tab-panel" : "tab-panel print-show-only"}>
                  <section className="goal-card card no-print">
                    <form
                      className="goal"
                      onSubmit={(e) => {
                        e.preventDefault();
                        if (!running) void runAnalysis(current.id, goal);
                      }}
                    >
                      <label className="sr-only" htmlFor="goal">
                        Analysis goal
                      </label>
                      <textarea
                        ref={goalInputRef}
                        id="goal"
                        className="auto-textarea goal-textarea"
                        rows={2}
                        value={goal}
                        onChange={(e) => setGoal(e.target.value)}
                        onKeyDown={handleGoalKeyDown}
                        maxLength={2000}
                        placeholder="Describe what you want Kinetix to investigate…"
                      />
                      <div className="goal-actions">
                        <button className="btn btn-grad" disabled={running || uploading}>
                          {running ? "Analyzing…" : report ? "Re-run analysis" : "Run analysis"}
                        </button>
                        {running && (
                          <button type="button" className="btn" onClick={() => abortRef.current?.abort()}>
                            Stop
                          </button>
                        )}
                      </div>
                    </form>
                    {!running && (
                      <div className="chip-row">
                        {QUICK_GOALS.map((g) => (
                          <button key={g} type="button" className="chip" onClick={() => setGoal(g)}>
                            {g}
                          </button>
                        ))}
                      </div>
                    )}
                  </section>

                  {fallback && (
                    <div className="notice warn" role="status">
                      <strong>Local pandas engine active.</strong> {fallback} Every statistic in the report below was
                      computed deterministically from your data.
                    </div>
                  )}

                  {(log.length > 0 || plan.length > 0) && (
                    <section className="trace no-print">
                      <button
                        type="button"
                        className="trace-toggle"
                        aria-expanded={traceOpen}
                        aria-controls="trace-body"
                        onClick={() => setTraceOpen((o) => !o)}
                      >
                        <span className={`dot ${running ? "pulse" : fallback ? "warn" : "ok"}`} />
                        <span>Agent Execution Trace</span>
                        <span className="trace-sub">
                          {running && log.length
                            ? log[log.length - 1].text
                            : `${plan.length} planned step${plan.length === 1 ? "" : "s"}${
                                log.length ? ` · ${log.length} events` : ""
                              }`}
                        </span>
                        <span className="trace-caret">{traceOpen ? "▾" : "▸"}</span>
                      </button>
                      {traceOpen && (
                        <div id="trace-body" className="trace-body">
                          {log.length > 0 && (
                            <ul className="log">
                              {log.map((l) => (
                                <li key={l.id} className={l.tone}>
                                  <span className="stage">{l.stage}</span>
                                  <span>{l.text}</span>
                                </li>
                              ))}
                            </ul>
                          )}
                          {plan.length > 0 && (
                            <ol className="plan">
                              {plan.map((s, i) => (
                                <li key={i}>
                                  <strong>{s.title}</strong>
                                  <span>{s.description}</span>
                                </li>
                              ))}
                            </ol>
                          )}
                        </div>
                      )}
                    </section>
                  )}

                  {hasContent && (
                    <section className="report card">
                      <div className="report-head">
                        <h2>Analysis report</h2>
                        <div className="report-head-actions">
                          {engine && (
                            <span className={`tag ${engine === "local" ? "local" : "ai"}`}>
                              {engine === "local" ? "Local pandas engine" : engine}
                            </span>
                          )}
                          {charts.length > 0 && (
                            <button
                              type="button"
                              className="btn small ghost no-print"
                              onClick={() => setAnalysisTab("visuals")}
                            >
                              Open Visual Dashboard →
                            </button>
                          )}
                        </div>
                      </div>
                      {report ? (
                        <Markdown text={report} />
                      ) : (
                        <p className="hint">
                          {running
                            ? "Running analytical stages and preparing report…"
                            : "No report yet."}
                        </p>
                      )}
                    </section>
                  )}
                </div>

                <div className={analysisTab === "visuals" ? "tab-panel" : "tab-panel print-show-only"}>
                  <section className="visual-dashboard">
                    <div className="section-head">
                      <div>
                        <h2>Visual Dashboard</h2>
                        <p className="hint">
                          Correlation heatmap, feature distributions, outlier boxplots, missingness, and categorical frequencies.
                        </p>
                      </div>
                      {charts.length > 0 && (
                        <span className="hint no-print">Click any chart to inspect full size</span>
                      )}
                    </div>
                    {charts.length === 0 ? (
                      <div className="empty-card card">
                        <p className="hint">
                          {running
                            ? "Rendering diagnostic charts for this dataset…"
                            : "No diagnostic charts generated yet. Run analysis to populate the Visual Dashboard."}
                        </p>
                      </div>
                    ) : (
                      <div className="chart-grid">
                        {charts.map((c) => (
                          <figure key={c.filename} className="chart-card">
                            <button
                              type="button"
                              className="chart-zoom-btn"
                              onClick={() => setZoomChart(c)}
                              aria-label={`Inspect ${c.title}`}
                            >
                              <img src={c.url} alt={c.title} loading="eager" />
                            </button>
                            <figcaption>
                              <strong>
                                {c.number}. {c.title}
                              </strong>
                              {c.description && <span>{c.description}</span>}
                            </figcaption>
                          </figure>
                        ))}
                      </div>
                    )}
                  </section>
                </div>
              </div>

              <aside className="qa qa-side card no-print" aria-label="Interactive Q&A">
                <div className="qa-head">
                  <h2>Ask Kinetix</h2>
                  <p className="hint">Ask about columns, distributions, correlations, anomalies, or report takeaways.</p>
                </div>
                <div className="messages">
                  {chat.length === 0 && (
                    <div className="qa-empty">
                      <p className="hint">Suggested questions:</p>
                      <div className="qa-suggestions">
                        {QUICK_QUESTIONS.map((q) => (
                          <button
                            key={q}
                            type="button"
                            className="chip"
                            onClick={() => void submitQuestion(q)}
                            disabled={asking}
                          >
                            {q}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                  {chat.map((m, i) => (
                    <div key={i} className={`msg ${m.role}`}>
                      <Markdown text={m.content} />
                      {m.role === "assistant" && m.engine && (
                        <span className="meta">{m.engine === "local" ? "local pandas" : m.engine}</span>
                      )}
                    </div>
                  ))}
                  {asking && (
                    <div className="msg assistant pending">
                      <span className="hint">Computing answer…</span>
                    </div>
                  )}
                  <div ref={chatEndRef} />
                </div>
                <form className="ask" onSubmit={ask}>
                  <label className="sr-only" htmlFor="qa-input">
                    Ask a question about the dataset
                  </label>
                  <textarea
                    ref={chatInputRef}
                    id="qa-input"
                    className="auto-textarea"
                    rows={1}
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={handleChatKeyDown}
                    placeholder="Ask a question about the dataset…"
                    disabled={asking}
                  />
                  <button className="btn btn-grad ask-btn" disabled={asking || !question.trim()}>
                    {asking ? "…" : "Ask"}
                  </button>
                </form>
              </aside>
            </div>
          )}
        </main>
      </div>
      )}

      {zoomChart && (
        <div
          className="modal-backdrop no-print"
          role="dialog"
          aria-modal="true"
          aria-label={zoomChart.title}
          onClick={() => setZoomChart(null)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <strong>
                {zoomChart.number}. {zoomChart.title}
              </strong>
              <button type="button" className="btn small" onClick={() => setZoomChart(null)}>
                Close
              </button>
            </div>
            <img src={zoomChart.url} alt={zoomChart.title} />
            {zoomChart.description && <p className="hint">{zoomChart.description}</p>}
          </div>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ styles */
const STYLES = `
*, *::before, *::after { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: #0f172a;
  background: #f8fafc;
  line-height: 1.55;
}
a { color: #1d4ed8; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.print-only { display: none; }

/* Auth */
.auth { min-height: 100vh; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); }
.auth-aside {
  background: #0f172a;
  background-image: linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px);
  background-size: 32px 32px;
  color: #f8fafc;
  padding: 3.5rem;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 1.5rem;
}
.auth-brand-row { display: flex; align-items: center; gap: 0.9rem; }
.brand-lg { margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.1; }
.brand-sub { font-size: 0.85rem; color: #94a3b8; letter-spacing: 0.02em; }
.aside-line { margin: 0; color: #cbd5e1; max-width: 38ch; font-size: 1.05rem; line-height: 1.6; }
.aside-facts { margin: 0; padding-left: 1.2rem; color: #94a3b8; display: grid; gap: 0.55rem; font-size: 0.92rem; }
.auth-panel {
  padding: 2.5rem 1.5rem;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f8fafc;
}
.auth-card {
  width: 100%;
  max-width: 26rem;
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 2rem;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.auth-card h2 { margin: 0 0 0.25rem; font-size: 1.4rem; letter-spacing: -0.02em; }
.auth-subtitle { margin: 0 0 1.25rem; font-size: 0.88rem; color: #64748b; }

.oauth-block { display: grid; gap: 0.75rem; margin-bottom: 1rem; }
.gsi-wrap { display: flex; justify-content: center; min-height: 42px; }
.google-btn { width: 100%; justify-content: center; gap: 0.6rem; padding: 0.6rem 1rem; font-weight: 500; border-color: #cbd5e1; }
.google-note { margin: 0; font-size: 0.78rem; color: #64748b; text-align: center; }
.divider { display: flex; align-items: center; gap: 0.75rem; color: #94a3b8; font-size: 0.78rem; }
.divider::before, .divider::after { content: ""; flex: 1; height: 1px; background: #e2e8f0; }

.form { display: grid; gap: 0.9rem; }
.form label { display: grid; gap: 0.3rem; font-size: 0.84rem; font-weight: 500; color: #334155; }
input, textarea {
  width: 100%;
  min-width: 0;
  padding: 0.58rem 0.78rem;
  font: inherit;
  font-size: 0.92rem;
  color: #0f172a;
  background: #fff;
  border: 1px solid #cbd5e1;
  border-radius: 7px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
input:focus, textarea:focus { outline: none; border-color: #2563eb; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }
.auto-textarea {
  resize: none;
  overflow-y: auto;
  line-height: 1.45;
  min-height: 2.55rem;
}
.links { display: flex; justify-content: space-between; gap: 0.75rem; flex-wrap: wrap; margin-top: 0.15rem; }

/* Buttons & feedback */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  padding: 0.52rem 0.9rem;
  font: inherit;
  font-size: 0.87rem;
  font-weight: 500;
  border-radius: 7px;
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #0f172a;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
.btn:hover:not(:disabled) { background: #f1f5f9; }
.btn:disabled { opacity: 0.55; cursor: not-allowed; }
.btn.primary { background: #1d4ed8; border-color: #1d4ed8; color: #fff; }
.btn.primary:hover:not(:disabled) { background: #1e40af; border-color: #1e40af; }
.btn.btn-grad {
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  border-color: rgba(79, 70, 229, 0.7);
  color: #fff;
  box-shadow: 0 6px 16px -8px rgba(79, 70, 229, 0.65);
  transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
}
.btn.btn-grad:hover:not(:disabled) {
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  transform: translateY(-1px);
  box-shadow: 0 10px 20px -8px rgba(79, 70, 229, 0.78);
  filter: brightness(1.05);
}
.btn.ghost { background: transparent; border-color: transparent; color: inherit; }
.btn.ghost:hover:not(:disabled) { background: rgba(148, 163, 184, 0.16); }
.btn.small { padding: 0.3rem 0.62rem; font-size: 0.8rem; }
.link { background: none; border: none; padding: 0; font: inherit; font-size: 0.84rem; color: #1d4ed8; cursor: pointer; }
.link:hover { text-decoration: underline; }
.icon-btn {
  background: none;
  border: none;
  color: #94a3b8;
  font-size: 1.05rem;
  line-height: 1;
  cursor: pointer;
  padding: 0.3rem 0.45rem;
  border-radius: 5px;
}
.icon-btn:hover { color: #b91c1c; background: #fee2e2; }

.notice { padding: 0.65rem 0.9rem; border-radius: 8px; font-size: 0.83rem; background: #f8fafc; border: 1px solid #cbd5e1; border-left: 3px solid #2563eb; color: #334155; margin-bottom: 0.75rem; }
.notice.warn { background: #fffdf7; border-color: #e2e8f0; border-left: 3px solid #d97706; color: #475569; margin-bottom: 0; }
.notice.warn strong { color: #92400e; }
.error { padding: 0.65rem 0.9rem; border-radius: 8px; font-size: 0.83rem; background: #fffafa; border: 1px solid #fecaca; border-left: 3px solid #dc2626; color: #7f1d1d; margin-bottom: 0.9rem; display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }
.hint { color: #64748b; font-size: 0.85rem; margin: 0; }
.pad { padding: 1rem; }

/* App shell */
.shell { min-height: 100vh; display: flex; flex-direction: column; }
.topbar {
  height: 3.5rem;
  background: #0f172a;
  color: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0 1.15rem;
  position: sticky;
  top: 0;
  z-index: 20;
  border-bottom: 1px solid #1e293b;
}
.topbar-left, .topbar-actions { display: flex; align-items: center; gap: 0.65rem; min-width: 0; }
.brand { display: inline-flex; align-items: center; gap: 0.55rem; font-weight: 700; font-size: 1.02rem; letter-spacing: -0.015em; }
.logo { display: block; flex: none; border-radius: 7px; }
.user-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.8rem;
  color: #cbd5e1;
  background: rgba(148, 163, 184, 0.14);
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
}
.menu { display: none; }

.export-menu { position: relative; }
.export-trigger { border: 1px solid rgba(148, 163, 184, 0.28); padding: 0.42rem 0.78rem; }
.export-trigger .caret { font-size: 0.72rem; opacity: 0.8; }
.export-popover {
  position: absolute;
  top: calc(100% + 0.4rem);
  right: 0;
  min-width: 14.5rem;
  background: #fff;
  color: #0f172a;
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  padding: 0.35rem;
  box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
  display: grid;
  gap: 0.15rem;
  z-index: 30;
}
.export-item {
  width: 100%;
  background: none;
  border: none;
  border-radius: 6px;
  padding: 0.5rem 0.65rem;
  font: inherit;
  font-size: 0.84rem;
  font-weight: 500;
  color: #0f172a;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  cursor: pointer;
  text-align: left;
}
.export-item:hover:not(:disabled) { background: #f1f5f9; }
.export-item:disabled { opacity: 0.5; cursor: not-allowed; }
.export-ext { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.72rem; color: #64748b; }

.body { flex: 1; display: flex; min-height: 0; }
.sidebar {
  width: 17.5rem;
  flex: none;
  background: linear-gradient(180deg, #fafcff 0%, #ffffff 35%);
  border-right: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
}
.side-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.9rem 1rem;
  background: linear-gradient(135deg, rgba(239, 246, 255, 0.85) 0%, rgba(238, 242, 255, 0.65) 100%);
  border-bottom: 1px solid #e2e8f0;
}
.side-head h2 { margin: 0; font-size: 0.84rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #334155; }
.history { list-style: none; margin: 0; padding: 0.55rem; display: grid; gap: 0.3rem; overflow-y: auto; }
.history li { display: flex; align-items: center; gap: 0.25rem; border-radius: 9px; border: 1px solid transparent; transition: background 0.15s ease, border-color 0.15s ease, transform 0.15s ease; }
.history li:hover { background: #f8fafc; border-color: #e2e8f0; }
.history li.active { background: linear-gradient(135deg, #eff6ff 0%, #eef2ff 100%); border-color: #c7d2fe; box-shadow: 0 2px 8px -6px rgba(37, 99, 235, 0.4); }
.hist-item {
  flex: 1;
  min-width: 0;
  background: none;
  border: none;
  text-align: left;
  padding: 0.5rem 0.6rem;
  cursor: pointer;
  display: grid;
  gap: 0.12rem;
  color: inherit;
}
.hist-name {
  font-size: 0.85rem;
  font-weight: 600;
  color: #0f172a;
  line-height: 1.3;
  overflow-wrap: anywhere;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.hist-meta { font-size: 0.74rem; color: #475569; font-variant-numeric: tabular-nums; }
.hist-sub { display: flex; align-items: center; justify-content: space-between; gap: 0.4rem; margin-top: 0.05rem; }
.hist-date { font-size: 0.71rem; color: #94a3b8; }
.hist-badge {
  font-size: 0.66rem;
  font-weight: 600;
  padding: 0.08rem 0.38rem;
  border-radius: 999px;
  border: 1px solid #e2e8f0;
  background: #f8fafc;
  color: #475569;
  flex: none;
}
.hist-badge.ok { background: #eff6ff; border-color: #bfdbfe; color: #1d4ed8; }
.hist-badge.local { background: #f8fafc; border-color: #cbd5e1; color: #334155; }
.hist-badge.pending { background: #fafafa; border-color: #e2e8f0; color: #94a3b8; }

.main { flex: 1; min-width: 0; padding: 1.5rem 2rem 3rem; max-width: 64rem; margin: 0 auto; width: 100%; }
.main.wide { max-width: 98rem; }
.work-grid { display: grid; grid-template-columns: minmax(0, 1.8fr) minmax(22rem, 1.05fr); gap: 1.5rem; align-items: start; }
.work-main { min-width: 0; display: grid; gap: 1.1rem; }
.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); }

/* Dropzone */
.drop {
  border: 1.5px dashed #cbd5e1;
  border-radius: 12px;
  background: #fff;
  padding: 4rem 2rem;
  text-align: center;
  display: grid;
  gap: 0.85rem;
  justify-items: center;
  margin-top: 1.5rem;
  transition: border-color 0.15s ease, background 0.15s ease;
}
.drop.over { border-color: #1d4ed8; background: #eff6ff; }
.drop-icon {
  width: 3.5rem;
  height: 3.5rem;
  border-radius: 999px;
  background: #eff6ff;
  display: grid;
  place-items: center;
}
.drop h2 { margin: 0; font-size: 1.25rem; letter-spacing: -0.015em; }
.drop p { margin: 0; max-width: 48ch; color: #475569; font-size: 0.93rem; }
.drop-tags { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.5rem; margin-top: 0.25rem; }
.drop-tags span {
  font-size: 0.76rem;
  color: #475569;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
}

/* Dataset header & KPIs */
.dataset {
  padding: 1.35rem;
  display: grid;
  gap: 1.1rem;
  position: relative;
  overflow: hidden;
  border-radius: 12px;
  box-shadow: 0 8px 24px -18px rgba(15, 23, 42, 0.22), 0 1px 2px rgba(15, 23, 42, 0.04);
  background: linear-gradient(180deg, rgba(239, 246, 255, 0.55) 0%, #ffffff 38%);
}
.dataset::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 3px;
  background: linear-gradient(90deg, #2563eb 0%, #6366f1 60%, #8b5cf6 100%);
}
.dataset-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
.eyebrow { display: block; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; margin-bottom: 0.2rem; }
.dataset h2 { margin: 0; font-size: 1.32rem; letter-spacing: -0.018em; word-break: break-word; color: #0f172a; }

.score-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.5rem 0.9rem;
  border-radius: 10px;
  border: 1px solid #e2e8f0;
  background: #f8fafc;
  box-shadow: 0 2px 8px -6px rgba(15, 23, 42, 0.16);
}
.score-badge.good { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-color: #86efac; color: #166534; }
.score-badge.warn { background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); border-color: #fcd34d; color: #92400e; }
.score-badge.bad { background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%); border-color: #fca5a5; color: #991b1b; }
.score-num { font-size: 1.48rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }
.score-meta { display: grid; font-size: 0.74rem; line-height: 1.2; }

.kpi-row { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.65rem; }
.kpi {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  padding: 0.65rem 0.8rem;
  display: grid;
  gap: 0.15rem;
  transition: border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
}
.kpi:hover {
  background: #fff;
  border-color: #c7d2fe;
  box-shadow: 0 4px 12px -8px rgba(37, 99, 235, 0.35);
}
.kpi-label { font-size: 0.72rem; color: #64748b; }
.kpi-val { font-size: 1rem; font-weight: 600; color: #0f172a; font-variant-numeric: tabular-nums; }

/* Goal bar */
.goal-card {
  padding: 1rem 1.1rem;
  display: grid;
  gap: 0.75rem;
  border-radius: 12px;
  box-shadow: 0 4px 16px -12px rgba(15, 23, 42, 0.18), 0 1px 2px rgba(15, 23, 42, 0.03);
}
.goal { display: flex; align-items: flex-start; gap: 0.65rem; min-width: 0; }
.goal textarea { flex: 1; min-width: 0; }
.goal-textarea { min-height: 72px; overflow-y: auto; }
.goal-actions { display: flex; align-items: center; gap: 0.45rem; flex: none; padding-top: 0.15rem; }
.chip-row { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.chip {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  color: #334155;
  font: inherit;
  font-size: 0.76rem;
  padding: 0.26rem 0.62rem;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
.chip:hover:not(:disabled) { background: #eff6ff; border-color: #bfdbfe; color: #1e40af; }

/* Execution trace */
.trace {
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  background: #fff;
  overflow: hidden;
  box-shadow: 0 4px 16px -14px rgba(15, 23, 42, 0.2), 0 1px 2px rgba(15, 23, 42, 0.03);
}
.trace-toggle {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 0.6rem;
  padding: 0.78rem 1rem;
  background: none;
  border: none;
  font: inherit;
  font-size: 0.86rem;
  font-weight: 600;
  color: #0f172a;
  cursor: pointer;
  text-align: left;
}
.trace-toggle:hover { background: #f8fafc; }
.dot { width: 8px; height: 8px; border-radius: 999px; background: #64748b; flex: none; }
.dot.ok { background: #16a34a; }
.dot.warn { background: #d97706; }
.dot.pulse { background: #2563eb; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2); }
.trace-sub { color: #64748b; font-size: 0.8rem; font-weight: 400; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.trace-caret { margin-left: auto; color: #64748b; }
.trace-body { padding: 0.9rem 1.05rem 1.05rem; border-top: 1px solid #e2e8f0; display: grid; gap: 0.9rem; background: #f8fafc; }
.log { list-style: none; margin: 0; padding: 0; display: grid; gap: 0.3rem; font-size: 0.82rem; }
.log li { display: flex; gap: 0.55rem; align-items: baseline; }
.stage { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.72rem; color: #64748b; min-width: 4.5rem; text-transform: uppercase; }
.log .ok .stage { color: #15803d; }
.log .warn .stage { color: #b45309; }
.plan { margin: 0; padding-left: 1.25rem; display: grid; gap: 0.45rem; font-size: 0.85rem; }
.plan li strong { display: block; }
.plan li span { color: #475569; font-size: 0.81rem; }

/* Report */
.report {
  padding: 1.6rem;
  border-radius: 12px;
  box-shadow: 0 8px 24px -18px rgba(15, 23, 42, 0.2), 0 1px 2px rgba(15, 23, 42, 0.03);
}
.report-head { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; margin-bottom: 1.1rem; padding-bottom: 0.8rem; border-bottom: 1px solid #e2e8f0; }
.report-head h2 { margin: 0; font-size: 1.18rem; letter-spacing: -0.015em; }
.tag { font-size: 0.74rem; font-weight: 500; padding: 0.2rem 0.6rem; border-radius: 999px; background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; }
.tag.ai { background: #eff6ff; color: #1e40af; border-color: #bfdbfe; }
.tag.local { background: #f8fafc; color: #334155; }

.md { font-size: 0.93rem; color: #1e293b; overflow-wrap: anywhere; }
.md > :first-child { margin-top: 0; }
.md h1, .md h2, .md h3 { color: #0f172a; letter-spacing: -0.01em; }
.md h2 { font-size: 1.12rem; margin: 1.45rem 0 0.5rem; padding-bottom: 0.3rem; border-bottom: 1px solid #f1f5f9; }
.md h3 { font-size: 0.96rem; margin: 1.05rem 0 0.35rem; }
.md p, .md ul, .md ol { margin: 0.5rem 0; }
.md ul, .md ol { padding-left: 1.35rem; }
.md li + li { margin-top: 0.25rem; }
.md code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.83em; background: #f1f5f9; color: #0f172a; padding: 0.1rem 0.35rem; border-radius: 4px; }
.md table { width: 100%; border-collapse: collapse; margin: 0.8rem 0; font-size: 0.82rem; display: block; overflow-x: auto; font-variant-numeric: tabular-nums; }
.md th, .md td { border: 1px solid #e2e8f0; padding: 0.42rem 0.65rem; text-align: left; }
.md th { background: #f8fafc; font-weight: 600; color: #0f172a; }

/* Charts */
.charts { display: grid; gap: 0.9rem; min-width: 0; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.75rem; }
.section-head h2 { margin: 0; font-size: 1.12rem; letter-spacing: -0.01em; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr)); gap: 1.1rem; }
.chart-card { margin: 0; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; min-width: 0; }
.chart-zoom-btn { border: none; padding: 0.85rem; margin: 0; background: #fff; cursor: zoom-in; display: flex; align-items: center; justify-content: center; width: 100%; min-width: 0; }
.chart-card img { width: 100%; max-width: 100%; max-height: 24rem; object-fit: contain; height: auto; display: block; background: #fff; }
.chart-card figcaption { padding: 0.7rem 0.9rem; display: grid; gap: 0.2rem; border-top: 1px solid #f1f5f9; }
.chart-card figcaption strong { font-size: 0.86rem; color: #0f172a; }
.chart-card figcaption span { font-size: 0.79rem; color: #64748b; }

/* Side Q&A */
.qa-side {
  position: sticky;
  top: 4.5rem;
  max-height: calc(100vh - 5.5rem);
  padding: 0;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  min-width: 0;
  border-radius: 12px;
  box-shadow: 0 10px 28px -20px rgba(15, 23, 42, 0.26), 0 1px 2px rgba(15, 23, 42, 0.04);
}
.qa-head {
  padding: 1rem 1.15rem 0.9rem;
  background: linear-gradient(135deg, rgba(239, 246, 255, 0.9) 0%, rgba(238, 242, 255, 0.7) 100%);
  border-bottom: 1px solid #e2e8f0;
}
.qa-head h2 { margin: 0 0 0.2rem; font-size: 1.05rem; letter-spacing: -0.01em; color: #0f172a; }
.messages {
  flex: 1;
  min-height: 14rem;
  max-height: 30rem;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
  padding: 1rem 1.1rem;
  background: #fcfdff;
}
.qa-empty { display: grid; gap: 0.55rem; }
.qa-suggestions { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.msg { max-width: 92%; padding: 0.65rem 0.88rem; border-radius: 12px; font-size: 0.86rem; line-height: 1.5; }
.msg .md { font-size: 0.85rem; }
.msg .md table { font-size: 0.76rem; margin: 0.45rem 0; }
.msg.user {
  align-self: flex-end;
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  color: #fff;
  border-bottom-right-radius: 4px;
  box-shadow: 0 6px 14px -8px rgba(79, 70, 229, 0.55);
}
.msg.user .md { color: #fff; }
.msg.user code { background: rgba(255, 255, 255, 0.2); color: #fff; }
.msg.assistant {
  align-self: flex-start;
  background: #fff;
  border: 1px solid #e2e8f0;
  color: #0f172a;
  border-bottom-left-radius: 4px;
  box-shadow: 0 2px 8px -6px rgba(15, 23, 42, 0.14);
}
.msg .meta { display: block; margin-top: 0.35rem; font-size: 0.69rem; color: #64748b; }
.ask {
  display: flex;
  align-items: flex-end;
  gap: 0.55rem;
  min-width: 0;
  padding: 0.8rem 1rem;
  background: #fff;
  border-top: 1px solid #e2e8f0;
}
.ask textarea { flex: 1; min-width: 0; }
.ask .ask-btn { flex: none; height: 2.55rem; padding: 0 1.05rem; }

/* Chart modal */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.6);
  display: grid;
  place-items: center;
  padding: 1.5rem;
  z-index: 50;
}
.modal-card {
  background: #fff;
  border-radius: 12px;
  max-width: 64rem;
  width: 100%;
  max-height: 90vh;
  overflow: auto;
  padding: 1rem 1.25rem 1.25rem;
  display: grid;
  gap: 0.75rem;
}
.modal-head { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.modal-card img { width: 100%; height: auto; display: block; border: 1px solid #e2e8f0; border-radius: 8px; }

@media (max-width: 1120px) {
  .work-grid { grid-template-columns: minmax(0, 1fr); }
  .qa-side { position: static; max-height: none; }
}

@media (max-width: 820px) {
  .auth { grid-template-columns: 1fr; }
  .auth-aside { padding: 2rem 1.5rem; }
  .menu { display: inline-flex; }
  .user-pill { display: none; }
  .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .sidebar {
    position: fixed;
    top: 3.5rem;
    bottom: 0;
    left: 0;
    z-index: 15;
    transform: translateX(-100%);
    transition: transform 0.18s ease;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.15);
  }
  .sidebar.open { transform: translateX(0); }
  .main { padding: 1.25rem 1rem 2.5rem; }
  .goal { flex-direction: column; align-items: stretch; }
  .goal-actions { justify-content: flex-end; }
  .top-nav { display: none; }
  .mobile-hist-btn { display: inline-flex; margin-left: auto; }
  .step-grid { grid-template-columns: 1fr; }
  .feature-grid { grid-template-columns: 1fr; }
  .profile-stats { grid-template-columns: 1fr; }
}

/* Added shell, navigation, dashboard, history, profile, and Visual Dashboard styles */
.auth-back { display: inline-block; margin-bottom: 0.75rem; font-size: 0.82rem; }
.brand-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  background: none;
  border: none;
  color: inherit;
  font: inherit;
  font-weight: 700;
  font-size: 1.02rem;
  letter-spacing: -0.015em;
  cursor: pointer;
  padding: 0;
}
.menu-btn { padding: 0.35rem 0.5rem; }
.top-nav { display: inline-flex; align-items: center; gap: 0.2rem; margin-left: 0.65rem; }
.nav-link {
  background: none;
  border: none;
  color: #cbd5e1;
  font: inherit;
  font-size: 0.84rem;
  font-weight: 500;
  padding: 0.35rem 0.68rem;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}
.nav-link:hover { color: #fff; background: rgba(148, 163, 184, 0.14); }
.nav-link.active { color: #fff; background: rgba(59, 130, 246, 0.26); }

.drawer-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.45);
  z-index: 40;
  display: flex;
}
.nav-drawer {
  width: 17.5rem;
  max-width: 85vw;
  background: #fff;
  height: 100%;
  display: flex;
  flex-direction: column;
  padding: 1rem;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.2);
}
.drawer-head { display: flex; align-items: center; justify-content: space-between; padding-bottom: 0.85rem; border-bottom: 1px solid #e2e8f0; }
.drawer-links { display: grid; gap: 0.25rem; padding: 0.9rem 0; flex: 1; align-content: start; }
.drawer-item {
  width: 100%;
  text-align: left;
  background: none;
  border: none;
  border-radius: 7px;
  padding: 0.6rem 0.75rem;
  font: inherit;
  font-size: 0.9rem;
  font-weight: 500;
  color: #334155;
  cursor: pointer;
}
.drawer-item:hover { background: #f1f5f9; color: #0f172a; }
.drawer-item.active { background: #eff6ff; color: #1d4ed8; font-weight: 600; }
.drawer-foot { border-top: 1px solid #e2e8f0; padding-top: 0.9rem; display: grid; gap: 0.65rem; }
.drawer-user { display: grid; gap: 0.1rem; font-size: 0.82rem; }
.drawer-user span { color: #64748b; }
.drawer-auth { display: grid; gap: 0.5rem; }

/* Landing Dashboard */
.dash-page {
  max-width: 72rem;
  width: 100%;
  margin: 0 auto;
  padding: 2.75rem 1.5rem 4rem;
  display: grid;
  gap: 2.75rem;
}
.dash-hero {
  position: relative;
  overflow: hidden;
  border-radius: 16px;
  padding: clamp(2.4rem, 5vw, 3.75rem) clamp(1.6rem, 4vw, 3.25rem);
  border: 1px solid rgba(148, 163, 184, 0.25);
  background-color: #0b1224;
  background-image:
    radial-gradient(60rem 28rem at 85% -10%, rgba(99, 102, 241, 0.28), transparent 60%),
    radial-gradient(45rem 26rem at 12% 110%, rgba(37, 99, 235, 0.24), transparent 62%),
    linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px);
  background-size: auto, auto, 36px 36px, 36px 36px;
  box-shadow: 0 20px 45px -24px rgba(15, 23, 42, 0.55), 0 4px 14px rgba(15, 23, 42, 0.14);
}
.dash-hero-content {
  position: relative;
  z-index: 1;
  display: grid;
  gap: 1.15rem;
  justify-items: start;
  max-width: 48rem;
}
.dash-eyebrow {
  font-size: 0.74rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: #bfdbfe;
  background: rgba(59, 130, 246, 0.14);
  border: 1px solid rgba(147, 197, 253, 0.28);
  padding: 0.26rem 0.72rem;
  border-radius: 999px;
}
.dash-hero h1 {
  margin: 0;
  font-size: clamp(1.85rem, 3.6vw, 2.75rem);
  letter-spacing: -0.028em;
  line-height: 1.16;
  color: #f8fafc;
  display: grid;
  gap: 0.1rem;
}
.dash-h1-prefix {
  color: #cbd5e1;
  font-weight: 600;
  font-size: 0.52em;
  letter-spacing: 0.01em;
}
.tw-line {
  display: inline-flex;
  align-items: center;
  min-height: 1.2em;
  flex-wrap: wrap;
}
.tw-text {
  background: linear-gradient(100deg, #93c5fd 0%, #c4b5fd 55%, #e0e7ff 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.tw-cursor {
  display: inline-block;
  width: 2.5px;
  height: 0.92em;
  margin-left: 0.12em;
  border-radius: 2px;
  background: #93c5fd;
  animation: tw-blink 0.95s steps(1, end) infinite;
}
@keyframes tw-blink {
  0%, 49% { opacity: 1; }
  50%, 100% { opacity: 0; }
}
.dash-h1-sub {
  color: #f1f5f9;
  font-weight: 600;
  font-size: 0.7em;
  letter-spacing: -0.02em;
}
.dash-lead {
  margin: 0;
  font-size: 1rem;
  color: #cbd5e1;
  max-width: 56ch;
  line-height: 1.65;
}
.dash-cta-row { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 0.35rem; }
.dash-cta {
  padding: 0.68rem 1.35rem;
  font-size: 0.94rem;
  font-weight: 600;
  border: 1px solid rgba(147, 197, 253, 0.35);
  color: #fff;
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  box-shadow: 0 8px 20px -8px rgba(79, 70, 229, 0.65);
  transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
}
.dash-cta:hover:not(:disabled) {
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  transform: translateY(-2px);
  box-shadow: 0 12px 26px -8px rgba(79, 70, 229, 0.8);
  filter: brightness(1.06);
}
.dash-secondary {
  padding: 0.68rem 1.15rem;
  font-size: 0.92rem;
  color: #e2e8f0;
  background: rgba(148, 163, 184, 0.1);
  border-color: rgba(148, 163, 184, 0.3);
  transition: background 0.16s ease, border-color 0.16s ease;
}
.dash-secondary:hover:not(:disabled) {
  background: rgba(148, 163, 184, 0.2);
  border-color: rgba(203, 213, 225, 0.45);
}

.dash-section { display: grid; gap: 1.35rem; }
.dash-surface {
  background: linear-gradient(180deg, #f6f8fc 0%, #eef2f9 100%);
  border: 1px solid #e2e8f0;
  border-radius: 16px;
  padding: clamp(1.35rem, 3vw, 2rem);
}
.dash-section-head h2 { margin: 0 0 0.2rem; font-size: 1.3rem; letter-spacing: -0.018em; color: #0f172a; }

/* Animated 4-step connected pathway */
.pathway {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
  position: relative;
}
.pathway::before {
  content: "";
  position: absolute;
  top: 1.35rem;
  left: 2rem;
  right: 2rem;
  height: 2px;
  background: linear-gradient(90deg, #2563eb 0%, #6366f1 55%, #94a3b8 100%);
  opacity: 0.35;
  pointer-events: none;
}
.pathway-step {
  position: relative;
  display: grid;
  gap: 0.75rem;
  align-content: start;
  opacity: 0;
  transform: translateY(16px);
  transition: opacity 0.5s ease, transform 0.5s ease;
}
.pathway-step.in-view {
  opacity: 1;
  transform: translateY(0);
}
.pathway-marker {
  position: relative;
  z-index: 1;
  width: 2.7rem;
  height: 2.7rem;
  border-radius: 999px;
  background: linear-gradient(135deg, #1d4ed8 0%, #4f46e5 100%);
  color: #fff;
  display: grid;
  place-items: center;
  box-shadow: 0 0 0 5px #f8fafc, 0 6px 14px -6px rgba(37, 99, 235, 0.55);
}
.pathway-num {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.pathway-card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 11px;
  padding: 1.15rem;
  display: grid;
  gap: 0.5rem;
  height: 100%;
  transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
}
.pathway-card:hover {
  border-color: #cbd5e1;
  transform: translateY(-2px);
  box-shadow: 0 10px 24px -16px rgba(15, 23, 42, 0.25);
}
.pathway-card-head { display: grid; gap: 0.25rem; }
.pathway-card h3 { margin: 0; font-size: 0.96rem; color: #0f172a; line-height: 1.3; }
.pathway-meta {
  font-size: 0.72rem;
  font-weight: 600;
  color: #4338ca;
  background: #eef2ff;
  border: 1px solid #e0e7ff;
  border-radius: 999px;
  padding: 0.14rem 0.5rem;
  justify-self: start;
}
.pathway-card p { margin: 0; font-size: 0.83rem; color: #475569; line-height: 1.55; }

/* Why Kinetix is different comparison grid */
.compare-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem;
}
.compare-card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 1.25rem;
  display: grid;
  gap: 0.9rem;
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}
.compare-card:hover {
  transform: translateY(-3px);
  border-color: #c7d2fe;
  box-shadow: 0 14px 28px -18px rgba(30, 64, 175, 0.28);
}
.compare-head { display: flex; align-items: center; gap: 0.75rem; }
.compare-icon {
  width: 2.3rem;
  height: 2.3rem;
  border-radius: 9px;
  flex: none;
  display: grid;
  place-items: center;
  color: #fff;
  background: linear-gradient(135deg, #2563eb 0%, #6366f1 100%);
  box-shadow: 0 6px 14px -6px rgba(79, 70, 229, 0.5);
}
.compare-head h3 { margin: 0; font-size: 0.98rem; color: #0f172a; }
.compare-rows { display: grid; gap: 0.55rem; }
.compare-row {
  padding: 0.6rem 0.75rem;
  border-radius: 8px;
  display: grid;
  gap: 0.18rem;
}
.compare-row.is-kinetix {
  background: #f0f7ff;
  border: 1px solid #dbeafe;
}
.compare-row.is-other {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
}
.compare-label {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.compare-row.is-kinetix .compare-label { color: #1d4ed8; }
.compare-row.is-other .compare-label { color: #64748b; }
.compare-row p { margin: 0; font-size: 0.82rem; color: #334155; line-height: 1.45; }
.compare-row.is-other p { color: #64748b; }

@media (max-width: 980px) {
  .pathway {
    grid-template-columns: 1fr;
    gap: 0.9rem;
  }
  .pathway::before {
    top: 1.35rem;
    bottom: 1.35rem;
    left: 1.3rem;
    right: auto;
    width: 2px;
    height: auto;
    background: linear-gradient(180deg, #2563eb 0%, #6366f1 55%, #94a3b8 100%);
  }
  .pathway-step {
    grid-template-columns: auto minmax(0, 1fr);
    align-items: start;
    gap: 0.9rem;
  }
  .compare-grid {
    grid-template-columns: 1fr;
  }
}

@media (prefers-reduced-motion: reduce) {
  .tw-cursor { animation: none; }
  .pathway-step { opacity: 1; transform: none; transition: none; }
  .dash-cta, .pathway-card, .compare-card { transition: none; }
}

/* History & Profile pages */
.page-container { max-width: 72rem; width: 100%; margin: 0 auto; padding: 2rem 1.5rem 3.5rem; display: grid; gap: 1.4rem; }
.page-container.narrow { max-width: 50rem; }
.page-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
.page-hero-head {
  padding: 1.4rem 1.6rem;
  border-radius: 14px;
  border: 1px solid #e2e8f0;
  background:
    radial-gradient(36rem 18rem at 92% -20%, rgba(99, 102, 241, 0.12), transparent 62%),
    radial-gradient(30rem 16rem at 8% 120%, rgba(37, 99, 235, 0.09), transparent 62%),
    linear-gradient(135deg, #ffffff 0%, #f6f8fc 100%);
  box-shadow: 0 8px 24px -20px rgba(15, 23, 42, 0.25);
}
.page-head h1 { margin: 0 0 0.2rem; font-size: 1.65rem; letter-spacing: -0.02em; color: #0f172a; }
.history-toolbar { max-width: 24rem; }
.history-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(19rem, 1fr)); gap: 1.1rem; }
.history-card {
  padding: 1.2rem 1.25rem;
  display: grid;
  gap: 0.55rem;
  border-radius: 12px;
  border: 1px solid rgba(203, 213, 225, 0.78);
  background: linear-gradient(180deg, #ffffff 0%, #fafcff 100%);
  box-shadow: 0 4px 16px -14px rgba(15, 23, 42, 0.25);
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}
.history-card:hover {
  transform: translateY(-2px);
  border-color: #c7d2fe;
  box-shadow: 0 14px 26px -18px rgba(37, 99, 235, 0.35);
}
.history-card-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.65rem; }
.history-card-top h3 { margin: 0; font-size: 0.96rem; font-weight: 600; color: #0f172a; overflow-wrap: anywhere; line-height: 1.32; }
.history-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; }
.hygiene-pill {
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.1rem 0.46rem;
  border-radius: 999px;
  border: 1px solid #e2e8f0;
  font-variant-numeric: tabular-nums;
}
.hygiene-pill.grade-a { background: #ecfdf5; border-color: #a7f3d0; color: #047857; }
.hygiene-pill.grade-b { background: #f0fdf4; border-color: #bbf7d0; color: #15803d; }
.hygiene-pill.grade-c { background: #fffbeb; border-color: #fde68a; color: #b45309; }
.hygiene-pill.grade-d { background: #fff7ed; border-color: #fed7aa; color: #c2410c; }
.hygiene-pill.grade-f { background: #fef2f2; border-color: #fecaca; color: #b91c1c; }
.history-card p { margin: 0; }
.history-card-actions { display: flex; align-items: center; gap: 0.5rem; margin-top: 0.35rem; }
.btn.danger { color: #b91c1c; }
.btn.danger:hover:not(:disabled) { background: #fee2e2; }
.empty-card { padding: 2.25rem 1.5rem; text-align: center; display: grid; gap: 0.75rem; justify-items: center; border-radius: 12px; }
.empty-card h2 { margin: 0; font-size: 1.15rem; }

.profile-card {
  padding: 1.65rem;
  display: grid;
  gap: 1.5rem;
  border-radius: 14px;
  box-shadow: 0 10px 28px -20px rgba(15, 23, 42, 0.25);
}
.profile-hero {
  padding: 1.3rem 1.4rem;
  border-radius: 12px;
  border: 1px solid #dbeafe;
  background:
    radial-gradient(28rem 14rem at 92% 0%, rgba(99, 102, 241, 0.14), transparent 65%),
    linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%);
}
.profile-identity { display: flex; align-items: center; gap: 1.15rem; flex-wrap: wrap; }
.profile-identity h2 { margin: 0 0 0.15rem; font-size: 1.32rem; color: #0f172a; }
.profile-identity p { margin: 0 0 0.5rem; }
.avatar {
  width: 3.75rem;
  height: 3.75rem;
  border-radius: 999px;
  background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
  color: #f8fafc;
  display: grid;
  place-items: center;
  font-size: 1.4rem;
  font-weight: 700;
  flex: none;
  box-shadow: 0 8px 18px -8px rgba(79, 70, 229, 0.65);
}
.provider-badge {
  display: inline-flex;
  align-items: center;
  font-size: 0.72rem;
  font-weight: 600;
  padding: 0.18rem 0.6rem;
  border-radius: 999px;
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #334155;
}
.provider-badge.google { background: #eff6ff; border-color: #bfdbfe; color: #1d4ed8; }
.profile-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; }
.profile-stat-card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 0.85rem 1rem;
  display: grid;
  gap: 0.25rem;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
.profile-stat-card:hover {
  border-color: #c7d2fe;
  box-shadow: 0 6px 14px -10px rgba(37, 99, 235, 0.35);
}
.kpi-val-sm { font-size: 0.88rem; }
.profile-actions { display: flex; flex-wrap: wrap; gap: 0.65rem; padding-top: 0.25rem; border-top: 1px solid #f1f5f9; }

/* Analysis tabs & Visual Dashboard (#F6F8FC surface) */
.view-tabs {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem;
  background: linear-gradient(135deg, #f1f5f9 0%, #eef2f9 100%);
  border: 1px solid #e2e8f0;
  border-radius: 999px;
  width: fit-content;
  max-width: 100%;
}
.tab-btn {
  background: none;
  border: 1px solid transparent;
  color: #475569;
  font: inherit;
  font-size: 0.84rem;
  font-weight: 500;
  padding: 0.44rem 1rem;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}
.tab-btn:hover { color: #0f172a; }
.tab-btn.active {
  background: #fff;
  color: #1d4ed8;
  font-weight: 600;
  border-color: #dbeafe;
  box-shadow: 0 2px 8px -4px rgba(37, 99, 235, 0.28);
}
.mobile-hist-btn { display: none; }
.tab-panel { display: grid; gap: 1.1rem; min-width: 0; }
.print-show-only { display: none; }
.report-head-actions { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }

.visual-dashboard {
  background: #f6f8fc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 1.25rem;
  display: grid;
  gap: 1.1rem;
  min-width: 0;
}

@media (max-width: 1024px) {
  .step-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .feature-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media print {
  @page { margin: 14mm 12mm; size: auto; }
  .no-print { display: none !important; }
  .print-only { display: block !important; }
  .print-show-only { display: grid !important; }
  body, .shell, .body, .main, .work-main { background: #fff !important; display: block !important; overflow: visible !important; height: auto !important; }
  .main, .main.wide { max-width: none !important; padding: 0 !important; margin: 0 !important; }
  .work-grid { display: block !important; }
  .print-banner { border-bottom: 2px solid #0f172a; padding-bottom: 0.5rem; margin-bottom: 1rem; }
  .print-brand { font-size: 1rem; color: #0f172a; }
  .print-meta { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }
  .card { border: 1px solid #cbd5e1 !important; box-shadow: none !important; }
  .notice.warn { margin-bottom: 0.75rem; break-inside: avoid; }
  .dataset { margin-bottom: 1rem; break-inside: avoid; }
  .kpi-row { grid-template-columns: repeat(5, minmax(0, 1fr)) !important; }
  .report { border: none !important; padding: 0 !important; margin-bottom: 1.25rem; break-inside: auto !important; }
  .report-head { border-bottom: 1px solid #cbd5e1; }
  .md h2, .md h3 { break-after: avoid; page-break-after: avoid; }
  .md table { display: table !important; width: 100% !important; overflow: visible !important; table-layout: auto; font-size: 0.76rem; }
  .md tr { break-inside: avoid; page-break-inside: avoid; }
  .visual-dashboard { background: #fff !important; border: none !important; padding: 0 !important; margin-top: 1rem; }
  .visual-dashboard .section-head { break-after: avoid; page-break-after: avoid; }
  .chart-grid { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 0.8rem !important; }
  .chart-card { break-inside: avoid; page-break-inside: avoid; }
  .chart-zoom-btn { padding: 0.45rem; }
  .chart-card img { max-width: 100%; max-height: 250px; object-fit: contain; break-inside: avoid; page-break-inside: avoid; }
}
`;
