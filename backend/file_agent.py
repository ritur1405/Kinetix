"""
file_agent.py - ingestion, profiling, hygiene scoring, anomaly detection, charts.

Responsibilities
- Load .csv / .xlsx / .xls / .json uploads into a DataFrame and normalise them once.
- Build a rich, JSON-safe profile (shape, dtypes, info, missing, duplicates, skew,
    categorical values, describe, Isolation Forest anomalies, hygiene score).
- Produce `compact_metadata()` - a small summary that is safe to put in LLM prompts.
- Render up to 5 diagnostic charts, numbered 1..N sequentially (omitted charts never
    leave gaps in the numbering).

Nothing here talks to an LLM, so it keeps working when the provider is down.
"""
from __future__ import annotations

import io
import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend - must be set before pyplot is ever imported

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.ensemble import IsolationForest

logger = logging.getLogger("kinetix.file_agent")

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}
MAX_ROWS_FOR_CHARTS = 20_000
MAX_ROWS_FOR_ISOLATION_FIT = 50_000
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}

BRAND = "#1E40AF"
ACCENT = "#D97706"
SOFT = "#DBEAFE"


class DataLoadError(Exception):
    """Raised when an upload cannot be turned into a usable DataFrame."""


# --------------------------------------------------------------------------- helpers
def _safe(value: Any) -> Any:
    """Convert numpy / pandas scalars to plain JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if _is_numeric(df[c])]


def _datetime_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _categorical_columns(df: pd.DataFrame) -> List[str]:
    num, dt = set(_numeric_columns(df)), set(_datetime_columns(df))
    return [c for c in df.columns if c not in num and c not in dt]


def _nunique(series: pd.Series) -> int:
    try:
        return int(series.nunique(dropna=True))
    except TypeError:  # unhashable cells (lists / dicts from JSON)
        return int(series.astype(str).nunique())


def _numeric_frame(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame:
    cols = _numeric_columns(df)
    if not cols:
        return pd.DataFrame()
    num = df[cols].replace([np.inf, -np.inf], np.nan)
    keep = [c for c in num.columns if num[c].nunique(dropna=True) > 1]
    return num[keep[:max_cols]]


# --------------------------------------------------------------------------- loading
def load_dataframe(content: bytes, filename: str) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"Unsupported file type '{ext or 'unknown'}'. Upload a .csv, .xlsx or .json file.")
    if not content:
        raise DataLoadError("The uploaded file is empty.")

    try:
        if ext == ".csv":
            df = _read_csv(content)
        elif ext in {".xlsx", ".xls"}:
            try:
                df = pd.read_excel(io.BytesIO(content))
            except ImportError as exc:
                raise DataLoadError("Reading Excel files needs 'openpyxl' (pip install openpyxl).") from exc
        else:
            df = _read_json(content)
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"Could not parse {filename}: {exc}") from exc

    if df is None or df.shape[1] == 0 or df.dropna(how="all").empty:
        raise DataLoadError("The file was parsed but contains no data rows.")
    return df


def _read_csv(content: bytes) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.ParserError:
            return pd.read_csv(io.BytesIO(content), encoding=encoding, sep=None, engine="python")
    raise DataLoadError(f"Could not decode the CSV file: {last_error}")


def _read_json(content: bytes) -> pd.DataFrame:
    try:
        return pd.read_json(io.BytesIO(content))
    except ValueError:
        data = json.loads(content.decode("utf-8-sig"))
        if isinstance(data, dict):
            lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            data = lists[0] if lists else [data]
        return pd.json_normalize(data)


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Normalise once at upload so sessions never need re-cleaning."""
    notes: List[str] = []
    df = df.copy()

    seen: Dict[str, int] = {}
    names: List[str] = []
    for i, col in enumerate(df.columns):
        name = re.sub(r"\s+", " ", str(col)).strip() or f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    if names != [str(c) for c in df.columns]:
        notes.append("Normalised column names (trimmed whitespace, de-duplicated).")
    df.columns = names

    before = df.shape
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.shape != before:
        notes.append(f"Dropped fully empty rows/columns ({before[0] - df.shape[0]} rows, {before[1] - df.shape[1]} columns).")

    for col in list(df.columns):
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        text = series.astype("string").str.strip()
        text = text.mask(text.str.lower().isin(NULL_TOKENS), pd.NA)
        non_null = int(text.notna().sum())
        if non_null == 0:
            df[col] = np.nan
            continue

        numeric = pd.to_numeric(text.str.replace(r"[,\s$€£₹%]", "", regex=True), errors="coerce")
        if numeric.notna().sum() / non_null >= 0.9:
            df[col] = numeric
            notes.append(f"Converted '{col}' to numeric.")
            continue

        if re.search(r"date|time|timestamp|_at$|_on$", str(col), re.I):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(text, errors="coerce")
            if parsed.notna().sum() / non_null >= 0.9:
                df[col] = parsed
                notes.append(f"Parsed '{col}' as datetime.")
                continue

        df[col] = text.astype(object).where(text.notna(), np.nan)

    return df.reset_index(drop=True), notes


# --------------------------------------------------------------------------- profiling
def detect_anomalies(df: pd.DataFrame) -> Dict[str, Any]:
    """Isolation Forest over numeric columns, plus a cheap per-column IQR count."""
    result: Dict[str, Any] = {
        "method": "IsolationForest",
        "status": "ok",
        "analyzed_columns": [],
        "count": 0,
        "pct": 0.0,
        "top_rows": [],
        "iqr_outliers": {},
    }
    num = _numeric_frame(df, max_cols=50)
    result["analyzed_columns"] = list(num.columns)

    iqr: Dict[str, int] = {}
    for col in num.columns:
        s = num[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        spread = q3 - q1
        if spread == 0:
            continue
        n_out = int(((s < q1 - 1.5 * spread) | (s > q3 + 1.5 * spread)).sum())
        if n_out:
            iqr[col] = n_out
    result["iqr_outliers"] = dict(sorted(iqr.items(), key=lambda kv: kv[1], reverse=True)[:15])

    if num.shape[1] == 0:
        result.update(status="skipped", reason="No numeric columns with variance.")
        return result
    if len(df) < 20:
        result.update(status="skipped", reason="Fewer than 20 rows - too small for Isolation Forest.")
        return result

    try:
        X = num.fillna(num.median()).fillna(0.0)
        fit_X = X.sample(MAX_ROWS_FOR_ISOLATION_FIT, random_state=42) if len(X) > MAX_ROWS_FOR_ISOLATION_FIT else X
        model = IsolationForest(n_estimators=100, contamination="auto", random_state=42, n_jobs=1)
        model.fit(fit_X)
        flagged = model.predict(X) == -1
        scores = model.score_samples(X)
        count = int(flagged.sum())
        result["count"] = count
        result["pct"] = round(count / len(X) * 100, 3)

        idx = np.where(flagged)[0]
        worst = idx[np.argsort(scores[idx])][:5]
        shown = list(num.columns)[:6]
        result["top_rows"] = [
            {
                "row_index": int(df.index[i]),
                "score": round(float(scores[i]), 4),
                "values": {c: _safe(df.iloc[i][c]) for c in shown},
            }
            for i in worst
        ]
    except Exception as exc:
        logger.exception("Isolation Forest failed")
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return result


def compute_hygiene_score(profile: Dict[str, Any]) -> Dict[str, Any]:
    """0-100 score; each penalty is capped so no single issue can zero the score."""
    cols = max(profile["shape"]["columns"], 1)
    numeric_count = max(len(profile["numeric_columns"]), 1)
    skewed = [c for c, v in profile["skewness"].items() if v is not None and abs(v) > 2]

    penalties = {
        "missing_values": min(40.0, profile["missing_pct_overall"] * 1.5),
        "duplicate_rows": min(20.0, profile["duplicates"]["pct"]),
        "anomalies": min(20.0, float(profile["anomalies"].get("pct") or 0.0)),
        "constant_columns": min(10.0, len(profile["constant_columns"]) / cols * 50),
        "heavy_skew": min(10.0, len(skewed) / numeric_count * 10),
    }
    score = round(max(0.0, 100.0 - sum(penalties.values())), 1)
    grade = "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 70 else "D" if score >= 60 else "F"
    return {
        "score": score,
        "grade": grade,
        "penalties": {k: round(v, 2) for k, v in penalties.items()},
        "skewed_columns": skewed,
    }


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    rows, cols = df.shape
    numeric, datetimes, categorical = _numeric_columns(df), _datetime_columns(df), _categorical_columns(df)

    buf = io.StringIO()
    df.info(buf=buf)
    info_text = buf.getvalue()[:4000]

    missing_counts = df.isna().sum()
    total_cells = max(rows * cols, 1)
    missing = {
        str(c): {"count": int(n), "pct": round(n / max(rows, 1) * 100, 3)}
        for c, n in missing_counts.items()
        if n > 0
    }

    try:
        dup_count = int(df.duplicated().sum())
    except TypeError:
        dup_count = int(df.astype(str).duplicated().sum())

    skew: Dict[str, Optional[float]] = {}
    for c in numeric:
        s = df[c].replace([np.inf, -np.inf], np.nan).dropna()
        skew[c] = _safe(s.skew()) if len(s) > 2 and s.nunique() > 1 else None

    cat_info: Dict[str, Any] = {}
    for c in categorical[:40]:
        s = df[c].dropna().astype(str)
        counts = s.value_counts().head(10)
        unique = int(s.nunique())
        cat_info[c] = {
            "unique": unique,
            "top": [{"value": str(k)[:60], "count": int(v)} for k, v in counts.items()],
            "high_cardinality": bool(unique > 50 or (len(s) and unique / len(s) > 0.9)),
        }

    describe = json.loads(df[numeric].describe().to_json()) if numeric else {}
    column_rows = [
        {
            "name": str(c),
            "dtype": str(df[c].dtype),
            "non_null": int(rows - missing_counts[c]),
            "missing": int(missing_counts[c]),
            "missing_pct": round(missing_counts[c] / max(rows, 1) * 100, 3),
            "unique": _nunique(df[c]),
        }
        for c in df.columns
    ]

    profile: Dict[str, Any] = {
        "shape": {"rows": int(rows), "columns": int(cols)},
        "memory_mb": round(float(df.memory_usage(deep=False).sum()) / 1_048_576, 3),
        "columns": column_rows,
        "info": info_text,
        "missing": missing,
        "total_missing": int(missing_counts.sum()),
        "missing_pct_overall": round(float(missing_counts.sum()) / total_cells * 100, 3),
        "duplicates": {"count": dup_count, "pct": round(dup_count / max(rows, 1) * 100, 3)},
        "numeric_columns": [str(c) for c in numeric],
        "categorical_columns": [str(c) for c in categorical],
        "datetime_columns": [str(c) for c in datetimes],
        "skewness": skew,
        "categorical": cat_info,
        "describe": describe,
        "constant_columns": [str(c) for c in df.columns if _nunique(df[c]) <= 1],
        "anomalies": detect_anomalies(df),
        "preview": json.loads(df.head(10).to_json(orient="records", date_format="iso")),
    }
    profile["hygiene"] = compute_hygiene_score(profile)
    return profile


def ingest(content: bytes, filename: str) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    """Upload bytes -> (clean DataFrame, profile, cleaning notes)."""
    raw = load_dataframe(content, filename)
    df, notes = clean_dataframe(raw)
    if df.empty:
        raise DataLoadError("No usable rows remained after cleaning.")
    return df, profile_dataframe(df), notes


def compact_metadata(profile: Dict[str, Any], max_columns: int = 25, max_cat_values: int = 5) -> Dict[str, Any]:
    """Token-safe summary for prompts. Never contains raw rows beyond the profile's own stats."""
    cols = profile["columns"][:max_columns]
    skew_sorted = sorted(
        ((c, v) for c, v in profile["skewness"].items() if v is not None),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:8]
    keep_stats = ("count", "mean", "std", "min", "50%", "max")
    anomalies = profile["anomalies"]
    return {
        "shape": profile["shape"],
        "columns": [{k: c[k] for k in ("name", "dtype", "missing", "unique")} for c in cols],
        "columns_truncated": len(profile["columns"]) > max_columns,
        "missing": dict(list(profile["missing"].items())[:15]),
        "duplicates": profile["duplicates"],
        "top_skew": dict(skew_sorted),
        "categorical": {
            c: [t["value"] for t in v["top"][:max_cat_values]] for c, v in list(profile["categorical"].items())[:10]
        },
        "describe": {
            c: {k: s.get(k) for k in keep_stats} for c, s in list(profile["describe"].items())[:15]
        },
        "anomalies": {
            "method": anomalies.get("method"),
            "status": anomalies.get("status"),
            "count": anomalies.get("count"),
            "pct": anomalies.get("pct"),
            "iqr_outliers": dict(list(anomalies.get("iqr_outliers", {}).items())[:8]),
        },
        "hygiene": {"score": profile["hygiene"]["score"], "grade": profile["hygiene"]["grade"]},
    }


# --------------------------------------------------------------------------- charts
ChartResult = Optional[Tuple[Figure, str]]


def _new_fig(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), dpi=100, layout="constrained")


def _chart_correlation(df: pd.DataFrame) -> ChartResult:
    num = _numeric_frame(df, max_cols=20)
    if num.shape[1] < 2:
        return None
    corr = num.corr()
    n = corr.shape[0]
    fig = _new_fig(max(6.0, 0.55 * n + 3), max(5.0, 0.5 * n + 2.5))
    ax = fig.subplots()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap="vlag", vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
        annot=n <= 12, fmt=".2f", annot_kws={"size": 8}, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Correlation heatmap (Pearson)", loc="left", fontsize=12, fontweight="bold")

    lower = corr.where(np.tril(np.ones(corr.shape, dtype=bool), k=-1)).stack()
    desc = "Pairwise Pearson correlation between numeric columns."
    if not lower.empty:
        pair = lower.abs().idxmax()
        desc = f"Strongest relationship: {pair[0]} vs {pair[1]} (r = {lower[pair]:.2f})."
    return fig, desc


def _chart_distribution(df: pd.DataFrame) -> ChartResult:
    num = _numeric_frame(df, max_cols=9)
    if num.shape[1] == 0:
        return None
    n = num.shape[1]
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig = _new_fig(4.2 * ncols, 3.1 * nrows)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    flat = axes.ravel()
    for ax, col in zip(flat, num.columns):
        data = num[col].dropna()
        try:
            sns.histplot(data, bins=30, kde=bool(data.nunique() > 5 and len(data) > 10), color=BRAND, ax=ax)
        except Exception:
            ax.hist(data, bins=30, color=BRAND)
        ax.set_title(str(col)[:30], fontsize=10, loc="left")
        ax.set_xlabel("")
    for ax in flat[n:]:
        ax.set_axis_off()
    fig.suptitle("Feature distributions", x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig, f"Histograms (with density curves) for {n} numeric feature{'s' if n != 1 else ''}."


def _chart_outliers(df: pd.DataFrame) -> ChartResult:
    num = _numeric_frame(df, max_cols=12)
    series, labels = [], []
    for col in num.columns:
        s = num[col].dropna()
        std = s.std()
        if len(s) > 3 and std and not np.isnan(std):
            series.append(((s - s.mean()) / std).values)
            labels.append(str(col)[:20])
    if not series:
        return None
    fig = _new_fig(max(6.0, 0.8 * len(series) + 3), 5.0)
    ax = fig.subplots()
    ax.boxplot(
        series, patch_artist=True,
        boxprops={"facecolor": SOFT, "edgecolor": BRAND},
        medianprops={"color": BRAND, "linewidth": 1.6},
        whiskerprops={"color": BRAND},
        capprops={"color": BRAND},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": ACCENT, "markeredgecolor": ACCENT, "alpha": 0.6},
    )
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Standardised value (z-score)")
    ax.set_title("Outlier boxplots", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    return fig, "Boxplots on z-scored values so columns with different scales can be compared; amber dots are outliers."


def _chart_missing(df: pd.DataFrame) -> ChartResult:
    pct = (df.isna().mean() * 100)
    pct = pct[pct > 0].sort_values(ascending=False).head(25)
    if pct.empty:
        return None
    fig = _new_fig(8.0, max(3.0, 0.4 * len(pct) + 1.5))
    ax = fig.subplots()
    bars = ax.barh([str(c)[:28] for c in pct.index], pct.values, color=BRAND)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_xlim(0, max(100.0, float(pct.max()) * 1.1) if pct.max() > 90 else float(pct.max()) * 1.2)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing values by column", loc="left", fontsize=12, fontweight="bold")
    return fig, f"{len(pct)} column{'s' if len(pct) != 1 else ''} contain missing values; worst is {pct.index[0]} ({pct.iloc[0]:.1f}%)."


def _chart_categorical(df: pd.DataFrame) -> ChartResult:
    candidates = []
    for col in _categorical_columns(df):
        s = df[col].dropna().astype(str)
        if 2 <= s.nunique() <= 50:
            candidates.append((col, s))
    if not candidates:
        return None
    candidates = candidates[:4]
    n = len(candidates)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig = _new_fig(6.0 * ncols, 3.4 * nrows)
    flat = fig.subplots(nrows, ncols, squeeze=False).ravel()
    for ax, (col, s) in zip(flat, candidates):
        counts = s.value_counts().head(8)
        ax.barh([v[:24] for v in counts.index], counts.values, color=BRAND)
        ax.invert_yaxis()
        ax.set_title(str(col)[:30], fontsize=10, loc="left")
    for ax in flat[n:]:
        ax.set_axis_off()
    fig.suptitle("Categorical frequencies (top 8 values)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig, f"Most frequent values for {n} categorical column{'s' if n != 1 else ''}."


CHART_BUILDERS: List[Tuple[str, str, Callable[[pd.DataFrame], ChartResult]]] = [
    ("Correlation Heatmap", "correlation_heatmap", _chart_correlation),
    ("Feature Distribution", "feature_distribution", _chart_distribution),
    ("Outlier Boxplots", "outlier_boxplots", _chart_outliers),
    ("Missing Values", "missing_values", _chart_missing),
    ("Categorical Frequencies", "categorical_frequencies", _chart_categorical),
]


def generate_charts(df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """
    Render the diagnostic charts. Numbers are assigned *after* a chart succeeds, so the
    output is always 1..N with no gaps, whatever gets skipped. Each chart is isolated:
    one failure never blocks the others.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chart_*.png"):
        old.unlink(missing_ok=True)

    sample = df.sample(MAX_ROWS_FOR_CHARTS, random_state=42) if len(df) > MAX_ROWS_FOR_CHARTS else df
    charts: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    for title, slug, builder in CHART_BUILDERS:
        fig: Optional[Figure] = None
        try:
            built = builder(sample)
            if built is None:
                skipped.append({"title": title, "reason": "Not applicable to this dataset."})
                continue
            fig, description = built
            number = len(charts) + 1
            filename = f"chart_{number}_{slug}.png"
            fig.savefig(out_dir / filename, dpi=130, bbox_inches="tight", facecolor="white")
            charts.append({"number": number, "title": title, "filename": filename, "description": description})
        except Exception as exc:
            logger.exception("Chart '%s' failed", title)
            skipped.append({"title": title, "reason": f"{type(exc).__name__}: {exc}"})
        finally:
            if fig is not None:
                plt.close(fig)

    return {"charts": charts, "skipped": skipped}