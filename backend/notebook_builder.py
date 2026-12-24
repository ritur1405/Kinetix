"""
notebook_builder.py - Generates a comprehensive, dataset-tailored Jupyter notebook (.ipynb).

Covers end-to-end analysis from basics to advanced modeling:
1. Environment setup & imports
2. Loading & Kinetix-style cleaning
3. Schema, missingness, duplicate, skew & outlier profiling
4. Univariate, categorical, and datetime EDA
5. Multivariate correlation & segmented relationships
6. Anomaly detection (Isolation Forest + PCA projection)
7. Feature engineering, preprocessing pipeline & K-Means segmentation
8. Baseline vs ensemble modeling, cross-validation & feature importances
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


def _cell(kind: str, text: str, cid: str) -> Dict[str, Any]:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell: Dict[str, Any] = {"cell_type": kind, "id": cid, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    return cell


def _pick_target_column(profile: Dict[str, Any]) -> TupleHint:
    """Pick a sensible default target column from the dataset profile for modeling."""
    cat_cols = [c for c in profile.get("categorical_columns", []) if not profile.get("categorical", {}).get(c, {}).get("high_cardinality")]
    num_cols = list(profile.get("numeric_columns", []))
    constant = set(profile.get("constant_columns", []))

    # Prefer a low-cardinality categorical column (e.g. Churn, Diagnosis, Target) if present
    for c in reversed(cat_cols):
        if c in constant:
            continue
        uniq = profile.get("categorical", {}).get(c, {}).get("unique", 0)
        if 2 <= uniq <= 10:
            return c, "classification"

    # Otherwise choose the last non-ID, non-constant numeric column
    for c in reversed(num_cols):
        if c in constant:
            continue
        if any(tok in c.lower() for tok in ("id", "index", "uuid")):
            continue
        return c, "regression"

    if num_cols:
        return num_cols[-1], "regression"
    return None, "none"


TupleHint = tuple[Optional[str], str]


def build_notebook(
    filename: str,
    profile: Dict[str, Any],
    goal: str = "",
    cleaning_notes: Optional[List[str]] = None,
    report_md: str = "",
) -> Dict[str, Any]:
    safe_name = filename or "dataset.csv"
    ext = Path(safe_name).suffix.lower()
    if ext in {".xlsx", ".xls"}:
        reader = "pd.read_excel(DATA_PATH)  # Original upload was Excel; switch to pd.read_csv(DATA_PATH) for CSV"
    elif ext == ".json":
        reader = "pd.read_json(DATA_PATH)  # Original upload was JSON; switch to pd.read_csv(DATA_PATH) for CSV"
    else:
        reader = "pd.read_csv(DATA_PATH)"

    shape = profile.get("shape", {})
    rows_n = shape.get("rows", 0)
    cols_n = shape.get("columns", 0)
    hygiene = profile.get("hygiene", {})
    num_cols = list(profile.get("numeric_columns", []))
    cat_cols = list(profile.get("categorical_columns", []))
    dt_cols = list(profile.get("datetime_columns", []))
    skewed_cols = [
        c for c, v in (profile.get("skewness") or {}).items()
        if v is not None and abs(v) >= 1.0
    ]
    missing_cols = list((profile.get("missing") or {}).keys())
    target_col, task_hint = _pick_target_column(profile)

    notes_bullets = "\n".join(f"- {n}" for n in (cleaning_notes or [])) or "- Standard column normalization and type inference applied."
    report_excerpt = ""
    if report_md.strip():
        excerpt_lines = [ln for ln in report_md.strip().splitlines() if not ln.startswith("|")][:18]
        report_excerpt = "\n\n### Kinetix Analysis Summary\n" + "\n".join(excerpt_lines)

    cells: List[Dict[str, Any]] = [
        _cell(
            "markdown",
            f"""# Kinetix — End-to-End Data Analysis & Modeling Notebook

- **Dataset:** `{safe_name}` ({rows_n:,} rows × {cols_n} columns)
- **Hygiene Score:** {hygiene.get('score', 'n/a')} / 100 (Grade **{hygiene.get('grade', 'n/a')}**)
- **Analysis Goal:** {goal or 'Comprehensive exploratory analysis, anomaly detection, and baseline modeling.'}
- **Detected Schema:** {len(num_cols)} numeric · {len(cat_cols)} categorical · {len(dt_cols)} datetime

### Upload Cleaning Notes
{notes_bullets}{report_excerpt}""",
            "kx-title",
        ),
        _cell(
            "markdown",
            "## 1. Environment Setup & Imports\nImport core data manipulation, visualization, anomaly detection, preprocessing, and modeling libraries.",
            "kx-sec1-md",
        ),
        _cell(
            "code",
            """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from IPython.display import display
except ImportError:
    display = print

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)
RANDOM_STATE = 42""",
            "kx-sec1-code",
        ),
        _cell(
            "markdown",
            "## 2. Load & Clean the Dataset\nPlace the original data file next to this notebook (or update `DATA_PATH`), then apply Kinetix's reproducible cleaning pass.",
            "kx-sec2-md",
        ),
        _cell(
            "code",
            (
                f"DATA_PATH = {safe_name!r}\n"
                f"EXPECTED_DATETIME_COLS = {dt_cols!r}\n\n"
                f"df_raw = {reader}\n"
                + '''df = df_raw.copy()

# Normalize column whitespace & drop fully empty rows/columns
df.columns = [" ".join(str(c).split()) for c in df.columns]
df = df.dropna(how="all").dropna(axis=1, how="all")

# Clean common string null tokens and coerce numeric-like columns
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}
for col in df.select_dtypes(include=["object", "string"]).columns:
    text = df[col].astype("string").str.strip()
    text = text.mask(text.str.lower().isin(NULL_TOKENS), pd.NA)
    non_null = int(text.notna().sum())
    if non_null == 0:
        df[col] = np.nan
        continue
    numeric = pd.to_numeric(text.str.replace(r"[,\\s$€£₹%]", "", regex=True), errors="coerce")
    if numeric.notna().sum() / non_null >= 0.9:
        df[col] = numeric
    elif col in EXPECTED_DATETIME_COLS:
        df[col] = pd.to_datetime(text, errors="coerce")
    else:
        df[col] = text.astype(object).where(text.notna(), np.nan)

print(f"Loaded shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
display(df.head(10))'''
            ),
            "kx-sec2-code",
        ),
        _cell(
            "markdown",
            "## 3. Schema, Missingness, Duplicates & Distribution Profiling\nInspect column dtypes, missingness percentages, exact duplicate rows, constant/identifier columns, and numeric distribution shape (IQR, skewness, kurtosis).",
            "kx-sec3-md",
        ),
        _cell(
            "code",
            """print("Duplicate rows:", int(df.duplicated().sum()))
print("Total missing cells:", int(df.isna().sum().sum()))

schema_audit = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "non_null": df.notna().sum(),
    "missing": df.isna().sum(),
    "missing_pct": (df.isna().mean() * 100).round(2),
    "nunique": df.nunique(dropna=True),
}).sort_values(["missing", "nunique"], ascending=[False, False])
display(schema_audit)

missing_only = schema_audit[schema_audit["missing"] > 0]
if not missing_only.empty:
    plt.figure(figsize=(8, max(3, 0.4 * len(missing_only) + 1.5)))
    sns.barplot(x=missing_only["missing_pct"], y=missing_only.index, color="#1E40AF")
    plt.xlabel("Missing (%)")
    plt.title("Missing Values by Column")
    plt.tight_layout()
    plt.show()
else:
    print("No missing values found.")""",
            "kx-sec3-audit",
        ),
        _cell(
            "code",
            (
                f"# Tailored column groups (recomputed safely against df)\n"
                f"NUMERIC_COLS = [c for c in {num_cols!r} if c in df.columns] or df.select_dtypes(include=[np.number]).columns.tolist()\n"
                f"CAT_COLS = [c for c in {cat_cols!r} if c in df.columns] or [c for c in df.columns if c not in NUMERIC_COLS]\n"
                f"SKEWED_COLS = [c for c in {skewed_cols!r} if c in NUMERIC_COLS]\n"
                f"MISSING_COLS = [c for c in {missing_cols!r} if c in df.columns]\n\n"
                + '''if NUMERIC_COLS:
    num_df = df[NUMERIC_COLS].replace([np.inf, -np.inf], np.nan)
    stats = num_df.describe().T
    stats["iqr"] = num_df.quantile(0.75) - num_df.quantile(0.25)
    stats["skew"] = num_df.skew()
    stats["kurtosis"] = num_df.kurt()
    stats["cv_pct"] = (num_df.std() / num_df.mean().replace(0, np.nan)).abs() * 100
    display(stats.round(4))

if CAT_COLS:
    display(df[CAT_COLS].astype(str).describe().T)'''
            ),
            "kx-sec3-stats",
        ),
        _cell(
            "markdown",
            "## 4. Univariate & Categorical Exploratory Data Analysis\nVisualize feature distributions, standardized outlier boxplots, categorical frequency shares, and time trends when datetime columns exist.",
            "kx-sec4-md",
        ),
        _cell(
            "code",
            """plot_num = [c for c in NUMERIC_COLS if df[c].nunique(dropna=True) > 1][:9]
if plot_num:
    n_cols = min(3, len(plot_num))
    n_rows = -(-len(plot_num) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.2 * n_rows), squeeze=False)
    for ax, col in zip(axes.ravel(), plot_num):
        vals = df[col].dropna()
        sns.histplot(vals, bins=30, kde=vals.nunique() > 5, color="#1E40AF", ax=ax)
        ax.axvline(vals.median(), color="#D97706", linestyle="--", linewidth=1.2, label="Median")
        ax.set_title(col)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(plot_num):]:
        ax.set_axis_off()
    fig.suptitle("Numeric Feature Distributions (with Median)", y=1.02, fontweight="bold")
    fig.tight_layout()
    plt.show()

    # Standardized z-score boxplots for cross-feature outlier comparison
    box_cols = plot_num[:12]
    z = (df[box_cols] - df[box_cols].mean()) / df[box_cols].std().replace(0, np.nan)
    plt.figure(figsize=(max(7, 0.75 * len(box_cols) + 3), 5))
    sns.boxplot(data=z, fliersize=3, color="#DBEAFE")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Standardized Value (z-score)")
    plt.title("Standardized Outlier Boxplots")
    plt.tight_layout()
    plt.show()""",
            "kx-sec4-num",
        ),
        _cell(
            "code",
            """plot_cats = [c for c in CAT_COLS if 2 <= df[c].nunique(dropna=True) <= 25][:4]
for col in plot_cats:
    vc = df[col].fillna("Missing").astype(str).value_counts().head(10)
    pct = (vc / max(len(df), 1) * 100).round(2)
    print(f"Top categories for {col}:")
    display(pd.DataFrame({"count": vc, "pct_%": pct}))

    plt.figure(figsize=(7.5, max(3, 0.4 * len(vc) + 1.2)))
    vc.plot(kind="barh", color="#1E40AF")
    plt.gca().invert_yaxis()
    plt.xlabel("Row Count")
    plt.title(f"Top Categories: {col}")
    plt.tight_layout()
    plt.show()""",
            "kx-sec4-cat",
        ),
        _cell(
            "markdown",
            "## 5. Multivariate Relationships & Segmented Comparisons\nCompare Pearson (linear) and Spearman (monotonic/rank) correlations, plot top correlated pairs, and inspect group-level numeric differences across categories.",
            "kx-sec5-md",
        ),
        _cell(
            "code",
            """corr_cols = [c for c in NUMERIC_COLS if df[c].nunique(dropna=True) > 1][:18]
if len(corr_cols) >= 2:
    pearson = df[corr_cols].corr(method="pearson")
    spearman = df[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)
    sns.heatmap(pearson, mask=mask, cmap="vlag", vmin=-1, vmax=1, center=0, annot=len(corr_cols) <= 10, fmt=".2f", ax=axes[0])
    axes[0].set_title("Pearson Correlation (Linear)")
    sns.heatmap(spearman, mask=mask, cmap="vlag", vmin=-1, vmax=1, center=0, annot=len(corr_cols) <= 10, fmt=".2f", ax=axes[1])
    axes[1].set_title("Spearman Correlation (Rank / Non-linear)")
    plt.tight_layout()
    plt.show()

    # Plot top 2 strongest correlated pairs
    lower = pearson.where(np.tril(np.ones(pearson.shape, dtype=bool), k=-1)).stack()
    top_pairs = lower.reindex(lower.abs().sort_values(ascending=False).index).head(2)
    for (a, b), r_val in top_pairs.items():
        plt.figure(figsize=(6.5, 4.2))
        sns.regplot(data=df, x=a, y=b, scatter_kws={"alpha": 0.55, "s": 25}, line_kws={"color": "#D97706"})
        plt.title(f"{a} vs {b} (Pearson r = {r_val:.3f})")
        plt.tight_layout()
        plt.show()

if plot_cats and corr_cols:
    grp_col, val_col = plot_cats[0], corr_cols[0]
    display(df.groupby(grp_col)[val_col].agg(["count", "mean", "median", "std"]).round(3))""",
            "kx-sec5-code",
        ),
        _cell(
            "markdown",
            "## 6. Multivariate Anomaly Detection (Isolation Forest + PCA)\nDetect rows that deviate across multiple numeric features simultaneously and visualize them in 2D PCA space.",
            "kx-sec6-md",
        ),
        _cell(
            "code",
            """anom_cols = [c for c in NUMERIC_COLS if df[c].nunique(dropna=True) > 1]
if len(anom_cols) >= 1 and len(df) >= 20:
    X_anom = df[anom_cols].replace([np.inf, -np.inf], np.nan)
    X_anom = SimpleImputer(strategy="median").fit_transform(X_anom)
    X_scaled = StandardScaler().fit_transform(X_anom)

    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=RANDOM_STATE)
    preds = iso.fit_predict(X_scaled)
    scores = iso.score_samples(X_scaled)

    df_anom = df.copy()
    df_anom["anomaly_score"] = scores
    df_anom["is_anomaly"] = preds == -1
    print(f"Anomalies flagged: {int(df_anom['is_anomaly'].sum()):,} ({df_anom['is_anomaly'].mean():.2%})")
    display(df_anom[df_anom["is_anomaly"]].sort_values("anomaly_score").head(10))

    if X_scaled.shape[1] >= 2:
        coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
        plt.figure(figsize=(7.5, 5))
        sns.scatterplot(
            x=coords[:, 0], y=coords[:, 1],
            hue=np.where(df_anom["is_anomaly"], "Anomaly", "Normal"),
            palette={"Normal": "#1E40AF", "Anomaly": "#D97706"},
            alpha=0.75, s=35,
        )
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.title("Isolation Forest Anomalies in 2D PCA Space")
        plt.tight_layout()
        plt.show()
else:
    print("Need at least 20 rows and 1 varying numeric column for Isolation Forest.")""",
            "kx-sec6-code",
        ),
        _cell(
            "markdown",
            "## 7. Feature Engineering, Preprocessing Pipeline & Clustering\nBuild a leak-free scikit-learn `ColumnTransformer` (imputation, power transformation for skewed columns, scaling, one-hot encoding) and check unsupervised cluster structure with K-Means.",
            "kx-sec7-md",
        ),
        _cell(
            "code",
            """low_card_cats = [c for c in CAT_COLS if 2 <= df[c].nunique(dropna=True) <= 20]
skewed_num = [c for c in SKEWED_COLS if c in NUMERIC_COLS]
regular_num = [c for c in NUMERIC_COLS if c not in skewed_num]

transformers = []
if regular_num:
    transformers.append((
        "num_std",
        Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
        regular_num,
    ))
if skewed_num:
    transformers.append((
        "num_skew",
        Pipeline([("impute", SimpleImputer(strategy="median")), ("power", PowerTransformer(method="yeo-johnson")), ("scale", StandardScaler())]),
        skewed_num,
    ))
if low_card_cats:
    transformers.append((
        "cat",
        Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
        low_card_cats,
    ))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
if transformers and len(df) >= 15:
    X_processed = preprocessor.fit_transform(df)
    print(f"Engineered feature matrix shape: {X_processed.shape}")

    if X_processed.shape[0] >= 20 and X_processed.shape[1] >= 2:
        sil_scores = {}
        for k in range(2, min(7, len(df) // 3)):
            km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
            labels = km.fit_predict(X_processed)
            if len(set(labels)) > 1:
                sil_scores[k] = round(float(silhouette_score(X_processed, labels)), 4)
        print("K-Means silhouette scores by k:", sil_scores)""",
            "kx-sec7-code",
        ),
        _cell(
            "markdown",
            "## 8. Baseline & Ensemble Predictive Modeling + Evaluation\nCompare a linear baseline against tree ensembles inside a leak-free `Pipeline` with cross-validation and feature importance inspection. Edit `TARGET_COL` below to model any column of interest.",
            "kx-sec8-md",
        ),
        _cell(
            "code",
            (
                f"TARGET_COL = {target_col!r}  # Edit to test a different target column\n"
                f"TASK_HINT = {task_hint!r}\n\n"
                + '''if TARGET_COL and TARGET_COL in df.columns and len(df) >= 20:
    model_df = df.dropna(subset=[TARGET_COL]).copy()
    y = model_df[TARGET_COL]
    X = model_df.drop(columns=[TARGET_COL])

    m_num = [c for c in NUMERIC_COLS if c in X.columns and X[c].nunique(dropna=True) > 1]
    m_cat = [c for c in CAT_COLS if c in X.columns and 2 <= X[c].nunique(dropna=True) <= 20]
    m_tf = []
    if m_num:
        m_tf.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), m_num))
    if m_cat:
        m_tf.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), m_cat))

    if m_tf:
        prep = ColumnTransformer(m_tf, remainder="drop")
        is_clf = TASK_HINT == "classification" or not pd.api.types.is_numeric_dtype(y)

        if is_clf:
            y_str = y.astype(str)
            strat = y_str if y_str.value_counts().min() >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y_str, test_size=0.2, random_state=RANDOM_STATE, stratify=strat)
            models = {
                "LogisticRegression (Baseline)": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                "GradientBoostingClassifier": GradientBoostingClassifier(random_state=RANDOM_STATE),
            }
            for name, est in models.items():
                pipe = Pipeline([("prep", prep), ("model", est)])
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_te)
                print(f"{name} -> Accuracy: {accuracy_score(y_te, preds):.4f} | Weighted F1: {f1_score(y_te, preds, average='weighted'):.4f}")

            rf_pipe = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))]).fit(X_tr, y_tr)
            feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
            importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False).head(12)
            plt.figure(figsize=(8, max(3, 0.35 * len(importances) + 1.5)))
            importances.sort_values().plot(kind="barh", color="#1E40AF")
            plt.title(f"Top Feature Importances predicting {TARGET_COL}")
            plt.tight_layout()
            plt.show()
        else:
            y_num = pd.to_numeric(y, errors="coerce")
            valid = y_num.notna()
            X_tr, X_te, y_tr, y_te = train_test_split(X.loc[valid], y_num.loc[valid], test_size=0.2, random_state=RANDOM_STATE)
            models = {
                "Ridge (Baseline)": Ridge(alpha=1.0),
                "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
                "GradientBoostingRegressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
            }
            n_splits = min(5, max(2, len(X_tr)))
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            for name, est in models.items():
                pipe = Pipeline([("prep", prep), ("model", est)])
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_te)
                rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
                cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="r2").mean()
                print(f"{name} -> Test R2: {r2_score(y_te, preds):.4f} | MAE: {mean_absolute_error(y_te, preds):.4f} | RMSE: {rmse:.4f} | CV R2: {cv_r2:.4f}")

            rf_pipe = Pipeline([("prep", prep), ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE))]).fit(X_tr, y_tr)
            feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
            importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False).head(12)
            plt.figure(figsize=(8, max(3, 0.35 * len(importances) + 1.5)))
            importances.sort_values().plot(kind="barh", color="#1E40AF")
            plt.title(f"Top Feature Importances predicting {TARGET_COL}")
            plt.tight_layout()
            plt.show()
else:
    print("Dataset needs at least 20 rows and a valid target column for modeling.")'''
            ),
            "kx-sec8-code",
        ),
        _cell(
            "markdown",
            "## 9. Reproducibility & Next Steps\n- Review flagged anomalies in Section 6 before removing or winsorizing observations.\n- Tune hyperparameters and inspect subgroup errors for your chosen `TARGET_COL` in Section 8.\n- Export cleaned feature tables or trained `Pipeline` artifacts as needed.",
            "kx-sec9-md",
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }
