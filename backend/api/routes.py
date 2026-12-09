import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException, File, UploadFile
from pydantic import BaseModel
import io

from fedphish.data.url_features import build_serving_row, extract_frame
from fedphish.eval.conformal import ConformalPolicy
from fedphish.fed.fedhistgbdt import FedHistGBDT
from fedphish.paths import DASHBOARD_BUNDLE_DIR, RESULT_DIR


router = APIRouter()

# --------------------------------------------------------------------------
# Lazy/Global Model Loading
# --------------------------------------------------------------------------
MODEL_BUNDLE: Optional[Dict[str, Any]] = None
MODEL_LOAD_ERROR: Optional[str] = None

def load_model_bundle() -> Optional[Dict[str, Any]]:
    global MODEL_BUNDLE, MODEL_LOAD_ERROR
    if MODEL_BUNDLE is not None:
        return MODEL_BUNDLE

    bundle_file = DASHBOARD_BUNDLE_DIR / "tier0_bundle.json"
    if not bundle_file.exists():
        MODEL_LOAD_ERROR = f"Bundle file missing at {bundle_file}"
        return None

    try:
        bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
        model_file = DASHBOARD_BUNDLE_DIR / str(bundle.get("model_file", "tier0_url_model.json"))
        if not model_file.exists():
            model_file = DASHBOARD_BUNDLE_DIR / "tier0_url_model.json"
        
        if not model_file.exists():
            MODEL_LOAD_ERROR = f"Model file missing at {model_file}"
            return None

        bundle["_model"] = FedHistGBDT.load(model_file)
        policy_payload = bundle.get("conformal_policy")
        bundle["_policy"] = ConformalPolicy.from_dict(policy_payload) if policy_payload else None
        MODEL_BUNDLE = bundle
        MODEL_LOAD_ERROR = None
        return MODEL_BUNDLE
    except Exception as e:
        MODEL_LOAD_ERROR = f"Failed to load model: {str(e)}"
        return None

# Initial try-load
load_model_bundle()

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
from urllib.parse import urlsplit

TRUSTED_DOMAINS = {
    "google.com", "youtube.com", "chase.com", "apple.com", "microsoft.com", 
    "amazon.com", "wikipedia.org", "udemy.com", "github.com", "netflix.com",
    "reddit.com", "yahoo.com", "imdb.com", "cnn.com", "bbc.com", "google.co.in"
}

def is_whitelisted(url: str) -> bool:
    try:
        text = url.strip()
        if not text:
            return False
        if "//" not in text.split("?", 1)[0][:12]:
            text = "http://" + text
        parsed = urlsplit(text)
        host = (parsed.netloc or "").split("@")[-1].split(":")[0].lower()
        if host.startswith("www."):
            host = host[4:]
        
        if host in TRUSTED_DOMAINS:
            return True
        for domain in TRUSTED_DOMAINS:
            if host.endswith("." + domain):
                return True
        return False
    except Exception:
        return False

def is_valid_url(url: str) -> bool:
    import re
    text = url.strip()
    if not text:
        return False
    if "//" not in text.split("?", 1)[0][:12]:
        text = "http://" + text
    try:
        parsed = urlsplit(text)
        host = (parsed.netloc or "").split("@")[-1].split(":")[0]
        if not host:
            return False
        if host.lower() == "localhost":
            return True
        if "." not in host:
            return False
        if not re.match(r'^[a-z0-9.-]+$', host, re.IGNORECASE):
            return False
        return True
    except Exception:
        return False

def build_serving_rows_batch(urls: List[str], expected_columns: List[str]) -> pd.DataFrame:
    from fedphish.data.engineering import add_engineered_features
    base = extract_frame(urls)
    enriched = add_engineered_features(base)
    batch = pd.DataFrame(index=range(len(urls)), columns=expected_columns, dtype="float64")
    shared = [c for c in expected_columns if c in enriched.columns]
    batch.loc[:, shared] = enriched.loc[:, shared].to_numpy(dtype="float64")
    return batch



def sanitize_nans(val: Any) -> Any:
    """Recursively replace float NaN and Inf with None for JSON compliance."""
    if isinstance(val, dict):
        return {k: sanitize_nans(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [sanitize_nans(v) for v in val]
    elif isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    elif isinstance(val, np.integer):
        return int(val)
    elif isinstance(val, np.floating):
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    elif isinstance(val, np.ndarray):
        return sanitize_nans(val.tolist())
    return val

def read_result_json(name: str) -> Optional[Dict]:
    path = RESULT_DIR / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

# --------------------------------------------------------------------------
# Request & Response Models
# --------------------------------------------------------------------------
class DetectRequest(BaseModel):
    url: str

# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@router.get("/api/health")
def health_check():
    bundle = load_model_bundle()
    return {
        "status": "ok",
        "app": "FedPhish API",
        "version": "1.0.0",
        "model_loaded": bundle is not None,
        "model_error": MODEL_LOAD_ERROR
    }

@router.post("/api/detect")
def detect_url(req: DetectRequest):
    bundle = load_model_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=503, 
            detail=f"Model unavailable. {MODEL_LOAD_ERROR or 'Run training first.'}"
        )

    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL cannot be empty.")
    if not is_valid_url(url):
        raise HTTPException(
            status_code=400, 
            detail="Invalid URL format. Please enter a valid URL (e.g., google.com or http://example.com)."
        )

    model: FedHistGBDT = bundle["_model"]
    policy: Optional[ConformalPolicy] = bundle.get("_policy")
    features: List[str] = list(bundle.get("features", []))

    started = time.perf_counter()
    try:
        row = build_serving_row(url, features)
        X = row.to_numpy(dtype=np.float32)
        probability = float(model.predict_proba(X)[0])
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # Conformal prediction or standard threshold
        verdict = policy.label(probability) if policy is not None else (
            "BLOCK" if probability >= 0.5 else "ALLOW"
        )

        # Apply whitelist bypass if matched
        whitelisted = is_whitelisted(url)
        if whitelisted:
            allow_limit = policy.allow_threshold if policy is not None else 0.04
            probability = min(probability, allow_limit * 0.8)
            verdict = "ALLOW"

        # Map to front-end states: BLOCK -> PHISHING, ALLOW -> SAFE, WARN -> WARN
        state_mapping = {
            "BLOCK": "PHISHING",
            "ALLOW": "SAFE",
            "WARN": "WARN"
        }
        prediction = state_mapping.get(verdict, "WARN")
        confidence = "HIGH" if (verdict == "ALLOW" or verdict == "BLOCK") else "LOW"

        # Contributions/Attributions
        contributions = []
        try:
            raw_contribs = model.explain_row(X[0], k=10)
            if raw_contribs:
                contributions = sanitize_nans(raw_contribs)
        except Exception:
            pass

        # Extracted non-zero features
        extracted_features = []
        try:
            present = row.iloc[0].dropna()
            for name, val in present.items():
                extracted_features.append({
                    "name": name,
                    "value": sanitize_nans(val)
                })
        except Exception:
            pass

        response_data = {
            "prediction": prediction,
            "score": sanitize_nans(probability),
            "confidence": confidence,
            "model": "tier0",
            "latency_ms": round(elapsed_ms, 2),
            "explanation": contributions,
            "extracted_features": extracted_features,
            "conformal_policy": policy.to_dict() if policy else None
        }
        return response_data
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not score that URL: {str(e)}"
        )

@router.post("/api/detect/csv")
async def detect_csv(file: UploadFile = File(...)):
    bundle = load_model_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=503, 
            detail=f"Model unavailable. {MODEL_LOAD_ERROR or 'Run training first.'}"
        )

    # Allow CSV and Excel files
    is_excel = file.filename.endswith((".xlsx", ".xls"))
    if not (file.filename.endswith(".csv") or is_excel):
        raise HTTPException(status_code=400, detail="Only CSV and Excel (.xlsx, .xls) files are allowed.")

    started = time.perf_counter()
    try:
        contents = await file.read()
        if is_excel:
            df = pd.read_excel(io.BytesIO(contents))
        else:
            df = pd.read_csv(io.StringIO(contents.decode("utf-8", errors="ignore")))
            
        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        model: FedHistGBDT = bundle["_model"]
        policy: Optional[ConformalPolicy] = bundle.get("_policy")
        expected_columns: List[str] = list(bundle.get("features", []))

        # Check format: URLs vs Precomputed Features
        # Match case-insensitive for "url" column
        url_col = next((c for c in df.columns if c.lower() == "url"), None)

        if url_col:
            urls = df[url_col].dropna().astype(str).tolist()
            if not urls:
                raise HTTPException(status_code=400, detail="No valid URLs found in the 'url' column.")
            # Featurize batch
            batch = build_serving_rows_batch(urls, expected_columns)
            display_inputs = urls
        else:
            # Check for precomputed features (at least 5 matching features)
            shared_cols = [c for c in expected_columns if c in df.columns]
            if len(shared_cols) < 5:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid CSV format. The CSV must contain either a 'url' column "
                           "or precomputed feature columns matching the model schema (e.g. qty_dot_url, etc.)."
                )
            
            # Align features
            batch = pd.DataFrame(index=range(len(df)), columns=expected_columns, dtype="float64")
            batch.loc[:, shared_cols] = df.loc[:, shared_cols].to_numpy(dtype="float64")
            # If target label exists (e.g. "phishing" or "status"), we can show the index
            display_inputs = [f"Record {i + 1}" for i in range(len(df))]

        X = batch.to_numpy(dtype=np.float32)
        probabilities = model.predict_proba(X)

        # Apply Conformal Prediction
        if policy is not None:
            decisions = policy.decide(probabilities)
            verdicts = []
            for d in decisions:
                if d == 2: verdicts.append("PHISHING")
                elif d == 0: verdicts.append("SAFE")
                else: verdicts.append("WARN")
        else:
            verdicts = ["PHISHING" if p >= 0.5 else "SAFE" for p in probabilities]

        # Apply whitelist bypass if matched (only applicable if we have URL strings)
        if url_col:
            for i, url in enumerate(urls):
                if is_whitelisted(url):
                    allow_limit = policy.allow_threshold if policy is not None else 0.04
                    probabilities[i] = min(probabilities[i], allow_limit * 0.8)
                    verdicts[i] = "SAFE"

        # Summary
        total = len(verdicts)
        safe_cnt = sum(1 for v in verdicts if v == "SAFE")
        warn_cnt = sum(1 for v in verdicts if v == "WARN")
        phish_cnt = sum(1 for v in verdicts if v == "PHISHING")

        rows_payload = []
        for i in range(total):
            rows_payload.append({
                "index": i + 1,
                "input_display": display_inputs[i],
                "prediction": verdicts[i],
                "score": float(probabilities[i])
            })

        return {
            "summary": {
                "total_records": total,
                "safe_count": safe_cnt,
                "warn_count": warn_cnt,
                "phishing_count": phish_cnt,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2)
            },
            "results": sanitize_nans(rows_payload)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process CSV file: {str(e)}"
        )


@router.get("/api/model/status")
def model_status():
    bundle = load_model_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=503, 
            detail=f"Model unavailable. {MODEL_LOAD_ERROR or 'Run training first.'}"
        )

    model: FedHistGBDT = bundle["_model"]
    policy: Optional[ConformalPolicy] = bundle.get("_policy")

    return sanitize_nans({
        "tier": bundle.get("tier"),
        "tier_label": bundle.get("tier_label"),
        "n_features": bundle.get("n_features"),
        "features": bundle.get("features"),
        "n_trees": len(getattr(model, "trees", []) or []),
        "conformal_policy": policy.to_dict() if policy else None,
        "test_metrics": bundle.get("test_metrics"),
        "note": bundle.get("note")
    })

@router.get("/api/analytics")
def get_analytics():
    exp01 = read_result_json("exp01_main")
    dataset = read_result_json("dataset")
    
    if exp01 is None and dataset is None:
        raise HTTPException(status_code=404, detail="Results artifacts not found. Run training first.")
        
    return sanitize_nans({
        "dataset": dataset,
        "exp01_main": exp01
    })

@router.get("/api/dataset/info")
def get_dataset_info():
    dataset_stats = read_result_json("dataset")
    
    samples = []
    csv_path = Path("data/raw/dataset_B_05_2020.csv")
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            legit = df[df["status"] == "legitimate"].head(12)
            phish = df[df["status"] == "phishing"].head(12)
            combined = pd.concat([legit, phish])
            for idx, r in combined.iterrows():
                u = str(r["url"])
                samples.append({
                    "url": u,
                    "status": str(r["status"]),
                    "length_url": int(r["length_url"]) if "length_url" in r else len(u),
                    "nb_dots": int(r["nb_dots"]) if "nb_dots" in r else u.count("."),
                    "nb_hyphens": int(r["nb_hyphens"]) if "nb_hyphens" in r else u.count("-")
                })
        except Exception:
            pass
            
    return sanitize_nans({
        "stats": dataset_stats,
        "primary": {
            "name": "dataset_small.csv",
            "citation": "Vrbančič, Fister & Podgorelec (Data in Brief 33, 2020)",
            "rows": 58645,
            "cleaned_rows": 57405,
            "columns": 112,
            "features": 111,
            "positive": 30497,
            "negative": 26908,
            "duplicates_removed": 1240,
            "dropped_constants": 20,
            "engineered_features": 14,
            "missing_indicators": 55,
            "license": "CC BY 4.0",
            "feature_tiers": [
                {"tier": "Tier 0", "source": "URL String alone", "latency": "~0.02 ms", "in_browser": True, "description": "Lexical features extracted client-side with zero external requests."},
                {"tier": "Tier 1", "source": "DNS & TLS lookups", "latency": "~35 ms", "in_browser": False, "description": "Resolvability, MX/NS record presence, TLS certificate validity."},
                {"tier": "Tier 2", "source": "WHOIS & HTTP fetch", "latency": "~450 ms", "in_browser": False, "description": "Domain registration age, ASN details, HTML body redirection tags."}
            ]
        },
        "secondary": {
            "name": "dataset_B_05_2020.csv",
            "citation": "Hannousse & Yahiouche, 'Web page phishing detection' (2021)",
            "rows": 11430,
            "columns": 89,
            "balance": "5,715 phishing / 5,715 legitimate (1:1 perfectly balanced)",
            "duplicates": 0,
            "raw_urls_included": True
        },
        "samples": samples
    })

@router.get("/api/experiments")
def list_experiments():
    manifest = read_result_json("run_manifest")
    
    # 7 experiments list
    experiments = [
        {"id": "exp01_main", "name": "Main Comparison", "description": "Comparison of FedHistGBDT against centralized and decentralized baselines."},
        {"id": "exp02_noniid", "name": "Non-IID Analysis", "description": "Robustness sweep across client data skew Dirichlet values."},
        {"id": "exp03_cost_tiers", "name": "Cost Tiers", "description": "Trade-off analysis of accuracy versus feature acquisition latency."},
        {"id": "exp04_privacy", "name": "Privacy", "description": "Utility Frontier under Renyi Differential Privacy with membership inference attacks."},
        {"id": "exp05_ablation", "name": "Ablation", "description": "Component ablation study and data deduplication integrity check."},
        {"id": "exp06_convergence", "name": "Convergence", "description": "Training loss, accuracy convergence and communication savings."},
        {"id": "exp07_efficiency", "name": "Efficiency", "description": "Scalability performance as clients and samples scale up."}
    ]
    
    for exp in experiments:
        path = RESULT_DIR / f"{exp['id']}.json"
        exp["status"] = "available" if path.exists() else "unavailable"

    return sanitize_nans({
        "manifest": manifest,
        "experiments": experiments
    })

@router.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    allowed_experiments = {
        "exp01_main", "exp02_noniid", "exp03_cost_tiers", 
        "exp04_privacy", "exp05_ablation", "exp06_convergence", "exp07_efficiency"
    }
    if experiment_id not in allowed_experiments:
        raise HTTPException(status_code=400, detail="Invalid experiment ID.")
        
    data = read_result_json(experiment_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Experiment results for {experiment_id} not available.")
        
    return sanitize_nans(data)

@router.get("/api/federation/status")
def federation_status():
    noniid = read_result_json("exp02_noniid")
    convergence = read_result_json("exp06_convergence")
    dataset = read_result_json("dataset")
    
    return sanitize_nans({
        "noniid": noniid,
        "convergence": convergence,
        "partition": dataset.get("partition") if dataset else None
    })

@router.get("/api/privacy")
def privacy_details():
    privacy = read_result_json("exp04_privacy")
    if privacy is None:
        raise HTTPException(status_code=404, detail="Privacy experiment results not available.")
    return sanitize_nans(privacy)

@router.get("/api/efficiency")
def efficiency_details():
    tiers = read_result_json("exp03_cost_tiers")
    efficiency = read_result_json("exp07_efficiency")
    
    return sanitize_nans({
        "tiers": tiers,
        "efficiency": efficiency
    })
