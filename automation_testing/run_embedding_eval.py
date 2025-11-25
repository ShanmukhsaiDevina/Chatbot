import json
import os
import requests
import sys
import importlib
from pathlib import Path

# Path to input questions (preferred filename)
INPUT_PATH = "embedding_eval_inputs.jsonl"
# Folder to store output reports
OUTPUT_FOLDER = "reports"
# Legacy constant retained (unused now for per-model persistence)
OUTPUT_FILE = "embedding_eval_results.json"

# Backend chat endpoint
BACKEND_URL = "http://127.0.0.1:8003/chat"
SESSION_ID = "embedding-eval"

# --- dynamic ChatRequest field detection ---
# We import ChatRequest from backend to discover the correct field name
_backend_dir = Path(__file__).resolve().parents[1] / "backend"
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
try:
    _api_mod = importlib.import_module("models.api_models")  # type: ignore
    ChatRequest = getattr(_api_mod, "ChatRequest", None)
except (ImportError, ModuleNotFoundError):  # pragma: no cover
    ChatRequest = None  # type: ignore


def _chat_field_name() -> str:
    """Return the expected field name for ChatRequest body."""
    if ChatRequest is None:
        return "message"
    fields = getattr(
        ChatRequest,
        "model_fields",
        getattr(ChatRequest, "__fields__", {}),
    )
    for cand in ("message", "text", "query"):
        if cand in fields:
            return cand
    return "message"


def _resolve_input_path() -> str:
    """
    Determine which input file to use, trying in order:
    1) ENV var EMBEDDING_INPUTS if set
    2) embedding_eval_inputs.jsonl (preferred)
    3) embeddint_eval_inputs.jsonl (legacy/misspelling)
    4) manual_transform_inputs.jsonl (fallback)
    Returns the first existing path, else raises FileNotFoundError
    with guidance.
    """
    candidates = [
        os.getenv("EMBEDDING_INPUTS"),
        INPUT_PATH,
        "embeddint_eval_inputs.jsonl",
        "manual_transform_inputs.jsonl",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(
        "No input JSONL found. Set EMBEDDING_INPUTS or add one of: "
        "embedding_eval_inputs.jsonl, embeddint_eval_inputs.jsonl, "
        "manual_transform_inputs.jsonl"
    )


def load_queries(in_path: str):
    queries = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                queries.append(obj.get("query", ""))
    return queries


def call_chat(query: str):
    """Send a message to the backend /chat endpoint and return JSON."""
    field = _chat_field_name()
    payload = {field: query}
    headers = {"X-Session-Id": SESSION_ID}
    try:
        response = requests.post(
            BACKEND_URL, json=payload, headers=headers, timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        return {"error": str(e), "payload_used": payload}


def sanitize_model_name(name: str) -> str:
    """Filesystem-safe model name: replace / : space with _."""
    return (
        name.replace("/", "_")
        .replace(" ", "_")
        .replace(":", "_")
    ) or "unknown_model"


def _load_existing(json_path: str) -> list:
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except (OSError, json.JSONDecodeError):  # file access or malformed JSON
        return []


def _merge_results(
    existing: list,
    new_results: list,
    model_name: str,
) -> tuple[list, int, int]:
    """Merge by query. Returns (merged_list, created_count, updated_count)."""
    by_query = {r.get("query"): r for r in existing if r.get("query")}
    created = 0
    updated = 0
    for r in new_results:
        q = r.get("query")
        if not q:
            continue
        r["embedding_model"] = model_name  # enforce correct model name
        if q in by_query:
            by_query[q].update(r)
            updated += 1
        else:
            by_query[q] = r
            created += 1
    # Preserve order: existing queries then new ones
    existing_order = [r.get("query") for r in existing if r.get("query")]
    new_order = [
        r.get("query")
        for r in new_results
        if r.get("query") and r.get("query") not in existing_order
    ]
    merged = [by_query[q] for q in existing_order + new_order]
    return merged, created, updated


def _write_csv(csv_path: str, merged: list) -> None:
    import csv
    fieldnames = ["query", "embedding_model", "response"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in merged:
            w.writerow({fn: row.get(fn) for fn in fieldnames})


def main():
    raw_model_name = os.getenv("EMBED_MODEL_NAME", "unknown_model")
    model_name = sanitize_model_name(raw_model_name)

    # Resolve and load test queries
    input_path = _resolve_input_path()
    print(f"Using inputs: {input_path}")
    queries = load_queries(input_path)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    json_path = os.path.join(
        OUTPUT_FOLDER, f"embedding_eval_{model_name}.json"
    )
    csv_path = os.path.join(
        OUTPUT_FOLDER, f"embedding_eval_{model_name}.csv"
    )

    existing = _load_existing(json_path)

    print(f"Running embedding evaluation with model: {model_name}")
    print(f"Loaded {len(queries)} test queries.")

    new_results = []
    for idx, q in enumerate(queries, start=1):
        print(f"[{idx}/{len(queries)}] Query: {q}")
        resp = call_chat(q)
        new_results.append({
            "query": q,
            "embedding_model": model_name,
            "response": resp,
        })

    merged, created, updated = _merge_results(
        existing, new_results, model_name
    )

    # Persist JSON (append/update semantics)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    # Fresh CSV each run
    _write_csv(csv_path, merged)

    print("\nEvaluation complete.")
    print(f"Created: {created} | Updated: {updated}")
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


if __name__ == "__main__":
    main()
