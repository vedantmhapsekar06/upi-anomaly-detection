"""Serves the web page and scores uploaded statements.  Run: python server.py"""
import json
from pathlib import Path
from urllib.parse import unquote

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from upi import statement as S
from upi.features import WARMUP
from upi.score import LEARNING, SUSPICIOUS, UNUSUAL, Scorer

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024
app = FastAPI(title="UPI payment check", docs_url=None, redoc_url=None, openapi_url=None)
scorer = Scorer()


def load_metrics():
    out = {}
    for mode in ("full", "date_only"):
        r = json.loads((ROOT / f"reports/eval_{mode}.json").read_text())
        out[mode] = {
            "app": {k: r["app_sensitivity"][k] for k in ("balanced", "sensitive")},
            "methods": r["sets"]["test"]["methods"], "ci": r["pr_auc_ci95"],
            "payments": r["sets"]["test"]["payments"], "anomaly_rate": r["sets"]["test"]["anomaly_rate"],
            "conditions": {k: v["methods"]["lightgbm"] for k, v in r["sets"].items()},
            "novel": r["sets"]["novel_attacks"]["methods"],
        }
    return out


METRICS = load_metrics()


def summarise(df):
    """Plain numbers about the statement itself."""
    days = (df.timestamp.max().normalize() - df.timestamp.min().normalize()).days + 1
    monthly = df.groupby(df.timestamp.dt.strftime("%Y-%m")).amount.agg(["sum", "count"])
    payees = df.groupby("payee").amount.agg(["sum", "count"]).sort_values("sum", ascending=False)
    biggest = df.loc[df.amount.idxmax()]
    return {
        "payments": len(df), "days": days, "first": df.timestamp.min().isoformat(), "last": df.timestamp.max().isoformat(),
        "total": df.amount.sum(), "median": df.amount.median(), "per_day": df.amount.sum() / days,
        "largest": {"amount": biggest.amount, "payee": biggest.payee},
        "payees": len(payees), "paid_once": int((payees["count"] == 1).sum()),
        "monthly": [{"month": m, "total": r["sum"], "count": int(r["count"])} for m, r in monthly.iterrows()],
        "top_payees": [{"payee": p, "total": r["sum"], "count": int(r["count"])} for p, r in payees.head(6).iterrows()],
        "checked": int((df.status != LEARNING).sum()), "learning": int((df.status == LEARNING).sum()),
        "suspicious": int((df.status == SUSPICIOUS).sum()), "unusual": int((df.status == UNUSUAL).sum()),
        "flagged_value": df.amount[df.status.isin([SUSPICIOUS, UNUSUAL])].sum(),
    }


def check(data, name, opts):
    columns = guess = None
    if name.lower().endswith(".pdf"):
        payments = S.read_pdf(data, str(opts.get("password") or ""))
    else:
        table = S.read_table(data, name)
        columns = [str(c) for c in table.columns]
        table.columns = columns
        chosen = opts.get("columns")
        guess = ({r: c for r, c in chosen.items() if r in S.HEADERS and c in columns}
                 if isinstance(chosen, dict) else S.guess_columns(columns))
        try:
            payments = S.from_table(table, guess)
        except S.StatementError as e:  # let the page offer a column picker
            return 422, {"error": str(e), "columns": columns, "chosen": guess}
    if len(payments) <= WARMUP:
        return 422, {"error": f"Only {len(payments)} payments found. The first {WARMUP} are used to learn your habits, "
                              "so use a longer statement. Three months or more works well.",
                     "columns": columns, "chosen": guess}
    level = opts.get("sensitivity")
    df = scorer.score(payments, level if level in ("balanced", "sensitive") else "balanced")
    return 200, {
        "has_time": df.attrs["has_time"], "skipped": payments.attrs["unreadable"], "warmup": WARMUP,
        "columns": columns, "chosen": guess, "summary": summarise(df),
        "payments": [{"when": r.timestamp.isoformat(), "amount": r.amount, "payee": r.payee, "status": r.status,
                      "score": None if r.status == LEARNING else round(float(r.risk), 3), "reasons": r.reasons}
                     for r in df.itertuples()],
    }


@app.post("/api/check")
async def api_check(request: Request):
    # The file is the raw request body, not a form upload: form uploads over 1 MB
    # get written to a temporary file, and statements should never touch the disk.
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            return JSONResponse({"error": "This file is larger than 20 MB."}, 413)
    try:
        opts = json.loads(unquote(request.headers.get("x-options", "%7B%7D")))
        assert isinstance(opts, dict)
    except (ValueError, AssertionError):
        return JSONResponse({"error": "The request was not understood."}, 400)
    try:
        status, body = await run_in_threadpool(check, bytes(data), str(opts.get("name") or "statement.csv"), opts)
    except S.StatementError as e:
        status, body = 422, {"error": str(e)}
    return JSONResponse(body, status, headers={"Cache-Control": "no-store"})


@app.get("/api/metrics")
def api_metrics():
    return METRICS


@app.get("/api/sample")
def api_sample():
    return FileResponse(ROOT / "sample_data/sample_statement.csv", media_type="text/csv", filename="sample_statement.csv")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8531)
