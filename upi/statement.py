"""Turn an uploaded statement into: timestamp, amount, payee (money going out only)."""
import io
import re

import pandas as pd


class StatementError(ValueError):
    """Message is safe to show to the user."""


HEADERS = {
    "date": ["transaction date", "txn date", "date & time", "date and time", "datetime", "timestamp",
             "tran date", "value date", "date"],
    "time": ["transaction time", "txn time", "time"],
    "debit": ["withdrawal amt", "withdrawal amount", "debit amount", "withdrawal", "withdrawals", "debit", "paid out"],
    "credit": ["deposit amt", "deposit amount", "credit amount", "deposit", "deposits", "credit", "paid in"],
    "amount": ["transaction amount", "amount (inr)", "amount (rs)", "amount"],
    "type": ["dr/cr", "cr/dr", "dr / cr", "transaction type", "txn type", "type"],
    "payee": ["payee", "paid to", "merchant", "beneficiary", "narration", "transaction details",
              "transaction remarks", "description", "particulars", "remarks", "details", "name"],
}
OUT_WORDS = r"^(?:dr|debit|debited|d|paid|sent|withdrawal|payment)\b"
IN_WORDS = r"^(?:cr|credit|credited|c|received|deposit|refund)\b"


def _norm(x):
    return re.sub(r"\s+", " ", str(x).replace("₹", "").replace(".", "").replace("*", "")).strip().lower()


def guess_columns(columns):
    """Best guess of which column plays which role; the app lets the user correct it."""
    norm, found = {c: _norm(c) for c in columns}, {}
    for exact in (True, False):
        for role, names in HEADERS.items():
            for name in names:
                if role in found:
                    break
                for c, n in norm.items():
                    if c not in found.values() and (n == name if exact else re.search(rf"\b{re.escape(name)}\b", n)):
                        found[role] = c
                        break
    return found


def _promote_header(raw):
    """Bank exports put account details above the table; find the real header row."""
    for i in range(min(len(raw), 40)):
        cells = [v for v in raw.iloc[i] if pd.notna(v) and str(v).strip()]
        g = guess_columns(dict.fromkeys(map(str, cells)))
        if "date" in g and ("debit" in g or "amount" in g) and len(cells) >= 3:
            body = raw.iloc[i + 1:].copy()
            names = [str(v).strip() if pd.notna(v) and str(v).strip() else f"column {j + 1}"
                     for j, v in enumerate(raw.iloc[i])]
            body.columns = [n if n not in names[:j] else f"{n} ({j + 1})" for j, n in enumerate(names)]
            return body.dropna(how="all").reset_index(drop=True)
    raise StatementError("Could not find a header row with a date and an amount column.")


def read_table(data, filename):
    if filename.lower().endswith((".xlsx", ".xlsm")):
        try:
            raw = pd.read_excel(io.BytesIO(data), header=None, dtype=object)
        except Exception as e:
            raise StatementError("Could not open this Excel file. If it has a password, save a copy without one.") from e
    else:
        for enc in ("utf-8-sig", "cp1252"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise StatementError("Could not read this file as text.")
        import csv
        sample = "\n".join(text.splitlines()[:60])
        sep = max(",;\t|", key=sample.count)
        rows = list(csv.reader(io.StringIO(text), delimiter=sep))
        if not rows:
            raise StatementError("The file is empty.")
        width = max(map(len, rows))
        raw = pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object)
    return _promote_header(raw)


def _money(s):
    s = s.astype(str).str.replace(r"(?i)[,₹\s]|rs\.?|inr", "", regex=True)
    return pd.to_numeric(s.str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")


def _dates(s):
    """Indian statements are day-first; ISO dates are not."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    def one(v):
        if isinstance(v, pd.Timestamp) or hasattr(v, "year"):
            return pd.Timestamp(v)
        v = str(v).strip()
        iso = re.match(r"\d{4}-\d{1,2}-\d{1,2}", v)
        return pd.to_datetime(v, dayfirst=not iso, errors="coerce")
    return pd.to_datetime(s.map(one), errors="coerce")


def clean_payee(text):
    """Bank narration -> a stable payee key, so repeat payments match each other."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if re.match(r"(?i)upi\b", t):
        parts = [p.strip() for p in re.split(r"/|-", t)][1:]
        parts = [p for p in parts if p and not re.fullmatch(r"(?i)dr|cr|p2[amp]|p2pm|upi|\d+", p)]
        if parts:
            t = parts[0]
    t = re.sub(r"(?i)^(paid to|sent to|transfer(red)? to|money sent to|to)[:\s]+", "", t)
    t = re.sub(r"\b\d{9,}\b", "", t)  # reference numbers differ on every payment
    return re.sub(r"\s+", " ", t).strip(" -/:")[:60] or "Unknown"


def from_table(table, columns):
    """columns: role -> column name, as returned by guess_columns."""
    if "date" not in columns or not ({"debit", "amount"} & set(columns)):
        raise StatementError("Choose at least a date column and an amount column.")
    if "payee" not in columns:
        raise StatementError("Choose the column that says who was paid.")
    ts = _dates(table[columns["date"]])
    if "time" in columns:
        clock = pd.to_datetime(table[columns["time"]].astype(str), errors="coerce", format="mixed")
        ts = ts.dt.normalize() + (clock - clock.dt.normalize())
    if "debit" in columns:
        amount = _money(table[columns["debit"]])
        out = amount > 0
    else:
        raw = table[columns["amount"]].astype(str).str.strip()
        amount = _money(raw)
        if "type" in columns:
            kind = table[columns["type"]].astype(str).str.strip().str.lower()
            out = kind.str.contains(OUT_WORDS)
            if not out.any():
                out = ~kind.str.contains(IN_WORDS)
        elif (amount < 0).any():
            out = amount < 0
        else:  # "500.00 Dr" / "500.00 Cr" inside the amount itself
            out = ~raw.str.contains(r"(?i)\bcr\b|\dcr\b") & ~raw.str.startswith("+")
        amount = amount.abs()
    df = pd.DataFrame({"timestamp": ts, "amount": amount, "payee": table[columns["payee"]].map(clean_payee)})
    return _finish(df[out.fillna(False).astype(bool)], unreadable=int((out & ts.isna()).sum()))


# ---- PDFs from UPI apps ----------------------------------------------------
DATE = r"(?:\d{1,2} [A-Z][a-z]{2,8},? \d{4}|[A-Z][a-z]{2,8} \d{1,2}, \d{4})"
ENTRY = re.compile(rf"(?P<date>{DATE})\s+(?P<verb>Paid to|Received from|Sent to|Money sent to|Transfer to|"
                   rf"Self transfer to|Bill paid|Mobile recharged)\s*(?P<rest>[^\n]*)")
AMOUNT = re.compile(r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d+)?)")


def parse_app_text(text):
    """Google Pay and PhonePe layout: 'date  Paid to NAME  [DEBIT] ₹amount' then a time line."""
    rows = []
    starts = [m.start() for m in ENTRY.finditer(text)] + [len(text)]
    for m, end in zip(ENTRY.finditer(text), starts[1:]):
        block = text[m.start():end]
        money = AMOUNT.search(block)
        if not money or m["verb"] == "Received from" or re.search(r"\bCREDIT\b", m["rest"]):
            continue
        name = AMOUNT.sub("", m["rest"])
        name = re.sub(r"\bDEBIT\b", "", name).strip() or m["verb"]
        clock = re.search(r"\b(\d{1,2}:\d{2}\s*[AaPp][Mm])\b", block)
        when = pd.to_datetime(m["date"].replace(",", ""), format="mixed", errors="coerce")
        if clock:
            c = pd.to_datetime(clock[1].upper().replace(" ", ""), format="%I:%M%p")
            when += pd.Timedelta(hours=c.hour, minutes=c.minute)
        rows.append((when, float(money[1].replace(",", "")), clean_payee(name)))
    if not rows:
        raise StatementError("No payments recognised in this PDF. Google Pay and PhonePe statements are supported; "
                             "for a bank statement, download it as CSV or Excel instead.")
    return _finish(pd.DataFrame(rows, columns=["timestamp", "amount", "payee"]))


def read_pdf(data, password=""):
    import pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(data), password=password) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
    except Exception as e:
        raise StatementError("Could not open this PDF. If it is protected, enter its password.") from e
    return parse_app_text(text)


def _finish(df, unreadable=0):
    df = df.dropna(subset=["timestamp", "amount"])
    df = df[df.amount > 0].astype({"amount": float})
    if df.empty:
        raise StatementError("No outgoing payments found in this file.")
    df = df.reset_index(drop=True)
    if df.timestamp.iloc[0] > df.timestamp.iloc[-1]:
        df = df.iloc[::-1]  # newest-first statement: keep true order within a day
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.attrs["has_time"] = bool((df.timestamp != df.timestamp.dt.normalize()).mean() > 0.5)
    df.attrs["unreadable"] = unreadable
    return df
