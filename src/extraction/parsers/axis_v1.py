from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional
import pdfplumber
import pandas as pd
from dateutil import parser as dtparser

DATE_RE = re.compile(r"^\d{2}[-/]\d{2}[-/]\d{4}$")  # dd-mm-yyyy or dd/mm/yyyy

@dataclass
class ParseResult:
    transactions: pd.DataFrame
    account_meta: dict

def _to_date(s: str):
    try:
        return dtparser.parse(s, dayfirst=True).date()
    except Exception:
        return None

def parse_axis_pdf(pdf_path: str, customer_id: str) -> ParseResult:
    """Best-effort Axis statement parser.

    Strategy:
    - iterate pages, extract tables
    - keep rows where first column looks like a date
    - map columns to: date, narration, debit, credit, balance
    """
    rows: List[dict] = []
    account_meta = {"customer_id": customer_id}

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for t in tables:
                if not t or len(t) < 2:
                    continue
                # normalize row cells
                for r in t:
                    if not r:
                        continue
                    r = [("" if c is None else str(c)).strip() for c in r]
                    if len(r) < 4:
                        continue
                    # find a date cell
                    date_cell = r[0]
                    if not date_cell or not DATE_RE.match(date_cell.replace(" ", "")):
                        continue

                    txn_date = _to_date(date_cell)
                    narration = r[1] if len(r) > 1 else ""
                    # heuristic: last 3 numeric-like columns could be debit/credit/balance (varies)
                    # We'll attempt to parse numbers from the row.
                    nums = []
                    for cell in r[2:]:
                        c = cell.replace(",", "").replace("₹", "").replace("INR", "").strip()
                        if c in ("", "-", "—"):
                            nums.append(None)
                            continue
                        try:
                            nums.append(float(re.sub(r"[^0-9.]", "", c)))
                        except Exception:
                            nums.append(None)

                    # pick debit/credit/balance from the tail if available
                    debit = credit = balance = None
                    if len(nums) >= 3:
                        debit, credit, balance = nums[-3], nums[-2], nums[-1]
                    elif len(nums) == 2:
                        debit, credit = nums[-2], nums[-1]

                    rows.append({
                        "customer_id": customer_id,
                        "txn_date": txn_date,
                        "narration": narration,
                        "debit": debit,
                        "credit": credit,
                        "balance": balance,
                        "source_pdf": pdf_path.split("/")[-1],
                    })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["txn_date"]).sort_values(["customer_id", "txn_date"])
    return ParseResult(transactions=df, account_meta=account_meta)
