from __future__ import annotations

import argparse
import os
from glob import glob
from multiprocessing import Pool, cpu_count
import pandas as pd
from tqdm import tqdm

from src.extraction.parsers.axis_v1 import parse_axis_pdf
from src.utils.io import ensure_dir, write_parquet

def _customer_id_from_filename(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    return base

def _worker(pdf_path: str):
    cid = _customer_id_from_filename(pdf_path)
    try:
        res = parse_axis_pdf(pdf_path, cid)
        tx = res.transactions
        ok = not tx.empty
        return {"ok": ok, "pdf": pdf_path, "transactions": tx}
    except Exception as e:
        return {"ok": False, "pdf": pdf_path, "error": repr(e)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Folder with PDFs")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--workers", type=int, default=max(1, min(8, cpu_count())))
    args = ap.parse_args()

    pdfs = sorted(glob(os.path.join(args.input, "*.pdf")))
    if not pdfs:
        raise SystemExit(f"No PDFs found in: {args.input}")

    ensure_dir(args.out)

    successes = []
    failed = []

    with Pool(processes=args.workers) as pool:
        for result in tqdm(pool.imap_unordered(_worker, pdfs), total=len(pdfs), desc="Parsing PDFs"):
            if result.get("ok"):
                successes.append(result["transactions"])
            else:
                failed.append({"pdf": result["pdf"], "error": result.get("error", "no transactions extracted")})

    if successes:
        txns = pd.concat(successes, ignore_index=True)
        write_parquet(txns, os.path.join(args.out, "transactions.parquet"))
        txns.to_csv(os.path.join(args.out, "transactions.csv"), index=False)
    else:
        txns = pd.DataFrame()
        txns.to_csv(os.path.join(args.out, "transactions.csv"), index=False)

    pd.DataFrame(failed).to_csv(os.path.join(args.out, "failed_pdfs.csv"), index=False)

    print(f"PDFs total: {len(pdfs)}")
    print(f"Success: {len(successes)} | Failed: {len(failed)}")
    if successes:
        print(f"Transactions extracted: {len(txns):,}")

if __name__ == "__main__":
    main()
