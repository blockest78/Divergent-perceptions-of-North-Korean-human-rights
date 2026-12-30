"""Counts of the two names of the state in each subcorpus (2003-2022).

Reproduces the figures cited with Table 7 of the article (Amnesty International uses
"DPRK" 12 times against 189 occurrences of "North Korea").

    python code/referring_terms.py
"""
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pipeline as P  # noqa: E402

PATTERNS = {
    "dprk": r"\bdprk\b",
    "north_korea": r"\bnorth korea\b",  # excludes "North Korean(s)"
    "north_korean_s": r"\bnorth koreans?\b",
}


def main():
    rows = []
    for code, label, folder, template in P.SOURCES:
        text = []
        for year in P.YEARS:
            path = os.path.join(ROOT, "data", "original_data", folder, template.format(year=year))
            if not os.path.exists(path):
                continue
            raw = P.read_text(path)
            if P.looks_french(raw):
                continue
            text.append(raw)
        lowered = re.sub(r"\s+", " ", " ".join(text)).lower()
        row = {"source_code": code, "source": label}
        row.update({name: len(re.findall(pat, lowered)) for name, pat in PATTERNS.items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    table.to_csv(os.path.join(ROOT, "output", "referring_terms.csv"), index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
