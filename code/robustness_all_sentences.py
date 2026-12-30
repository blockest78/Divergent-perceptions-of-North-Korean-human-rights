"""Robustness check on the sentence-selection criterion.

The main pipeline scores only the sentences in which an institution names the state
(North Korea, DPRK, Democratic People's Republic of Korea). This script scores every
sentence of each country section with the identical lexicon, multiword bundling and
thresholds, and writes the annual and phase means used in Supplementary Tables S1-S2.

    python code/robustness_all_sentences.py
"""
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pipeline as P  # noqa: E402

DATA = os.path.join(ROOT, "data", "original_data")
OUT = os.path.join(ROOT, "output", "robustness")
MIN_WORDS = 4  # drops headings and list fragments
FUNCTIONAL = re.compile(r"\b(the\s+(government|regime|authorities|state)|pyongyang)\b", re.I)


def main():
    P.download_nltk_resources()
    os.makedirs(OUT, exist_ok=True)
    mwe = P.load_mwe_inventory(os.path.join(ROOT, "code", "mwe_inventory.csv"))
    compiled = [(p, P.build_mwe_regex(p)) for p in sorted(mwe["phrase"], key=len, reverse=True)]
    analyzer = P.build_analyzer(mwe, P.load_domain_lexicon(os.path.join(ROOT, "code", "domain_lexicon.csv")))

    named_re = P.NK_RE
    P.NK_RE = re.compile(r".", re.S)  # keep every sentence
    frame, _ = P.extract_sentences(DATA)
    P.NK_RE = named_re
    frame = frame[frame["sentence"].map(lambda s: len(re.findall(r"[A-Za-z]+", s)) >= MIN_WORDS)]
    frame = P.score_sentences(frame, analyzer, compiled)
    frame["nk_terms"] = frame["sentence"].map(lambda s: "; ".join(sorted({m.group(0) for m in named_re.finditer(s)})))
    frame["named"] = frame["sentence"].map(lambda s: bool(named_re.search(s)))
    frame["functional_only"] = ~frame["named"] & frame["sentence"].map(lambda s: bool(FUNCTIONAL.search(s)))
    frame.to_csv(os.path.join(OUT, "all_sentence_scores.csv"), index=False, encoding="utf-8-sig")

    annual = P.annual_summary(frame)
    annual.to_csv(os.path.join(OUT, "annual_means_all.csv"), index=False, encoding="utf-8-sig")
    P.phase_summary(annual, frame).to_csv(os.path.join(OUT, "phase_means_all.csv"), index=False, encoding="utf-8-sig")

    rows = []
    for code, label, _, _ in P.SOURCES:
        sub = frame[frame["source_code"] == code]
        rows.append({
            "source_code": code, "source": label, "sentences_all": len(sub),
            "sentences_named": int(sub["named"].sum()), "sentences_functional_only": int(sub["functional_only"].sum()),
            "mean_named": round(sub.loc[sub["named"], "score"].mean(), 3),
            "mean_functional_only": round(sub.loc[sub["functional_only"], "score"].mean(), 3),
            "mean_all": round(sub["score"].mean(), 3),
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "coverage_and_means.csv"), index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
