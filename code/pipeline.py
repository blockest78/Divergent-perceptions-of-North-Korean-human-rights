import os
import re
import csv
import json
import math
import glob
import argparse
import collections

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nltk
from nltk.tokenize import sent_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer


SOURCES = [
    ("US", "U.S. State Dept", "US", "{year}.txt"),
    ("UK", "U.K. Foreign Off.", "UK", "UK.{year}.txt"),
    ("AMN", "Amnesty Intl", "amnesty", "{year}.txt"),
    ("FH", "Freedom House", "Freedomhouse", "{year}.txt"),
]

YEARS = list(range(2003, 2023))

PHASES = [
    ("Early (03-07)", 2003, 2007),
    ("Middle (08-12)", 2008, 2012),
    ("Post-COI (13-16)", 2013, 2016),
    ("Nuclear (17-19)", 2017, 2019),
    ("COVID (20-22)", 2020, 2022),
]

NK_PATTERNS = [
    r"North\s+Korea",
    r"\bDPRK\b",
    r"Democratic\s+People'?s\s+Republic\s+of\s+Korea",
    r"Democratic\s+People.?s\s+Republic\s+of\s+Korea",
    r"the\s+Democratic\s+People'?s\s+Republic",
]
NK_RE = re.compile("|".join(NK_PATTERNS), flags=re.IGNORECASE)

FRENCH_MARKERS = set(
    "le la les des une etait etaient dans pour aux qui ont plus ete cette leurs".split()
)

SCALE = 2.5
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05

KEYNESS_LL_THRESHOLD = 15.13
KEYNESS_MIN_JOINT_FREQUENCY = 25
# tokens produced by document layout rather than by the discourse: "section" (section
# headings of the U.S. reports) and "pts" (Freedom House rating tables)
LAYOUT_TOKENS = {"section", "pts"}

FUNCTION_WORDS = set("""
the of and to in a for that on as by with at from was were is are be been has have had it its this these those or an
not no their there they he she his her them our us you your i but if than then also all more most such any into over
under between during after before while about against who which what when where how here being do does did done can
could would should may might must will shall other others one two three first second new many much some each only just
very both up out down off again further once now
""".split())


def download_nltk_resources():
    for resource in ("punkt", "punkt_tab", "vader_lexicon"):
        nltk.download(resource, quiet=True)


def read_text(path):
    try:
        return open(path, encoding="utf-8").read()
    except UnicodeDecodeError:
        return open(path, encoding="latin-1").read()


def looks_french(text):
    tokens = re.findall(r"[a-zà-ÿ']+", text.lower())
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in FRENCH_MARKERS)
    return hits / len(tokens) > 0.04


def load_mwe_inventory(path):
    table = pd.read_csv(path)
    table["phrase"] = table["phrase"].str.strip().str.lower()
    return table


def mwe_token(phrase):
    return "mwe" + phrase.replace(" ", "")


def build_mwe_regex(phrase):
    return re.compile(
        r"\b" + r"[^A-Za-z0-9]+".join(map(re.escape, phrase.split())) + r"\b",
        flags=re.IGNORECASE,
    )


def load_domain_lexicon(path):
    if not path or not os.path.exists(path):
        return {}
    table = pd.read_csv(path)
    table = table[table["final_valence"].notna()]
    return {str(r["item"]).strip().lower(): float(r["final_valence"]) for _, r in table.iterrows()}


def build_analyzer(mwe_table, domain):
    analyzer = SentimentIntensityAnalyzer()
    lexicon = analyzer.lexicon
    base = dict(lexicon)
    for _, row in mwe_table.iterrows():
        phrase = row["phrase"]
        category = row["category"]
        if category == "A":
            value = 0.0
        elif category in ("B", "C"):
            parts = [base[w] for w in phrase.split() if w in base]
            value = max(parts, key=abs) if parts else 0.0
        else:
            value = 0.0
        lexicon[mwe_token(phrase)] = value
    for item, value in domain.items():
        if value == 0:
            continue
        lexicon[mwe_token(item) if " " in item else item] = value
    return analyzer


def apply_mwe(text, compiled):
    out = text
    for phrase, pattern in compiled:
        if pattern.search(out):
            out = pattern.sub(" " + mwe_token(phrase) + " ", out)
    return out


def sentiment_words(sentence, lexicon):
    positive, negative = [], []
    for token in re.findall(r"[A-Za-z][A-Za-z\-']*", sentence):
        key = token.lower()
        if key in lexicon and not key.startswith("mwe"):
            value = lexicon[key]
            if value > 0:
                positive.append(token)
            elif value < 0:
                negative.append(token)
    return positive, negative


def extract_sentences(data_root):
    records = []
    skipped = []
    for code, label, folder, template in SOURCES:
        for year in YEARS:
            path = os.path.join(data_root, folder, template.format(year=year))
            if not os.path.exists(path):
                skipped.append((code, year, "file not found"))
                continue
            text = read_text(path)
            if looks_french(text):
                skipped.append((code, year, "source text not in English"))
                continue
            for index, sentence in enumerate(sent_tokenize(text)):
                if not NK_RE.search(sentence):
                    continue
                terms = sorted({m.group(0) for m in NK_RE.finditer(sentence)})
                records.append(
                    {
                        "source_code": code,
                        "source": label,
                        "year": year,
                        "filename": os.path.basename(path),
                        "sentence_index": index,
                        "nk_terms": "; ".join(terms),
                        "sentence": re.sub(r"\s+", " ", sentence).strip(),
                    }
                )
    return pd.DataFrame(records), skipped


def score_sentences(frame, analyzer, compiled):
    lexicon = analyzer.lexicon
    prepared = frame["sentence"].map(lambda s: apply_mwe(s, compiled))
    compound = prepared.map(lambda s: analyzer.polarity_scores(s)["compound"])
    frame = frame.copy()
    frame["compound"] = compound.round(4)
    frame["score"] = (compound * SCALE).round(3)
    frame["label"] = np.where(
        frame["score"] > POSITIVE_THRESHOLD,
        "positive",
        np.where(frame["score"] < NEGATIVE_THRESHOLD, "negative", "neutral"),
    )
    words = prepared.map(lambda s: sentiment_words(s, lexicon))
    frame["positive_words"] = words.map(lambda p: ", ".join(p[0]))
    frame["negative_words"] = words.map(lambda p: ", ".join(p[1]))
    return frame


def phase_of(year):
    for name, start, end in PHASES:
        if start <= year <= end:
            return name
    return None


def annual_summary(frame):
    grouped = frame.groupby(["source_code", "source", "year"])
    table = grouped["score"].agg(["mean", "std", "size"]).reset_index()
    table = table.rename(columns={"mean": "mean_score", "std": "sd_score", "size": "n"})
    table["ci95"] = 1.96 * table["sd_score"] / np.sqrt(table["n"])
    shares = grouped["label"].value_counts(normalize=True).unstack().reset_index()
    for column in ("positive", "negative", "neutral"):
        if column not in shares:
            shares[column] = 0.0
    shares = shares.fillna(0.0)
    table = table.merge(
        shares[["source_code", "year", "positive", "negative", "neutral"]],
        on=["source_code", "year"],
        how="left",
    )
    for column in ("mean_score", "sd_score", "ci95", "positive", "negative", "neutral"):
        table[column] = table[column].round(3)
    return table.sort_values(["source_code", "year"])


def phase_summary(annual, frame):
    annual = annual.copy()
    annual["phase"] = annual["year"].map(phase_of)
    means = annual.groupby(["source_code", "phase"])["mean_score"].mean().reset_index()
    frame = frame.copy()
    frame["phase"] = frame["year"].map(phase_of)
    negatives = (
        frame.assign(is_negative=frame["label"].eq("negative"))
        .groupby(["source_code", "phase"])["is_negative"]
        .mean()
        .reset_index()
        .rename(columns={"is_negative": "negative_share"})
    )
    out = means.merge(negatives, on=["source_code", "phase"])
    out["mean_score"] = out["mean_score"].round(2)
    out["negative_share"] = out["negative_share"].round(3)
    order = {name: i for i, (name, _, _) in enumerate(PHASES)}
    out["order"] = out["phase"].map(order)
    return out.sort_values(["source_code", "order"]).drop(columns="order")


def time_point_table(annual):
    wide = annual.pivot(index="year", columns="source_code", values="mean_score")
    rows = []
    for code, label, _, _ in SOURCES:
        rows.append(
            {
                "source_code": code,
                "source": label,
                "y2003": wide.loc[2003, code],
                "y2012": wide.loc[2012, code],
                "y2022": wide.loc[2022, code],
                "delta": round(wide.loc[2022, code] - wide.loc[2003, code], 2),
            }
        )
    return pd.DataFrame(rows)


def corpus_tokens(data_root):
    counts = {}
    for code, _, folder, template in SOURCES:
        total = 0
        for year in YEARS:
            path = os.path.join(data_root, folder, template.format(year=year))
            if not os.path.exists(path):
                continue
            text = read_text(path)
            if looks_french(text):
                continue
            total += len(re.findall(r"[a-z]+", text.lower()))
        counts[code] = total
    return counts


def word_counts(data_root, codes):
    counter = collections.Counter()
    for code, _, folder, template in SOURCES:
        if code not in codes:
            continue
        for year in YEARS:
            path = os.path.join(data_root, folder, template.format(year=year))
            if not os.path.exists(path):
                continue
            text = read_text(path)
            if looks_french(text):
                continue
            counter.update(re.findall(r"[a-z]+", text.lower()))
    return counter


def log_likelihood_and_ratio(a, b, total_a, total_b):
    expected_a = total_a * (a + b) / (total_a + total_b)
    expected_b = total_b * (a + b) / (total_a + total_b)
    value = 0.0
    if a > 0:
        value += a * math.log(a / expected_a)
    if b > 0:
        value += b * math.log(b / expected_b)
    ratio = math.log2(((a or 0.5) / total_a) / ((b or 0.5) / total_b))
    return 2 * value, ratio


def keyness(target_counter, reference_counter, top_n=10):
    total_target = sum(target_counter.values())
    total_reference = sum(reference_counter.values())
    rows = []
    vocabulary = set(target_counter) | set(reference_counter)
    for word in vocabulary:
        if word in FUNCTION_WORDS or word in LAYOUT_TOKENS or len(word) < 2:
            continue
        a, b = target_counter[word], reference_counter[word]
        if a + b < KEYNESS_MIN_JOINT_FREQUENCY:
            continue
        ll, lr = log_likelihood_and_ratio(a, b, total_target, total_reference)
        if ll < KEYNESS_LL_THRESHOLD:
            continue
        rows.append(
            {
                "keyword": word,
                "freq_target": a,
                "freq_reference": b,
                "log_likelihood": round(ll, 2),
                "log_ratio": round(lr, 2),
            }
        )
    table = pd.DataFrame(rows)
    target_side = table[table["log_ratio"] > 0].nlargest(top_n, "log_likelihood")
    reference_side = table[table["log_ratio"] < 0].nlargest(top_n, "log_likelihood")
    target_side = target_side.assign(side="target")
    reference_side = reference_side.assign(side="reference")
    return pd.concat([target_side, reference_side], ignore_index=True)


COLLOCATION_SPAN = 4
COLLOCATION_LL_THRESHOLD = 10.83
COLLOCATION_MIN_OBSERVED = 3
COLLOCATION_TOP_N = 5

NODES = [
    ("DPRK", [("dprk",)]),
    ("right(s)", [("right",), ("rights",)]),
    ("North Korean(s)", [("north", "korean"), ("north", "koreans")]),
]

COLLOCATION_STOPLIST = FUNCTION_WORDS | set("""
north korea korean koreans dprk right rights republic democratic people s t e g n
also however since january february march april may june july august september october
november december year years thereof per via etc ie eg
""".split())


def node_spans(tokens, patterns):
    spans = []
    n = len(tokens)
    ordered = sorted(patterns, key=len, reverse=True)
    i = 0
    while i < n:
        hit = None
        for pat in ordered:
            k = len(pat)
            if tokens[i:i + k] == list(pat):
                hit = k
                break
        if hit:
            spans.append((i, i + hit - 1))
            i += hit
        else:
            i += 1
    return spans


def collocation_profile(text, patterns, span=COLLOCATION_SPAN):
    tokens = re.findall(r"[a-z]+", text.lower())
    total = len(tokens)
    if total == 0:
        return []
    freq = collections.Counter(tokens)
    spans = node_spans(tokens, patterns)
    if not spans:
        return []
    window_positions = set()
    for start, end in spans:
        for j in range(max(0, start - span), min(total, end + span + 1)):
            if start <= j <= end:
                continue
            window_positions.add(j)
    window = collections.Counter(tokens[j] for j in window_positions)
    r1 = sum(window.values())
    r2 = total - r1
    rows = []
    for word, o11 in window.items():
        if word in COLLOCATION_STOPLIST or len(word) < 3:
            continue
        if o11 < COLLOCATION_MIN_OBSERVED:
            continue
        c1 = freq[word]
        o12 = c1 - o11
        e11 = r1 * c1 / total
        e12 = r2 * c1 / total
        if o11 <= e11:
            continue
        ll = 2 * (o11 * math.log(o11 / e11) + (o12 * math.log(o12 / e12) if o12 > 0 else 0.0))
        if ll < COLLOCATION_LL_THRESHOLD:
            continue
        rows.append({"collocate": word, "observed": o11, "corpus_frequency": c1,
                     "log_likelihood": round(ll, 2)})
    rows.sort(key=lambda r: -r["log_likelihood"])
    return rows


def collocation_tables(data_root):
    texts = {}
    for code, label, folder, template in SOURCES:
        pieces = []
        for year in YEARS:
            path = os.path.join(data_root, folder, template.format(year=year))
            if not os.path.exists(path):
                continue
            raw = read_text(path)
            if looks_french(raw):
                continue
            pieces.append(raw)
        texts[code] = " ".join(pieces)
    full, summary = [], []
    for expression, patterns in NODES:
        for code, label, _, _ in SOURCES:
            rows = collocation_profile(texts[code], patterns)
            for rank, r in enumerate(rows, start=1):
                full.append(dict(expression=expression, source=label, rank=rank, **r))
            top = rows[:COLLOCATION_TOP_N]
            summary.append({
                "expression": expression,
                "source": label,
                "collocates": ", ".join("%s (%.2f)" % (r["collocate"], r["log_likelihood"])
                                        for r in top),
                "n_above_threshold": len(rows),
            })
    return pd.DataFrame(full), pd.DataFrame(summary)


STYLE = {
    "US": ("#c0392b", "o", "-", "U.S. State Department"),
    "UK": ("#2471a3", "s", "--", "U.K. Foreign Office"),
    "AMN": ("#b7950b", "^", "-.", "Amnesty International"),
    "FH": ("#6c3483", "D", (0, (1, 1)), "Freedom House"),
}


def configure_plots():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 200,
            "savefig.dpi": 300,
        }
    )


def figure_one(annual, path):
    wide = annual.pivot(index="year", columns="source_code", values="mean_score")
    lo, hi = float(wide.min().min()), float(wide.max().max())
    span = hi - lo
    top = hi + 0.62 * span
    bottom = lo - 0.10 * span
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for i, (name, start, end) in enumerate(PHASES):
        ax.axvspan(start - 0.5, end + 0.5, color="k", alpha=0.035 if i % 2 else 0.07, lw=0)
        ax.text((start + end) / 2, top - 0.05 * span, name.split(" (")[0], ha="center",
                va="top", fontsize=7.5, color="#555")
    for year, text in [(2011.9, "Kim Jong-il dies"), (2013.9, "UN COI"), (2020.1, "Border closure")]:
        ax.axvline(year, color="#888", ls=":", lw=0.9)
        ax.text(year + 0.14, top - 0.14 * span, text, fontsize=7, color="#555",
                rotation=90, va="top", ha="left")
    for code, (colour, marker, style, label) in STYLE.items():
        series = wide[code].dropna()
        ax.plot(series.index, series.values, ls=style, marker=marker, ms=3.6, lw=1.5,
                color=colour, label=label)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_xlim(2002.4, 2022.6)
    ax.set_ylim(bottom, top)
    ax.set_xticks(range(2003, 2023, 2))
    ax.set_ylabel("Mean sentiment")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False,
              fontsize=8, ncol=4, columnspacing=1.6, handlelength=2.4)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def shared_legend_below(fig, axis):
    # one legend under both panels, laid out as in Figure 1
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False,
               fontsize=8, ncol=4, columnspacing=1.6, handlelength=2.4)


def figure_two(annual, path):
    wide = annual.pivot(index="year", columns="source_code", values="mean_score")
    negative = annual.pivot(index="year", columns="source_code", values="negative")
    years = list(range(2010, 2014))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for code, (colour, marker, style, label) in STYLE.items():
        axes[0].plot(years, wide.loc[years, code].values, ls=style, marker=marker, ms=4.4,
                     lw=1.7, color=colour, label=label)
        axes[1].plot(years, negative.loc[years, code].values * 100, ls=style, marker=marker,
                     ms=4.4, lw=1.7, color=colour)
    axes[0].axvline(2011.96, color="#888", ls=":", lw=1)
    axes[0].text(2012.02, 0.44, "Kim Jong-il dies\nDec 2011", fontsize=7, color="#555")
    axes[0].axhline(0, color="#333", lw=0.7)
    axes[0].set_ylabel("Mean sentiment")
    axes[0].set_title("(a) Sentiment", fontsize=9, loc="left")
    axes[1].set_ylabel("Negative sentences (%)")
    axes[1].set_title("(b) Negative classification rate", fontsize=9, loc="left")
    for axis in axes:
        axis.set_xticks(years)
        axis.set_xlim(2009.8, 2013.2)
    fig.tight_layout()
    shared_legend_below(fig, axes[0])
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def figure_three(annual, path):
    wide = annual.pivot(index="year", columns="source_code", values="mean_score")
    counts = annual.pivot(index="year", columns="source_code", values="n")
    years = list(range(2019, 2023))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for code, (colour, marker, style, label) in STYLE.items():
        axes[0].plot(years, wide.loc[years, code].values, ls=style, marker=marker, ms=4.4,
                     lw=1.7, color=colour, label=label)
    for i, (code, (colour, _, _, _)) in enumerate(STYLE.items()):
        axes[1].bar([y + (i - 1.5) * width for y in years],
                    counts.loc[years, code].fillna(0).values, width, color=colour)
    axes[0].axhline(0, color="#333", lw=0.7)
    axes[0].set_ylabel("Mean sentiment")
    axes[0].set_title("(a) Sentiment", fontsize=9, loc="left")
    axes[1].set_ylabel("Scored sentences (n)")
    axes[1].set_title("(b) Report volume", fontsize=9, loc="left")
    for axis in axes:
        axis.set_xticks(years)
    axes[0].set_xlim(2018.8, 2022.2)
    fig.tight_layout()
    shared_legend_below(fig, axes[0])
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/original_data")
    parser.add_argument("--mwe", default="code/mwe_inventory.csv")
    parser.add_argument("--domain", default="code/domain_lexicon.csv")
    parser.add_argument("--sentiment-out", default="data/sentiment")
    parser.add_argument("--output", default="output")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()

    download_nltk_resources()
    os.makedirs(args.sentiment_out, exist_ok=True)
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)
    configure_plots()

    mwe_table = load_mwe_inventory(args.mwe)
    compiled = [(p, build_mwe_regex(p)) for p in sorted(mwe_table["phrase"], key=len, reverse=True)]
    domain = load_domain_lexicon(args.domain)
    analyzer = build_analyzer(mwe_table, domain)

    frame, skipped = extract_sentences(args.data)
    frame = score_sentences(frame, analyzer, compiled)

    columns = ["year", "filename", "sentence_index", "nk_terms", "sentence", "compound",
               "score", "label", "positive_words", "negative_words"]
    filenames = {"US": "US_State_Department", "UK": "UK_Foreign_Office",
                 "AMN": "Amnesty_International", "FH": "Freedom_House"}
    for code, name in filenames.items():
        subset = frame[frame["source_code"] == code][columns]
        subset.to_csv(os.path.join(args.sentiment_out, name + "_sentiment_2003_2022.csv"),
                      index=False, encoding="utf-8-sig")

    frame.to_csv(os.path.join(args.output, "all_sources_sentence_scores.csv"),
                 index=False, encoding="utf-8-sig")

    annual = annual_summary(frame)
    annual.to_csv(os.path.join(args.output, "annual_means.csv"), index=False, encoding="utf-8-sig")

    phases = phase_summary(annual, frame)
    phases.to_csv(os.path.join(args.output, "phase_means.csv"), index=False, encoding="utf-8-sig")

    time_point_table(annual).to_csv(os.path.join(args.output, "table1_time_points.csv"),
                                    index=False, encoding="utf-8-sig")

    tokens = corpus_tokens(args.data)
    summary = pd.DataFrame(
        [
            {
                "source_code": code,
                "source": label,
                "sentences": int((frame["source_code"] == code).sum()),
                "tokens_full_reports": tokens[code],
                "years_covered": int(frame[frame["source_code"] == code]["year"].nunique()),
            }
            for code, label, _, _ in SOURCES
        ]
    )
    summary.to_csv(os.path.join(args.output, "corpus_summary.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(skipped, columns=["source_code", "year", "reason"]).to_csv(
        os.path.join(args.output, "excluded_files.csv"), index=False, encoding="utf-8-sig")

    government = word_counts(args.data, {"US", "UK"})
    ngo = word_counts(args.data, {"AMN", "FH"})
    keyness(government, ngo).to_csv(
        os.path.join(args.output, "keyness_government_vs_ngo.csv"), index=False, encoding="utf-8-sig")

    us_counts = word_counts(args.data, {"US"})
    uk_counts = word_counts(args.data, {"UK"})
    keyness(us_counts, uk_counts).to_csv(
        os.path.join(args.output, "keyness_us_vs_uk.csv"), index=False, encoding="utf-8-sig")

    coll_full, coll_summary = collocation_tables(args.data)
    coll_full.to_csv(os.path.join(args.output, "collocation_all.csv"),
                     index=False, encoding="utf-8-sig")
    coll_summary.to_csv(os.path.join(args.output, "collocation_tables_7_9.csv"),
                        index=False, encoding="utf-8-sig")

    figure_one(annual, os.path.join(args.figures, "figure1.png"))
    figure_two(annual, os.path.join(args.figures, "figure2.png"))
    figure_three(annual, os.path.join(args.figures, "figure3.png"))

    print(json.dumps({
        "sentences": int(len(frame)),
        "by_source": {c: int((frame["source_code"] == c).sum()) for c, _, _, _ in SOURCES},
        "excluded": [list(map(str, s)) for s in skipped],
        "tokens": tokens,
        "domain_entries": len([v for v in domain.values() if v != 0]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
