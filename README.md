# Divergent perceptions of North Korean human rights: Data, code and output

Repository: https://github.com/blockest78/Divergent-perceptions-of-North-Korean-human-rights  
Contact: jsh010219@ajou.ac.kr 
Licence: code MIT; derived data CC BY-NC 4.0; source texts under their original terms (see "Licence")

The study compares how four institutions report on human rights in North Korea, 2003-2022: the
U.S. State Department, the U.K. Foreign Office, Amnesty International and Freedom House. It
combines lexicon-based sentiment scoring of sentences that name the state with keyness and
collocation analysis of the full report texts.

## Quick start

    pip install -r requirements.txt
    python code/pipeline.py                     # sentiment, keyness, collocation, figures
    python code/robustness_all_sentences.py     # Supplementary Tables S1-S2
    python code/referring_terms.py              # counts of "DPRK" / "North Korea" (Table 7)

Run the commands from the top folder of this project. Each script rebuilds its outputs from the
plain-text reports in `data/original_data`; no intermediate file is needed, and the files already
in `data/sentiment` and `output` are overwritten with identical results. The first run downloads
the NLTK resources `punkt`, `punkt_tab` and `vader_lexicon`. All three scripts together take a
few minutes on a laptop.

**Use NLTK 3.9.1** (pinned in `requirements.txt`). Sentence segmentation changed in NLTK 3.10: under
3.10.x the U.S. reports for 2015-2022 are split differently (for example 101 rather than 91
sentences in 2022), which moves those annual means by up to 0.16 points. NLTK 3.9.1 and 3.8.1
reproduce every published value exactly; scoring itself does not depend on the version.

## Folder structure

    README.md                               this file
    requirements.txt                        package versions (nltk pinned)
    code/
      pipeline.py                           full pipeline: raw text -> sentiment, keyness, collocation, figures
      robustness_all_sentences.py           rescoring of every sentence of each section
      referring_terms.py                    frequency of the names of the state per source
      mwe_inventory.csv                     75 multiword expressions bundled before scoring
      domain_lexicon.csv                    82 rated domain candidates, 30 with a non-zero valence
    data/
      original_data/US/                     U.S. State Department, Country Reports on Human Rights
                                            Practices, DPRK sections, 2003-2022 (2003.txt ...)
      original_data/UK/                     U.K. Foreign Office, Human Rights and Democracy reports,
                                            DPRK sections, 2003-2022 (UK.2003.txt ...)
      original_data/amnesty/                Amnesty International, Annual Report, North Korea entries,
                                            2003-2022 (2008 is in French and is excluded by the code)
      original_data/Freedomhouse/           Freedom House, Freedom in the World, North Korea, 2003-2022
      sentiment/                            sentence-level scores, one CSV per institution
    output/                                 aggregate tables, keyness and collocation results
      robustness/                           all-sentence rescoring (Supplementary Tables S1-S2)
    figures/                                figure1.png - figure3.png (300 dpi), Figures 1-3 of the article
    lexicon_coding/
      domain_lexicon_coding_workbook.xlsx   candidate list, concordance lines (KWIC) and an empty
                                            two-coder sheet for independent re-rating of the domain layer
    supplementary/                          Supplementary Tables S1-S2 (docx and pdf)

## Where each result in the article comes from

| Article | File |
|---|---|
| Corpus figures (sentences, tokens) | `output/corpus_summary.csv` |
| Table 1 (2003, 2012, 2022 means) | `output/table1_time_points.csv` |
| Table 2 (phase means, % negative) | `output/phase_means.csv` |
| Tables 3-4 (annual means, n) | `output/annual_means.csv` (also SD and 95% CI) |
| Table 5 (Government vs NGO keywords) | `output/keyness_government_vs_ngo.csv` |
| Table 6 (U.S. vs U.K. keywords) | `output/keyness_us_vs_uk.csv` |
| Tables 7-9 (collocates) | `output/collocation_tables_7_9.csv`; all collocates in `output/collocation_all.csv` |
| Counts of DPRK vs North Korea (Table 7) | `output/referring_terms.csv` |
| Sentence scores quoted in the text and examples | `output/all_sources_sentence_scores.csv` |
| Figures 1-3 | `figures/figure1.png` - `figure3.png` |
| Robustness check; Supplementary Tables S1-S2 | `output/robustness/` |
| Excluded file (Amnesty 2008) | `output/excluded_files.csv` |

## Data

### Coverage (2003-2022)

    U.S. State Department      954 sentences    186,427 tokens    20 years
    U.K. Foreign Office        639 sentences     25,165 tokens    20 years
    Amnesty International      346 sentences     21,631 tokens    19 years
    Freedom House              688 sentences     43,931 tokens    20 years
    total                    2,627 sentences

The Amnesty International report for 2008 is written in French and is excluded, since the scoring
lexicon covers English only; the exclusion is recorded in `output/excluded_files.csv`. All other
source-years are present.

### Source texts

The files in `data/original_data` are the North Korea sections of the annual reports, saved as
plain text. They remain the work of the issuing institutions:

- U.S. Department of State, *Country Reports on Human Rights Practices*
- U.K. Foreign, Commonwealth and Development Office, *Human Rights and Democracy* reports
- Amnesty International, *Amnesty International Report*
- Freedom House, *Freedom in the World*

The source texts are redistributed here, unaltered in wording, for non-commercial research
replication only, under each institution's own terms (checked December 2026):

- **Amnesty International** (`amnesty/`): © Amnesty International. Amnesty International
  materials are licensed under Creative Commons Attribution-NonCommercial-NoDerivatives 4.0
  International (CC BY-NC-ND 4.0; https://creativecommons.org/licenses/by-nc-nd/4.0/), and written
  consent is not required for sharing under that licence
  (https://www.amnesty.org/en/about-us/permissions/). The files are the North Korea entries of
  the annual reports, extracted as plain text without changes to the wording; they may not be
  adapted, translated or used commercially. Third-party material in the reports is not covered by
  the licence.
- **Freedom House** (`Freedomhouse/`): © Freedom House. Non-commercial use is permitted provided
  the work is acknowledged with a citation (author, title, copyright notice, date); commercial
  use requires prior approval (https://freedomhouse.org/about-us/content-permissions).
- **U.S. Department of State** (`US/`): a work of the U.S. federal government.
- **U.K. Foreign, Commonwealth and Development Office** (`UK/`): © Crown copyright. The reports
  are published under the Open Government Licence v3.0 "except where otherwise stated"
  (https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/); Crown copyright
  information that was released before 2010 under the PSI Click-Use licence may now be re-used
  under the same licence. Third-party copyright material in the reports is excluded.
  Attribution: Contains public sector information licensed under the Open Government Licence v3.0.

These files are not covered by the licence of this project (see "Licence"). Users who need the
texts for any other purpose should obtain them from the issuing institutions.

## Method

### Sentence selection

Sentences are segmented with NLTK `sent_tokenize` and retained when they name the state:
"North Korea", "DPRK", "Democratic People's Republic of Korea" and variants (case-insensitive).
Because every file is a North Korea section, this selects a referential practice rather than a
topic. The share of each section retained differs by institution (U.S. 12%, U.K. 61%, Amnesty
International and Freedom House 34-36%), as the U.S. reports mostly refer to the state as "the
government" or "the regime". `code/robustness_all_sentences.py` tests the effect of this criterion
by rescoring every sentence of each section (11,937 sentences; fragments under four words, such as
standalone headings, dropped).

Standalone headings that do not name the state are not retained. In about 20 of the 2,627 scored
sentences (under 1%), a section heading that immediately precedes the sentence in the source file
has been joined to it by the sentence splitter (for example "FREEDOM OF EXPRESSION The
government ...").

### Sentiment

Sentiment is scored with a modified VADER lexicon: the published NLTK lexicon augmented with the
multiword expressions and domain entries described below. No existing VADER entry is altered and
no score is clipped. The compound score lies in [-1, +1] and is multiplied by 2.5 to give the
reported scale of [-2.5, +2.5]; a sentence is labelled positive above +0.05 and negative below
-0.05 on that scale. The same procedure is applied to all four subcorpora.

### Multiword expressions

Before scoring, the 75 expressions in `code/mwe_inventory.csv` are bundled into single tokens.

    category A   34 items   referring expressions (institutions, treaties, documents, historical
                            events), fixed at zero because a name denotes an entity rather than
                            evaluating it. Without this step every mention of "Special Rapporteur"
                            (132 occurrences in the scored sentences), "United States" (47), "Security Council" (33) or
                            "Supreme People's Assembly" (19) would add a positive score.
    category B    7 items   single concepts whose parts the lexicon scores separately, such as
                            "death penalty"; the phrase takes its strongest component, not the sum.
    category C   34 items   domain compounds such as "forced labor" and "prison camp"; valences come
                            from `code/domain_lexicon.csv`, and where that file assigns zero the
                            phrase falls back to its strongest component.

### Domain layer

`code/domain_lexicon.csv` supplies valences for items the base lexicon does not cover. Candidates
were nominated by a rule fixed before any rating took place:

    a) the category C multiword expressions above
    b) single words absent from VADER occurring at least twelve times whose host sentences depart
       from the corpus mean compound score (a semantic-prosody screen; Sinclair 1991, Louw 1993)
    c) a priori domain terms (kwanliso, kyohwaso, songbun, refoulement)

The screen nominates items and never assigns a valence. Eighty-two candidates were nominated, up to
thirty concordance lines were extracted for each (sheet "3. KWIC" of the workbook), and every
candidate was rated on the -4 to +4 scale of the base lexicon, zero meaning "not evaluative in this
domain". Fifty-two were rated zero; the thirty non-zero items are:

    -3.5   execution, executions, public execution, public executions, forced abortions
    -3.0   human rights violations, human rights abuses, kwanliso, kyohwaso, refoulement, trafficking
    -2.5   prison camp, prison camps, political prisoners, forced labor, forced labour,
           imprisonment, extrajudicial, forcibly, indoctrination, malnutrition
    -2.0   detention centers, food shortages, repatriation, songbun, surveillance
    -1.5   rubber stamp, cult, repatriated
    -1.0   furtively

**AI use.** Claude (Anthropic; Claude Opus 5.5) was used for three tasks, in line with Sage's policy
on AI use: (1) the first-pass classification and coding of research data, i.e. a first-pass valence
rating for each of the 82 candidate items and the extraction of the concordance lines used as
evidence; (2) generating and substantially modifying the Python code in `code/`; and (3) generating
tables and data visualisations (`figures/` and `supplementary/`). The tool supplied draft codings,
draft code and draft tables and figures; it did not determine the analytical design, the final
lexicon or the interpretation of the results. An author examined the first-pass refined files (the
plain-text report files and the first-pass coding sheet) item by item against the concordance
evidence and confirmed or corrected each of the 82 ratings before the lexicon was frozen; the code was
read, run and tested by the authors, and a complete rerun from the raw texts reproduces every value
reported in the article; every value in the tables and figures was checked against the output files.
Because the first-pass ratings and the author review were not independent codings, the `Coder B`
column is empty and no inter-coder reliability coefficient is reported; the workbook in
`lexicon_coding/` is provided so that two independent raters can re-rate the candidates. The lexicon
was frozen before any score was computed.

### Keyness

Log-likelihood with log-ratio as the effect size, computed over the full report texts (not only
the selected sentences). Keywords are retained at LL >= 15.13 (p < .0001) with a minimum joint
frequency of 25 and ranked by LL. Function words are excluded by a fixed list, and so are two
tokens produced by document layout rather than by the discourse: "section" (section headings of
the U.S. reports) and "pts" (Freedom House rating tables). "ill" in the NGO list is part of
"ill-treatment", which the tokenizer splits.

### Collocation

Collocates of DPRK, right(s) and North Korean(s) are extracted in a +/-4 token window around the
node, which is excluded from the counts. For each candidate a 2x2 table is formed from its
occurrences inside and outside the windows, and log-likelihood is computed against the expectation
from its corpus frequency. A collocate is retained at LL >= 10.83 (p < .001) with at least three
co-occurrences and a positive association, after a function-word stoplist. Collocation is computed
on the unbundled texts, so multiword expressions appear as their component words.

### Robustness check

Across all sentences the U.K. Foreign Office remains the least negative source in four of five
phases, Amnesty International the most negative in the first three and the U.S. State Department
the most negative in the last two; the U.S. phase means decline monotonically and the U.S.-U.K. gap
triples. Single-year movements are attenuated, so year-level readings in the article rest on the
sentences that name the state.

## Column reference

`data/sentiment/*.csv`, `output/all_sources_sentence_scores.csv`

    year                report year
    filename            source file
    sentence_index      position of the sentence within the file
    nk_terms            names of the state matched in the sentence
    sentence            sentence text
    compound            modified-VADER compound score, in [-1, +1]
    score               compound x 2.5, the value reported in the article
    label               positive, negative or neutral
    positive_words      lexicon items with positive valence (bundled tokens excluded)
    negative_words      lexicon items with negative valence (bundled tokens excluded)

`output/annual_means.csv`, `output/robustness/annual_means_all.csv`

    mean_score, sd_score, n, ci95      annual mean, standard deviation, count, 95% interval
    positive, negative, neutral        share of sentences in each label

`output/phase_means.csv`, `output/robustness/phase_means_all.csv`

    mean_score                         unweighted mean of the annual means in the phase
    negative_share                     share of negatively labelled sentences in the phase

`output/keyness_*.csv`

    freq_target, freq_reference        raw frequencies (target = Government or U.S.)
    log_likelihood, log_ratio          test statistic and effect size
    side                               target or reference: the corpus the word is key for

`output/collocation_all.csv`

    expression, source                 node expression and subcorpus
    rank                               position within that cell, by log-likelihood
    collocate                          collocating word form
    observed                           co-occurrences inside the windows
    corpus_frequency                   total frequency in the subcorpus
    log_likelihood                     test statistic

`output/robustness/all_sentence_scores.csv` has the same columns (`nk_terms` is empty where the
sentence does not name the state) and adds

    named                              sentence names the state (the article's selection)
    functional_only                    refers to the state only as the government, the regime,
                                       the authorities, the state or Pyongyang

`code/domain_lexicon.csv`

    item                               word or multiword expression
    Coder A, Coder B                   ratings on the -4 to +4 scale (Coder B empty; see above)
    final_valence                      value applied by the pipeline; zero items are skipped
    note                               reason recorded for the rating

## Options

`code/pipeline.py` accepts `--data`, `--mwe`, `--domain`, `--sentiment-out`, `--output` and
`--figures`. `--domain ""` reruns the analysis without the domain layer.

## Known limitations

- The domain layer rests on one documented coding reviewed by one author, not on independent
  double coding.
- A word absent from VADER that occurs fewer than twelve times and is not on the a priori list was
  never reviewed and carries no valence.
- The measure is lexical throughout; comparison with a transformer-based classifier would show how
  far the trajectories depend on the lexicon.

## Licence

- **Code** (`code/*.py`): MIT License; see `LICENSE`.
- **Derived data** (`data/sentiment`, `output`, `figures`, `lexicon_coding`, `supplementary`, and the
  lexicon files `code/mwe_inventory.csv` and `code/domain_lexicon.csv`): Creative Commons
  Attribution-NonCommercial 4.0 International (CC BY-NC 4.0,
  https://creativecommons.org/licenses/by-nc/4.0/); see `LICENSE-DATA.md`. Sentences quoted from
  the reports inside these files (the `sentence` columns and the concordance lines) remain subject
  to the terms of the issuing institutions, including CC BY-NC-ND 4.0 for Amnesty International
  text, and may not be adapted where those terms forbid it.
- **Source texts** (`data/original_data`): not covered by either licence; they keep the terms set
  out in "Source texts".
