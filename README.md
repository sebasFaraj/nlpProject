# From Casual to Literary: South American Spanish Style Transfer

CSE 40657 final project. The task is to rewrite casual, error-prone Spanish as literary South
American prose. There is no parallel corpus for this, so we built one. We took 4,200 sentences
from seven novels by five South American authors and had GPT-5-mini rewrite each one as casual
Spanish. A script then added typing errors to about half of the casual versions. Each pair
(casual input → original sentence) is one training example. We fine-tuned mT5-base and
Qwen3-1.7B (LoRA) on these pairs, compared them with Gemini, Qwen3 zero-shot and a copy-input
baseline, and scored the outputs with automatic metrics and a blind human evaluation.

## Setup

Python 3.11 locally. Fine-tuning ran on a Colab T4 GPU.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

Only two steps need API keys. Put them in a `.env` file in the repo root:

```
OPENAI_API_KEY=...   # src.data.generate (GPT-5-mini)
GEMINI_API_KEY=...   # src.baseline.baseline (gemini-3.8-flash)
# optional: OPENAI_MODEL, GEMINI_MODEL to override the defaults
```

Fine-tuning and `predict.py` need a GPU. Every other step runs on a laptop CPU.

Run every command from the repo root. The scripts are run as modules (`python -m src...`).
All intermediate files are in the repo, so you can start at any stage. To check the reported
numbers, the evaluation steps alone are enough.

## Data

The source novels are copyrighted and are **not included**: `data/pdfs/` and `data/raw/` are
git-ignored. `data/sources.csv` lists the seven works. The sampled sentences derived from them
(`data/clean/`, `data/synthetic/`, `data/splits/`) are included so the results can be
reproduced.

1. **PDF to text.** Reads `data/pdfs/<author>_<work>.pdf` and writes `data/raw/<author>_<work>.txt`.
   Afterwards, remove the front matter (title page, prologue, contents) by hand.
   ```
   python -m src.data.pdf_to_text
   ```
2. **Extract sentences**, once per book. This step cleans the text, splits it with spaCy, drops
   dialogue, fragments and sentences with digits, keeps 8–40 words, and samples 600 sentences
   (seed 42). It writes `data/clean/literary_sentences.csv`, `data/clean/filter_counts.json` and
   `results/data/data_stats.txt`.
   ```
   python -m src.data.extract_sentences data/raw/borges_ficciones.txt \
       --author "Jorge Luis Borges" --country Argentina --work "Ficciones"
   ```
3. **Generate casual rewrites** with GPT-5-mini (OpenAI key; resumes if interrupted). The prompt
   is in `src/data/prompts/generation_prompt.txt`. This step writes
   `data/synthetic/intermediate/pairs_raw.csv` and `results/data/generation_log.txt`, then runs
   step 4 automatically.
   ```
   python -m src.data.generate
   ```
4. **Add typing errors** to half of the inputs (missing accents, lowercase start, missing ¿/¡ or
   final period; seed 42). Writes `data/synthetic/pairs.csv`.
   ```
   python -m src.data.add_errors
   ```
5. **Filter** out pairs whose casual version is too similar to the original (>0.85) or has a
   length ratio outside 30–150%. Writes `data/synthetic/pairs_filtered.csv` (3,186 pairs),
   `results/data/filter_stats.txt` and `results/data/manual_review_sample.csv`.
   ```
   python -m src.data.filter_pairs
   ```
6. **Split** 80/10/10 (seed 42) into 2,548 / 318 / 320 pairs. Writes
   `data/splits/{train,val,test}.csv` and `results/data/split_stats.txt`.
   ```
   python -m src.data.make_splits
   ```
7. **Texting abbreviations** (q, xq, tmb, x, pa, jaja, …). The first command writes the test
   slice `data/splits/test_abbrev.csv`: 182 test inputs with abbreviations added, 30 of them using
   abbreviations unseen in training. The second writes `data/splits/train_abbrev.csv`: the
   training set plus 1,087 abbreviated copies that use only q, x, pa and jaja. Stats go to
   `results/data/abbrev_stats.txt` and `train_abbrev_stats.txt`.
   ```
   python -m src.data.make_abbrev
   python -m src.data.make_abbrev --train
   ```

`data/own/own_sentences.csv` holds 31 casual sentences we wrote ourselves. They have no
reference.

## Baselines

Gemini zero-shot and 5-shot (temperature 0, shots drawn from train with seed 42) need the Gemini
key and resume if interrupted.

```
python -m src.baseline.baseline                    # test set
python -m src.baseline.baseline --set test_abbrev
python -m src.baseline.baseline --set own
```

On `test` this writes `results/baseline/copy_input.csv`, `baseline_zeroshot.csv`,
`baseline_fewshot.csv` and `baseline_log.txt`, which holds the exact model and prompts. The other
sets go to `results/outputs/gemini_{zeroshot,fewshot}__<set>.csv` and
`results/baseline/baseline_log_<set>.txt`. `--limit 10` does a short trial run.

## Fine-tuning (GPU)

`notebooks/Block1_Train_Generate.ipynb` is the Colab notebook we ran on a T4. It clones the repo
into Google Drive, saves checkpoints to Drive, and runs the commands below in order, with their
logs. The equivalent commands are:

```
# mT5-base, full fine-tuning, up to 8 epochs
python -m src.models.finetune --model mt5 --lr 1e-4 --ckpt-root <ckpt_dir>
python -m src.models.finetune --model mt5 --lr 3e-4 --ckpt-root <ckpt_dir>
# Qwen3-1.7B with LoRA (r=16, alpha=32), up to 3 epochs
python -m src.models.finetune --model qwen --lr 1e-4 --ckpt-root <ckpt_dir>
python -m src.models.finetune --model qwen --lr 5e-4 --ckpt-root <ckpt_dir>
# same settings as the best run, trained on train_abbrev.csv
python -m src.models.finetune --model qwen --lr 5e-4 --train-file data/splits/train_abbrev.csv \
    --tag abbr --ckpt-root <ckpt_dir>
```

After each epoch, `finetune.py` rewrites the validation set and keeps the epoch with the best
validation BLEU in `<ckpt_dir>/<model>_lr<lr>[_tag]/`. It logs every epoch to
`results/finetune/finetune_log.csv`. Use `--smoke` for a 1-epoch run on 64 pairs that saves
nothing. The best runs were mT5 lr 3e-4 (epoch 8) and Qwen3 lr 5e-4 (epoch 1).

`predict.py` loads the best run for a system from the log and rewrites test, test_abbrev and
own. It writes `results/outputs/<system>__<set>.csv` and adds a line to
`results/finetune/predict_log.csv`.

```
python -m src.models.predict --system mt5_ft --ckpt-root <ckpt_dir>
python -m src.models.predict --system qwen_ft --ckpt-root <ckpt_dir>
python -m src.models.predict --system qwen_zeroshot
python -m src.models.predict --system qwen_ft_abbr --ckpt-root <ckpt_dir>
```

## Automatic evaluation

```
python -m src.evaluation.evaluate_all
python -m src.evaluation.change_from_input
python -m src.evaluation.evaluate          # baselines only (metrics.csv)
```

- `evaluate_all` scores every system on every set and writes four files to `results/metrics/`:
  - `metrics_all.csv`: BLEU, chrF, ROUGE-L, BERTScore, length, Spain-only forms and leftover
    abbreviations.
  - `metrics_by_errors.csv`: test inputs with vs. without added errors.
  - `metrics_by_abbrev.csv`: per abbreviation, split by whether the abbreviation was seen in
    training.
  - `per_sentence.csv`: sentence-level scores.

  It takes a few minutes on CPU. `--no-bertscore` skips BERTScore. BERTScore on CPU can differ
  from the GPU values in the last decimal.
- `change_from_input` measures how much each system changes its input: similarity to the input
  after normalizing accents and punctuation, plus the share of outputs left unchanged,
  surface-only and rewritten. It writes `results/metrics/change_from_input.csv`.
- `evaluate` scores the three baseline files and writes `results/metrics/metrics.csv` and
  `spain_forms_hits.csv`.

Error analysis of the few-shot baseline: `sample` picks 30 outputs into
`results/error_analysis/error_analysis.csv`, which we labeled by hand. Running `sample` again
overwrites the labels. `count` writes `error_categories.csv`, `error_categories.png` and
`examples_for_slides.txt`.

```
python -m src.evaluation.error_analysis count
```

## Human evaluation

The human evaluation uses 40 sentences: the 30 test sentences from the error analysis plus 10 of
our own. Each sentence was rewritten by every system. Three raters scored each output from 1 to
10 and gave it one error category, blind to the system.

```
python -m src.evaluation.make_rating_sheet --raters martin sebastian vera
python -m src.evaluation.make_rating_sheet --add qwen_zeroshot
python -m src.evaluation.human_analysis
```

- `make_rating_sheet` writes `results/human_eval/ratings.xlsx` and `key.csv`, which maps each
  item to its system(s). Identical outputs from different systems are shown once.
- `--add` appends another system's outputs to an existing sheet, mixed with 20 repeated items so
  the new block stays blind.
- `human_analysis` reads the filled-in sheet and writes everything else in `results/human_eval/`:
  - `human_scores.csv`: raw and per-rater z-normalized means.
  - `human_scores_by_rater.csv`
  - `human_categories.csv`: majority category.
  - `agreement.txt`: Krippendorff's α, Fleiss' κ, and each rater's ranking.
  - `metric_correlation.csv`: Spearman correlation between each metric and the human score.

## Figures

```
python -m src.evaluation.make_figures            # human_vs_bleu, rater_agreement, error_categories
python -m src.evaluation.make_pipeline_diagram   # pipeline.png/.svg (poster)
python -m src.evaluation.make_pipeline_figure    # pipeline_report.pdf/.png (report)
```

All three write to `results/figures/`. `make_figures` reads the human evaluation and
`metrics_all.csv`.

## Main results

Test set (320 pairs, one reference each) and human scores (40 outputs per system, mean of 3
raters):

| System | BLEU | chrF | ROUGE-L | BERTScore | Human (1–10) |
|---|---|---|---|---|---|
| Copy input | 33.92 | 57.09 | 0.594 | 0.866 | 4.58 |
| Gemini zero-shot | 23.17 | 51.47 | 0.505 | 0.836 | 7.53 |
| Gemini few-shot | 35.37 | 58.84 | 0.597 | 0.871 | 7.62 |
| Qwen3 zero-shot | 32.16 | 56.22 | 0.583 | 0.870 | 6.86 |
| mT5 fine-tuned | 35.95 | 57.29 | 0.605 | 0.877 | 5.42 |
| Qwen3 fine-tuned | 37.52 | 58.43 | 0.616 | 0.881 | 6.74 |
| Qwen3 fine-tuned + abbrev. | 36.90 | 58.14 | 0.613 | 0.879 | – |

Fine-tuned Qwen3 has the best automatic scores, but raters prefer both Gemini systems. All
three raters rank Gemini above every fine-tuned model, and prompted Qwen3 is rated about the same
as fine-tuned Qwen3 (6.86 vs. 6.74). At the sentence level, none of the metrics correlates with
the human scores (|Spearman| ≤ 0.06).

## Repository layout

```
data/
  sources.csv            the seven works
  pdfs/, raw/            book PDFs and text (copyrighted; not included)
  clean/                 sampled literary sentences, filter counts
  synthetic/             pairs.csv, pairs_filtered.csv; intermediate/pairs_raw.csv
  splits/                train, val, test, test_abbrev, train_abbrev
  own/                   our own casual sentences (no reference)
notebooks/
  Block1_Train_Generate.ipynb   Colab: fine-tuning, prediction, scoring
src/
  common.py              API clients with retries, resumable parallel runner
  data/                  pdf_to_text, extract_sentences, generate, add_errors, filter_pairs,
                         make_splits, make_abbrev, prompts/generation_prompt.txt
  baseline/              baseline.py
  models/                ft_common.py, finetune.py, predict.py
  evaluation/            evaluate, evaluate_all, change_from_input, error_analysis,
                         make_rating_sheet, human_analysis, make_figures,
                         make_pipeline_diagram, make_pipeline_figure
results/
  data/                  dataset statistics and generation log
  baseline/              Gemini and copy-input outputs on test, prompt logs
  outputs/               <system>__<set>.csv for all other systems and sets
  finetune/              training and prediction logs
  metrics/               automatic metrics
  error_analysis/        labeled baseline errors; human_eval_examples.csv and jaja_check.csv
                         were put together from the outputs for the report
  human_eval/            rating sheet, key, human scores and agreement
  figures/               poster and report figures
```

## Limitations

- The casual inputs are LLM-generated and may not match how people really write.
- There is one reference per input, which keeps the automatic metrics low.
- Every book appears in every split, so the test set does not measure transfer to new authors.
