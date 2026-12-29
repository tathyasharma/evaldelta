# evaldelta

**Did that change make the RAG system worse, or is the score just noisy?**

You edit a prompt or swap a model, and the score on your test set moves from 80% to 87%. With a small
test set that can easily be luck. evaldelta compares two versions on the same cases and returns one of
three answers: **PASS**, **FAIL** or **INCONCLUSIVE, you need about N cases**. It runs in CI and blocks a
merge only when the evidence supports it.

## Why I built it

My earlier project, [medassist-agent](https://github.com/tathyasharma/medassist-agent), is a medical RAG
agent scored on 15 medical cases. The rewrite moved top-3 accuracy from 12/15 to 14/15, which looked like
progress. Running the paired results through this tool: 3 cases improved, 1 got worse, exact McNemar
p = 0.63, and a 95% interval from 13 points worse to 37 points better. A true gain of that size would
need about 116 cases to detect reliably. I could not tell which version was better, so I built something
that says so.

## A small test set misleads you

I took a change with a known effect: replacing BM25 with dense retrieval loses 5.2 points of hit rate on
2,000 questions. Then I drew smaller test sets from those results, 2,000 times per size, and recorded what
each rule would have decided. The last two columns repeat this with the real difference removed.

| Cases | Real loss: score comparison ships it | Real loss: gate passes it | Real loss: gate fails it | No difference: score comparison blocks it | No difference: gate fails it |
|---|---|---|---|---|---|
| 20 | 37.9% | 1.5% | 2.4% | 39.5% | 0.6% |
| 50 | 22.4% | 2.5% | 11.7% | 42.2% | 1.5% |
| 100 | 11.6% | 2.1% | 23.6% | 44.8% | 1.8% |
| 200 | 3.8% | 2.5% | 44.9% | 44.4% | 2.8% |
| 500 | 0.3% | 2.4% | 83.5% | 46.9% | 2.8% |
| 1000 | 0.0% | 2.0% | 97.8% | 48.9% | 1.7% |
| 2000 | 0.0% | 1.6% | 98.5% | 49.1% | 0.1% |

- With 20 cases, the usual rule of "ship it if the score did not drop" ships the real regression 38% of
  the time, and blocks an equally good version 40% of the time.
- More data does not fix that rule for equal versions. It stays close to a coin flip at any size.
- The gate wrongly fails an equally good version in fewer than 3% of trials at every size. With few cases
  it mostly answers INCONCLUSIVE, which is the honest answer.

Reproduce with `python scripts/small_sample_study.py` (a few seconds, no model needed). `scripts/results_tables.py`
prints the tables below from the saved runs.

## How it works

```
test set (hashed) --> retriever --> passages --> model --> answer
                          |                                  |
                   retrieval scores                   answer scores
                          |                                  |
                          +------ run.json, per case --------+
                                        |
        baseline run.json --> paired comparison --> PASS / FAIL / INCONCLUSIVE
```

- **Versioned test sets.** Each run stores a hash of the test set and corpus. Runs on different data are
  refused, not compared.
- **Retrieval and generation are scored separately.** Each failed case is blamed on one stage: passage not
  retrieved, passage found but answer wrong, or should have declined.
- **Paired statistics.** Both versions see the same questions, so only the cases where they disagree carry
  information. Pass/fail metrics use the exact McNemar test and the Agresti-Min interval. Graded metrics use
  a bootstrap interval and a sign-flip test. Gated metrics share the error budget (Bonferroni).
- **Three verdicts.** With an allowed loss of 5 points: PASS when the interval rules out a larger loss, FAIL
  when the whole interval is below zero and a larger loss is possible, INCONCLUSIVE otherwise.

## Results: four changes to one RAG system

300 SQuAD 2.0 questions over 1,204 paragraphs. 200 can be answered and 100 cannot, so the right move there
is to decline. Every model runs on 4 CPU cores with greedy decoding.

| Version | Passage found | Answered right | Declined right | Correct overall | Change in correct (interval) | Verdict |
|---|---|---|---|---|---|---|
| Baseline: Qwen2.5 0.5B, BM25, 3 passages | 91.0% | 58.0% | 13.0% | 43.0% | | |
| Swap in SmolLM2 360M | 91.0% | 43.5% | 1.0% | 29.3% | -13.7 (-19.5 to -7.6) | FAIL |
| Remove the instruction to decline | 91.0% | 63.0% | 0.0% | 42.0% | -1.0 (-5.3 to +3.3) | INCONCLUSIVE |
| Send 1 passage instead of 3 | 82.0% | 58.5% | 13.0% | 43.3% | +0.3 (-5.1 to +5.8) | FAIL |
| Hybrid retrieval instead of BM25 | 92.0% | 57.0% | 10.0% | 41.3% | -1.7 (-6.1 to +2.8) | INCONCLUSIVE |

What the per-stage scores show:

- **SmolLM2:** the retriever is unchanged, so the whole 13.7 point loss comes from generation.
- **No instruction to decline:** the overall score barely moves, but two real effects cancel out. The model
  answers more of the answerable questions (58% to 63%) and stops declining altogether (13% to 0%). An
  overall score can hide that, so `--gate retrieval_hit correct declined_right` puts declining under the
  gate too, and the verdict becomes FAIL. Pick the gated metrics before looking at the results.
- **One passage:** retrieval drops 9 points, yet answers do not get measurably worse. A model this small
  seems to be helped as much by less clutter as it is hurt by missing passages. That explanation is my
  reading, not something these runs prove.
- **Every version is bad at declining.** The best one declines 13 of 100 unanswerable questions.
- **Hybrid retrieval:** on these 200 answerable questions the gain is 1 point and could be noise. On the 2,000
  questions below it is 2.1 points and clearly above zero. The larger set is what makes the call possible.

The model swap, as it appears in the HTML report ([full file](reports/smollm2_vs_baseline.html)):

![Report for the SmolLM2 swap: overall correctness drops 13.7 points and the gate fails](docs/report.png)

Retrieval alone, on 2,000 other questions, top 3 passages:

| Retriever | Passage found | Change (interval) | Verdict |
|---|---|---|---|
| BM25 | 89.8% | | |
| BM25 without stopwords | 90.3% | +0.5 (-0.1 to +1.2) | PASS |
| Dense (MiniLM) | 84.6% | -5.2 (-6.9 to -3.4) | FAIL |
| Hybrid of BM25 and dense | 92.0% | +2.1 (+0.9 to +3.4) | PASS |

SQuAD questions were written by people looking at the paragraph, so they share words with it. That favours
BM25, and the dense result may not carry over to real user queries.

## Can the scorer be trusted?

A gate is only as good as its scorer. I checked each one against 600 answers that human annotators marked
right or wrong in the public [EVOUNA](https://github.com/wangcunxiang/QA-Eval) dataset.

| Scorer | Agreement | Kappa (95% interval) | Wrong passed | Right failed |
|---|---|---|---|---|
| exact match | 38.2% | 0.10 (0.07 to 0.12) | 0 | 371 |
| token F1 >= 0.5 | 43.2% | 0.14 (0.11 to 0.17) | 1 | 340 |
| contains gold answer | 81.7% | 0.60 (0.54 to 0.66) | 3 | 107 |
| always says correct | 75.3% | 0.00 (0.00 to 0.00) | 148 | 0 |
| LLM judge: llama3.2-1b | 53.5% | 0.09 (0.02 to 0.15) | 58 | 221 |
| LLM judge: qwen2.5-0.5b | 82.7% | 0.53 (0.45 to 0.61) | 54 | 50 |

Kappa is agreement corrected for chance: 0 is no better than guessing, 1 is perfect.

- **The same judge prompt works for one model and fails for another.** Qwen2.5 0.5B agrees with people 82.7%
  of the time. Llama 3.2 1B, a larger model, manages 53.5%, worse than a rule that always says "correct".
  Without human labels I could not have known which one to trust.
- **Raw agreement can mislead.** The Qwen judge has slightly higher agreement than looking for the gold answer
  in the reply, but it passes 54 of the 148 wrong answers, against 3. Three quarters of these answers are
  right, so a lenient judge looks good. Kappa corrects for that, though the two kappa intervals overlap.
- **The gate looks for the gold answer**, because letting wrong answers through is the costlier mistake here.
  Its weakness is the opposite: it fails 107 right answers that are phrased differently, so absolute scores
  are too low. Both versions in a comparison are marked by the same rule.
- These labels cover general knowledge answers, not this exact SQuAD setup, and each judge was tried with one
  prompt.

## Use it

```bash
pip install -e ".[dev]"          # the core needs only numpy
pytest                           # 45 tests, a few seconds

# compare two saved runs and write an HTML report
evaldelta compare runs/baseline.json runs/no_abstain.json --html report.html

# how big should the test set be?
evaldelta power --effect 0.05 --disagreement 0.16
```

To run the models yourself (about 2.2 GB of downloads):

```bash
pip install -e ".[dense,local]"
python scripts/fetch_models.py
evaldelta run configs/baseline.toml --out runs/baseline.json
```

`configs/example_http.toml` points the same pipeline at any OpenAI-compatible server.

`compare` exits with 0 for PASS, 1 for FAIL and 2 for INCONCLUSIVE. Use `--margin` to set the allowed loss
and `--allow-inconclusive` if a small test set should not block a merge.
[`ci.yml`](.github/workflows/ci.yml) runs the tests, re-runs the retriever on 2,000 questions, gates it
against the committed baseline, and checks that the gate still catches a known regression.

## Layout

| File | Job |
|---|---|
| `evaldelta/stats.py` | Tests, intervals, sample size, kappa |
| `evaldelta/compare.py` | Verdict, flipped cases, failure breakdown |
| `evaldelta/retrieval.py` | BM25, dense and hybrid search |
| `evaldelta/scoring.py` | Per-case scores |
| `evaldelta/runner.py`, `models.py` | Run a configuration with a local or hosted model |
| `evaldelta/report.py`, `cli.py` | HTML and Markdown reports, command line |
| `evaldelta/judge.py` | Scorers against human labels |
| `evaldelta/simulate.py` | The small test set study |
| `configs/`, `runs/`, `data/` | Every configuration, saved result and input behind the numbers above |

## Limits

- The language models are small (0.36B to 1.2B parameters) because everything runs on a CPU. The absolute
  scores say nothing about larger models. The comparison method does not depend on model size.
- Each version was run once with greedy decoding. With sampling, repeated runs of the same version would add
  variation that this tool does not model yet.
- Some of the 100 unanswerable questions might be answered by a different paragraph in the corpus. SQuAD only
  guarantees that the original paragraph does not answer them.
- The Agresti-Min interval and the sample size formula are approximations. The tests check both by simulation.

## Data

SQuAD 2.0 (CC BY-SA 4.0) and EVOUNA (Apache-2.0). Details in [`data/README.md`](data/README.md). Code is MIT.
