# AdaptiveGenRec

**Budget-Aware Generative Retrieval via Incremental Value Estimation**

**English** · [简体中文](README_CN.md)

[Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Limitations](#limitations)

## Overview

A generative retriever may recover a missing item, duplicate an existing hit, or displace the target from the final list. With a fixed list length and a limited number of model calls, the key decision is which requests benefit from generation.

AdaptiveGenRec studies this decision in next-item recommendation. It uses the Semantic IDs (SIDs) and data splits from [MiniOneRec](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1). For each request, a router estimates the change in hit probability from supplementing the base list with generated items instead of popular ones. An item-level ranker then selects which items to retain or replace.

**Main result.** On 4,405 Amazon Industrial and Scientific test requests, routing 2,202 requests to Qwen achieved **18.46% HR@20**, **0.261 percentage points** above the expected hit rate of random routing with the same call budget.

## Contributions

- **Request routing.** Estimate the probabilities of gaining and losing a hit separately using only features available before generation.
- **Candidate replacement.** Protect high-ranked, long-tail and shared items, then choose how many remaining positions to replace for each request.
- **Paired evaluation.** Replay both candidate sources on the same requests to distinguish newly recovered targets from targets retained in the final list.

## Method

![SID and ItemCF form the base list. Routing selects Qwen or popularity, then a ranker produces the final top 20.](docs/figures/framework-en.svg)

**Figure 1. Retrieval and adaptive fusion.** The router allocates calls using features available before generation. The ranker makes a separate decision about how many items to replace.

### Retrieval and generation

The [base retriever](src/adaptivegenrec/recall.py) combines SID prefix matches and item co-occurrence scores using reciprocal rank fusion (RRF). The [generator](src/adaptivegenrec/generation.py) fine-tunes Qwen2.5-0.5B with LoRA for next-item SID prediction and title-to-SID mapping. A prefix trie constrains beam search to valid SID paths (beam width 32). The system maps paths back to items and excludes previously observed items.

### Incremental value and call allocation

Let $Y_g$ and $Y_p$ indicate whether the target appears in the final top 20 after reranking with generated or popularity-based candidates, respectively. Given the pre-generation features $x$, the expected change in hit rate is

$$
\Delta(x) = \mathbb{E}[Y_g-Y_p \mid X=x]
= P(Y_g=1,Y_p=0 \mid x) - P(Y_g=0,Y_p=1 \mid x).
$$

The [router](src/adaptivegenrec/routing.py) estimates the two probabilities with separate logistic regressions. Its 15 features include recent interest concentration, item popularity, ItemCF scores and overlap between the base retrievers. Training uses five-fold cross-fitting grouped by user.

For fold $f$ with $N_f$ requests and a quota of $B_f$ calls, $z_i=1$ assigns request $i$ to Qwen. With equal call costs, assigning the $B_f$ calls to the requests with the highest estimated net gains solves

$$
\max_z \sum_i z_i\widehat{\Delta}(x_i)\quad \text{s.t.} \quad \sum_i z_i=B_f, \quad z_i\in\{0,1\}.
$$

### Candidate replacement

Each branch has its own [ranker](src/adaptivegenrec/ranker.py). The first 10 positions in the base list are fixed. Long-tail items and items retrieved by both the base and supplemental lists are also protected. The ranker pairs the highest-scoring new items with the lowest-scoring eligible incumbents and maximizes the cumulative score difference over all replacement counts, including zero.

## Results

### Matched-budget routing

The Industrial test set contains 4,405 requests from 1,983 users after excluding targets already in the visible history. Each request has one target. HR@20 is the fraction of requests whose target appears in the final 20 items. The 146 requests whose targets fall outside the training catalog count as misses.

| Policy | Simulated Qwen calls | Hits | HR@20 |
|---|---:|---:|---:|
| SID + ItemCF | 0 | 748 | 16.98% |
| Popularity for all requests | 0 | 799 | 18.14% |
| Generation for all requests | 4,405 | 804 | 18.25% |
| Random routing, 50% (expectation) | 2,202 | 801.50 | 18.20% |
| **AdaptiveGenRec, 50%** | **2,202** | **813** | **18.46%** |

The full system gained 65 hits over SID + ItemCF, an **8.69% relative improvement**. This comparison includes candidate supplementation and reranking. To isolate the allocation decision, the primary comparison holds each fold's call count fixed and computes the exact expectation under random assignment.

Adaptive routing exceeded the random baseline by **0.261 percentage points**. With 10,000 paired bootstrap draws per grouping, the 95% interval was [0.024, 0.484] percentage points when resampling users and [−0.078, 0.649] when resampling target items. The item-level interval includes zero.

### Budget sensitivity

![HR@20 at seven budgets. At 50%, adaptive routing reaches 18.46% against a random expectation of 18.20%.](docs/figures/budget-en.svg)

**Figure 2. Hit rate by generation budget.** Shading marks the prespecified 50% budget. The dashed line shows the random expectation at matched call counts within each fold. Lines connect measured budgets for readability.

| Qwen budget | Calls | Hits | HR@20 | Difference vs. random (pp) |
|---:|---:|---:|---:|---:|
| 0% | 0 | 799 | 18.14% | 0.000 |
| 10% | 441 | 813 | 18.46% | +0.306 |
| 25% | 1,101 | 817 | 18.55% | +0.380 |
| 50% | 2,202 | 813 | 18.46% | +0.261 |
| 75% | 3,304 | 809 | 18.37% | +0.142 |
| 90% | 3,965 | 806 | 18.30% | +0.057 |
| 100% | 4,405 | 804 | 18.25% | 0.000 |

The primary budget was 50%. In a subsequent analysis, 25% and 75% tied at 711 validation hits. The lower budget was selected to reduce calls. The 25% result remains exploratory because the test split had already been used in earlier experiments.

### Attribution of changes in hits

![A net gain of 11 hits when the base list contained the target and 3 when it did not, for 14 additional hits overall.](docs/figures/attribution-en.svg)

**Figure 3. Paired changes by base-list hit status.** The comparison is between 50% adaptive routing and popularity supplementation for every request. Blue counts hits unique to adaptive routing and red counts hits unique to popularity. Group sizes include 4,349 requests with identical hit outcomes.

Compared with popularity for all requests, adaptive routing gained 14 hits on balance. Of these, 11 came from retaining targets already present in the base list and 3 from recovering missing targets. This breakdown does not isolate the effect of the protection rule.

### Base retrieval

Each method fills up to 40 personalized slots and completes the list of 50 by popularity. Fusion parameters are selected separately on each validation split. All scores below are Recall@50 before generative augmentation.

| Evaluation split | Requests | Original SID | ItemCF | SID + ItemCF |
|---|---:|---:|---:|---:|
| Industrial | 4,405 | 20.32% | 19.75% | **22.63%** |
| Office Products | 4,747 | 18.62% | 21.38% | **22.65%** |
| Industrial, last interactions held out | 5,904 | 18.77% | 20.07% | **22.24%** |

With 25 personalized slots on Industrial, adding ItemCF increased hits from 884 to 985 and Recall@50 from 20.07% to 22.36%.

[Routing results](reports/routing.json) · [Retrieval results](reports/retrieval.json) · [Evaluation notes (Chinese)](docs/evidence.md)

## Quick start

Run from the repository root with Python 3.10 or 3.11. The demo uses four synthetic requests and requires no datasets or model weights. Its output is in Chinese.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m adaptivegenrec.demo
python -m unittest discover -s tests
```

## Reproduction

**Base retrieval.** Obtain the [pinned Amazon data](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data/Amazon). Set the local path below and use a fresh destination directory. The preparation script checks the inputs against the [checksum manifest](scripts/inputs.json).

```bash
AMAZON="/path/to/MiniOneRec/data/Amazon"
python scripts/prepare_data.py "$AMAZON" data
python -m adaptivegenrec.run_improvement --data-dir data --output outputs/industrial.json
```

**Generation and routing.** After preparing Industrial, use Python 3.10, a local [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) checkpoint and a BF16-capable device. The reference run used Apple MPS. Start with unused adapter and beam output directories.

```bash
python -m pip install -e '.[generation]'
BASE="/path/to/Qwen2.5-0.5B"
python -m adaptivegenrec.generation train --checkpoint "$BASE" --device mps
python -m adaptivegenrec.generation decode --checkpoint "$BASE" --device mps
python -m adaptivegenrec.replay
```

The [replay script](src/adaptivegenrec/replay.py) fits the rankers and router on validation predictions, freezes them and evaluates the test split. See the [reproduction guide (Chinese)](docs/reproduction.md) for the cache format and additional retrieval splits.

Run `python scripts/plot_figures.py` from the repository root to regenerate all English and Chinese SVG figures from the [budget curves](reports/routing.json) and [attribution counts](reports/attribution.json). The plotting script uses only the Python standard library.

## Repository structure

| Path | Contents |
|---|---|
| [src/adaptivegenrec/](src/adaptivegenrec/) | Retrieval, generation, routing, reranking and evaluation |
| [scripts/](scripts/) | Input verification, split construction and reference checks |
| [reports/](reports/) | Aggregate metrics and confidence intervals |
| [tests/](tests/) | Unit tests for the core algorithms |
| [docs/](docs/) | Chinese [request walkthrough](docs/walkthrough.md), reproduction guide and analysis |

## Limitations

- Both branches were evaluated offline. Call counts represent allocation budgets. Online latency, throughput and user outcomes were not measured.
- The routing results use cached predictions. Fresh training and decoding may change beam rankings. Only base retrieval was evaluated on Office Products and the additional holdout split.
- The repository excludes raw datasets, model weights and request-level predictions. Exploratory RQ-VAE, GRPO and hard-negative experiments are documented separately and are outside the main implementation.

## Acknowledgements

[MiniOneRec](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) provides the SID index and Amazon splits. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) is the base language model. This repository focuses on retrieval and routing and covers only part of the original MiniOneRec training pipeline. See [NOTICE.md](NOTICE.md) for provenance and distribution scope.
