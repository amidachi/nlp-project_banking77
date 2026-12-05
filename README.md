# When should a banking chatbot defer to a human?

NLP Course Final Project · Autumn 2026 · Karatorgayeva Dina, Alisheva Anel, Lain Adema

This project studies **selective intent routing**. Given a banking support request, a classifier proposes one of 77 intents. A separate score determines whether to accept that prediction or defer the request to an operator. The main English experiment tests whether agreement with nearby training examples improves routing when a customer adds greetings and polite phrases. A supplementary Kazakh pilot evaluates transfer of those English-fitted classifiers and thresholds without Kazakh tuning.

[Read the project report (PDF)](output/pdf/banking77-report.pdf)

## Results

The official test has 3,080 examples. The second condition wraps the same messages in six deterministic greeting and closing patterns with inherited labels.

| Classification method | Original accuracy | With polite wrappers |
| --- | ---: | ---: |
| Majority class | 1.30% | 1.30% |
| Word + character TF-IDF | 90.45% | 88.12% |
| Frozen BGE-small | 93.05% | 84.64% |
| BGE-small cosine 1-nearest-neighbor | 92.34% | 81.59% |
| TF-IDF + BGE probability fusion | **93.57%** | 86.59% |

Within each encoder experiment, all routing variants use the same fusion predictions. The nominal error target is 5% on the independent calibration set. The two tables above and below describe the BGE-small baseline.

| Routing policy | Original coverage | Original accepted error | With wrappers coverage | With wrappers accepted error |
| --- | ---: | ---: | ---: | ---: |
| Maximum probability | 93.70% | 3.78% | 77.05% | 4.55% |
| Probability margin | 93.99% | 3.94% | 80.52% | 5.04% |
| Neighbor agreement | 93.70% | 3.47% | 81.85% | 4.20% |
| Learned gate without neighbors | 93.90% | 3.94% | 80.52% | 5.04% |
| Learned gate with neighbors | **95.06%** | 3.76% | **84.58%** | 4.72% |

On wrapped inputs, the gate with neighbors had the lowest AURC of the five policies (0.02006) and accepted 2,605 of 3,080 requests with 123 errors. The 95% Wilson interval for accepted error was 3.97% to 5.60%. Compared with the learned gate without neighbors, coverage increased by 4.06 percentage points (paired bootstrap 95% CI 2.99 to 5.16) and AURC decreased by 0.00561 (95% CI for the change −0.00697 to −0.00433). The intervals describe test-row variation with the fitted models and thresholds held fixed.

Cheng et al. report 89.63% coverage, 2.65% accepted error and AURC 0.01044 on the original BANKING77 test. Their MiniLM classifier, ten-run averaging and simultaneous binomial calibration limit direct comparison with this project's single-split result. [Cheng et al., Tables II and III](https://arxiv.org/html/2610.00262v1)

With all 10,003 official training rows, the original fusion reaches **93.60%** on the official test. The development-selected follow-up combines 10% TF-IDF with 30% each BGE-small, BGE-base, and E5-base-v2. It reaches **94.51%** (2,911 / 3,080), with 28 additional correct predictions. Published comparisons include 94.10% for [RoBERTa-base](https://aclanthology.org/2021.naacl-industry.38/) and 94.94% for [SPACE-3](https://arxiv.org/abs/2209.06664).

## Comparison with 2025-2026 encoders

Every row uses the same 8,006 fit, 999 development, 998 calibration and 3,080 paired test examples. Each encoder has independently fitted heads, fusion weights and gates. Models remain frozen.

| Encoder | Linear original | Linear wrapped | Cosine 1-NN wrapped | Fusion wrapped |
| --- | ---: | ---: | ---: | ---: |
| BGE-small | 93.05% | 84.64% | 81.59% | 86.59% |
| Qwen3-Embedding-0.6B | 88.93% | 85.36% | 82.56% | 89.35% |
| EmbeddingGemma-300M | 94.16% | 91.88% | 93.18% | 92.56% |
| Jina v5 Nano (classification) | 91.62% | 89.09% | 88.90% | 90.88% |

| Fusion encoder / gate with neighbors | Wrapped coverage | Accepted error | Wrapped AURC |
| --- | ---: | ---: | ---: |
| BGE-small | 84.58% | 4.72% | 0.02006 |
| Qwen3-Embedding-0.6B | 87.47% | 5.20% | 0.01678 |
| EmbeddingGemma-300M | 99.19% | 6.87% | 0.01098 |
| Jina v5 Nano (classification) | 97.60% | 7.98% | 0.01391 |

The 5% constraint is empirical calibration error. It does not guarantee a 5% test error rate. Coverage must be assessed alongside accepted error. The report compares all five routing policies per encoder and includes 10,000-draw paired bootstrap intervals for the neighbor ablations.

The preset uniform average of six linear semantic heads reaches **95.26%** on the full-training official test (2,934 / 3,080). It exceeds the cited SPACE-3 point score of 94.94% by 0.32 percentage points. This predefined baseline is evaluated separately from the development-selected candidate.

The development-selected six-encoder classification follow-up reaches **94.29%** on the official test after refitting on all training rows (2,904 / 3,080). Its nonzero probability weights (rounded to three decimals) are: embeddinggemma=1.000.

These extensions were added after the initial test evaluation. Fusion weights and ensemble components are selected on grouped development data. The report documents the independent routing and full-training classification protocols.

## Kazakh synthetic pilot with author-confirmed review

A supplementary [Kazakh pilot](data/kazakh_pilot/) contains **200 LLM-generated query pairs** across ten selected BANKING77 intents, with 20 base queries per intent. Each conversational variant preserves its full base query and adds one of ten saved greeting/politeness patterns. The 400 texts represent 200 dependent pairs.

**Karatorgayeva Dina confirmed review of all 200 pairs without edits in the project chat on 6 December 2026.** The [review receipt](data/kazakh_pilot/review.json) records that corpus-wide confirmation; per-row acceptance fields refer to it. No independent second review or completed per-item review sheet was supplied. Synthetic origin remains explicit. The original generated files are preserved alongside the reviewed version and their SHA-256 hashes. These are not real customer messages or a human-authored corpus.

Run `python kazakh_pilot.py --reviewed` to verify the recorded review, counts, exact paired transformations, duplicate texts, provenance and data hashes. Running without `--reviewed` checks the original unreviewed draft. These commands check structure and records, not fluency or semantic correctness. See the [corpus documentation](data/kazakh_pilot/README.md).

`python kazakh_benchmark.py --threads 4` reconstructs the original English heads/gates and checks all 3,080 saved English predictions, five score arrays and acceptance decisions before evaluating Kazakh. It keeps the original fit/development/calibration groups, fusion weights, thresholds and 77 output labels. Only ten gold-label categories occur in this pilot. No Kazakh labels train or select models. Saved [paired predictions, curves and metrics](results/kazakh_pilot/) include nominal 95% intervals from 10,000 bootstrap samples stratified by intent, keeping both texts of each item together. Pilot macro-F1 explicitly averages the ten represented gold classes; all-77 macro-F1 is saved separately. The synthetic balanced pilot is not directly comparable to the full English test, and English calibration does not guarantee 5% error on Kazakh.

| Encoder | Base linear accuracy | Conversational linear accuracy | Conversational 1-NN accuracy | Conversational fusion accuracy | Fusion gate accepted error |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE-small | 6.50% | 6.00% | 1.00% | 6.00% | 100.00% (24/24) |
| Qwen3-Embedding-0.6B | 7.00% | 8.00% | 8.00% | 2.50% | 100.00% (32/32) |
| EmbeddingGemma-300M | 17.50% | 19.50% | **20.50%** | 16.00% | 71.25% (57/80) |
| Jina v5 Nano | 10.50% | 10.50% | 7.50% | 10.00% | 91.30% (63/69) |

The highest observed conversational accuracy is 41/200 from EmbeddingGemma 1-NN, also 41/200 on base queries. Fusion accuracy changes are −0.5, −1.5, −1.0 and +1.0 percentage points in table order; all four nominal 95% intervals include zero. This pilot provides no clear directional accuracy effect of the ten conversational patterns. It does expose failure of the unadapted English configurations: none of the 20 encoder-policy combinations reaches 5% accepted error on conversational Kazakh. These are failure-analysis results, not successful Kazakh deployment or a Kazakh SotA claim. The English and Kazakh tests differ in scenarios and label populations as well as language.

`python kazakh_benchmark.py --check-encoding --threads 4` checks fresh English vectors in the same complete quantization batches as the original cache. All four encoders have minimum cosine similarity above 0.9999 in the saved [encoding audit](results/kazakh_pilot/encoding_parity.json). `python kazakh_pilot.py --reviewed --results results/kazakh_pilot` independently recomputes accuracy, both macro-F1 definitions, acceptance/error counts and tie-aware AURC from saved predictions using only the standard library. Its [saved audit](results/kazakh_pilot/audit.json) passes for all four encoders.

## Reproduce on CPU

Run from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
python prepare.py
python run_experiment.py
python routing_analysis.py
python extended_benchmark.py
python modern_benchmark.py --model qwen3
python routing_analysis.py --results results/modern/qwen3
python modern_benchmark.py --model embeddinggemma
python routing_analysis.py --results results/modern/embeddinggemma
python modern_benchmark.py --model jina-v5
python routing_analysis.py --results results/modern/jina-v5
python extended_benchmark.py --modern --threads 4
python kazakh_pilot.py --reviewed
python kazakh_benchmark.py --threads 4
```

`prepare.py` checks the data hashes, downloads the pinned 34 MB ONNX encoder and its tokenizer, and caches normalized embeddings in `cache/`. The files in `data/` are included, so the first run needs network access for the model only. `python prepare.py --data-only` checks just the dataset. `--threads` controls ONNX CPU threads.

`run_experiment.py` uses a fixed seed (42) and groups normalized duplicate texts within the official training file. It fits the heads on 8,006 examples, selects the fusion weight and fits correctness models on 999 development examples, and selects thresholds on 998 separate calibration examples. The official test stays paired by row index. A separate full-training run supplies the benchmark comparison.

`extended_benchmark.py` adds BGE-base and E5-base-v2 (110 MB of int8 weights each). It selects a classifier on 1,997 grouped development rows and refits the heads on the full training set for an additional official-test comparison. This follow-up was planned after the first official-test evaluation.

`modern_benchmark.py` compares Qwen3-Embedding-0.6B (June 2025), EmbeddingGemma-300M (September 2025), and the classification-specific Jina v5 Nano checkpoint (February 2026). Every encoder uses the same fit/development/calibration/test rows. Each experiment compares a learned linear classifier, cosine 1-nearest-neighbor classification, lexical/semantic probability fusion, and five routing policies. Fusion weights and gates are fitted independently per encoder; test results do not select their settings. This extension was added after feedback on the initial report.

The script downloads about 614 MB, 309 MB, and 247 MB of quantized weights respectively, plus tokenizers. It checks pinned revisions and SHA-256 hashes in `modern_benchmark.py`. Encoding uses CPU ONNX Runtime with four threads and resumable batch caches. `--threads` adjusts inference threads; `--encode-only` prepares embeddings without fitting classifiers. Run the encoders sequentially on a machine with limited RAM. The output includes `encoder.json` with source, revision, hashes, task prefix, pooling, token limit and truncation counts.

Qwen receives an intent-classification instruction, EmbeddingGemma receives `task: classification | query: `, and Jina receives `Document: `. Qwen and Jina use the final non-padding token; EmbeddingGemma's export supplies its projected sentence embedding. All vectors are L2 normalized and inputs are capped at 128 tokens. Different architectures, dimensions, sizes, instructions and quantization mean this is a comparison of practical encoder configurations.

Qwen's dynamic-int8 export uses batch size 1. A controlled probe found that the same query had cosine similarity 0.914 when encoded alone versus with unrelated queries. Single-query padding and repeated identical queries gave cosine 1.0; EmbeddingGemma and Jina also matched their single-query vectors in the mixed-batch probe. [The saved inference audit](results/modern/qwen3/inference_audit.json) records the inputs and decision. Gemma and Jina use batches of 16.

`extended_benchmark.py --modern` adds the three newer encoders to the original three-encoder classification experiment. It compares the six linear heads, a Nyström RBF classifier over their concatenated representations, uniform probability mixtures of nonempty score subsets, and lexical weights from 0 to 0.5 in steps of 0.1. It selects on 1,997 grouped development rows and refits on all 10,003 training rows. Ties favor fewer nonzero score components, then lower lexical weight. This classification follow-up has its own saved results and does not alter the single-encoder routing experiments.

| Path | Contents |
| --- | --- |
| [data/](data/) | Upstream CSVs, label names and dataset license |
| [prepare.py](prepare.py) | Verified assets, transformation templates and CPU embedding generation |
| [run_experiment.py](run_experiment.py) | Models, data splits, threshold selection and evaluation |
| [routing_analysis.py](routing_analysis.py) | Routing count audit and paired test-row bootstrap |
| [extended_benchmark.py](extended_benchmark.py) | Follow-up with larger encoders and model selection |
| [modern_benchmark.py](modern_benchmark.py) | Pinned 2025-2026 encoders and the same classification/routing protocol |
| [kazakh_pilot.py](kazakh_pilot.py) | Structural/provenance validation of the generated and reviewed corpus versions |
| [kazakh_benchmark.py](kazakh_benchmark.py) | English-frozen evaluation on 200 Kazakh query pairs |
| [data/kazakh_pilot/](data/kazakh_pilot/) | Synthetic pairs, generation recipe, author-confirmed review and hashes |
| [results/kazakh_pilot/](results/kazakh_pilot/) | Per-encoder predictions, risk-coverage curves, metrics and paired bootstrap intervals |
| [results/modern/](results/modern/) | Per-encoder metrics, paired predictions, risk-coverage curves, manifests and bootstrap intervals |
| [results/metrics.json](results/metrics.json) | Metrics, thresholds, confidence intervals, tests and per-intent analysis |
| [results/predictions.csv](results/predictions.csv) | Paired predictions, scores and accept/defer decisions, indexed by zero-based test row |
| [results/risk_coverage.csv](results/risk_coverage.csv) | Error across coverage levels for the five routing policies |
| [results/routing_analysis.json](results/routing_analysis.json) | Accepted counts, policy overlap and confidence intervals |
| [results/extended_benchmark.json](results/extended_benchmark.json) | Follow-up model selection and official-test comparison |
| [results/extended_predictions.csv](results/extended_predictions.csv) | Follow-up predictions indexed by official test row |
| [results/modern_ensemble.json](results/modern_ensemble.json) | Development selection and full-training test scores for the six-encoder comparison |
| [results/modern_ensemble_predictions.csv](results/modern_ensemble_predictions.csv) | Development-selected candidate and baseline predictions on the official test |
| [report.py](report.py) | Report source with tables and graph built from the saved results |

To build the PDF, install `reportlab==4.4.9` and run `python report.py`. Windows Times New Roman and common Linux Liberation/DejaVu serif fonts are supported. Set `--font-dir` if using a custom font location.

## Data and model attribution

The original BANKING77 files are attributed to PolyAI and distributed under [CC BY 4.0](data/LICENSE.txt). They come from the [pinned upstream revision](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data), introduced by [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/). The synthetic wording changes are generated by this project. The base intent labels come from the upstream dataset.

`.gitattributes` preserves the upstream CSV and category-file bytes when cloning on Windows, so checkout line-ending conversion does not invalidate the pinned data hashes.

Embeddings use [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and its [pinned Xenova ONNX port](https://huggingface.co/Xenova/bge-small-en-v1.5/tree/ea104dacec62c0de699686887e3f920caeb4f3e3), with an MIT model license. This benchmark concerns English, single-intent, in-scope queries. It measures routing labels and assumes deferred requests reach a human. Production outcomes and unfamiliar intents are outside its evaluation.

The newer models are [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache 2.0; [ONNX export](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX)), [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m) ([Gemma terms](https://ai.google.dev/gemma/terms); [ONNX export](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX)), and [Jina v5 Nano classification](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-classification) (CC BY-NC 4.0). Model weights are downloaded locally and are not included in this repository.
