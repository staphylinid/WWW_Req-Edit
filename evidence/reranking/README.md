# SASRec reranking records for Tables 1 and 2

The four runs used a frozen SASRec checkpoint per dataset (seed 20260914). Each request had its logged positives and 100 fixed sampled negatives. The recorded validation and test split sizes are 646 and 646 for Qilin, and 1,847 and 1,906 for KuaiSearch-lite.

## Selection and test results

Both methods maximize validation micro Recall@10. Ties are resolved by validation NDCG@10 and then by the larger weight. Each grid has a unique Recall@10 maximum. The logs include both validation and test evaluations for the full grid. The selection function reads only validation rows.

| Dataset | Method | Selected λ | Validation R@10 | Test R@10 | Test NDCG@10 | Test R@20 | Test NDCG@20 | Test RLC@10 | Test LCP-R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qilin | MMR | 1.00 | 0.372453 | 0.4095 | 0.3544 | 0.5599 | 0.4002 | 0.7947 | 0.2810 |
| Qilin | ICMF | 1.00 | 0.372453 | 0.4095 | 0.3544 | 0.5599 | 0.4002 | 0.7947 | 0.2810 |
| KuaiSearch-lite | MMR | 1.00 | 0.363108 | 0.3491 | 0.2335 | 0.5099 | 0.2779 | 0.8100 | 0.2493 |
| KuaiSearch-lite | ICMF | 0.90 | 0.365321 | 0.3474 | 0.2283 | 0.5119 | 0.2742 | 0.8213 | 0.2520 |

MMR selects the highest-scoring item first. Each subsequent choice maximizes λ times the SASRec score minus (1 − λ) times the largest cosine similarity to an already selected item. ICMF scores each candidate by the sigmoid of its SASRec score minus (1 − λ) times its similarity to the history centroid. At λ = 1 both penalties vanish. MMR follows the base scores, and the sigmoid in ICMF preserves their order mathematically.

For KuaiSearch-lite, ICMF at λ = 0.90 beats λ = 1.00 on validation Recall@10 (0.365321 vs. 0.363108), even though test Recall@10 is lower (0.3474 vs. 0.3491).

## Reproducing the comparison

Run `python verify.py` from this directory with Python 3.8 or later. It uses the standard library. It selects weights from [grid.csv](grid.csv), prints the corresponding test values alongside the recorded weights in [selection.csv](selection.csv), and summarizes the ranking comparisons. The script operates on saved evaluation outputs.

## Record provenance

- Timestamped logs from the original runs, with local paths replaced by `<LOCAL_PATH>` and line endings normalized. The Qilin ICMF log contains two evaluation passes. Both are retained.
  - Qilin: [MMR](Qilin_MMR.log) and [ICMF](Qilin_ICMF.log)
  - KuaiSearch-lite: [MMR](KuaiSearch-lite_MMR.log) and [ICMF](KuaiSearch-lite_ICMF.log)
- The grid contains selected fields from the MMR results and ICMF completion records, with one CPU SASRec reference per split. The selection file contains the recorded split and weight from each completion record. The legacy MMR metric export used a fixed catalog-scope label. The candidate description above follows the evaluation inputs.
- [MMR rank changes](mmr_rank_changes.csv) groups test users by the number of top-20 positions differing from the CPU reference and the number of replaced top-10 items. At λ = 1.00 all 646 Qilin and 1,906 KuaiSearch-lite lists match at every position. At λ = 0.95, 406 Qilin lists change and 50 have a different top-10 set.
- [Paired metrics](paired_metrics.csv) summarizes archived user-level test records. For each cutoff, `same_all` counts users with identical hits, recall and NDCG to the CPU reference. Qilin ICMF at λ = 1.00 matches all 646 users at each cutoff. This comparison uses per-user metrics because the ICMF ranking arrays were unavailable.

The two comparison files were derived from retained outputs for this release. User and item identifiers, queries and individual histories are omitted.
