# SASRec reranking results for Tables 1 and 2

MMR and ICMF used the same frozen SASRec checkpoint on each dataset (seed 20260914). Each request had all logged positives and a fixed sample of 100 negatives. Qilin had 646 validation users and 646 test users. KuaiSearch-lite had 1,847 validation users and 1,906 test users.

## Weight selection

We selected λ separately for each method and dataset by maximizing micro Recall@10 on the validation set. The tie-breakers were higher validation NDCG@10, then larger λ. Each of the four runs had a unique maximum.

| Dataset | Method | Selected λ | Validation R@10 | Test R@10 | Test NDCG@10 | Test R@20 | Test NDCG@20 | Test RLC@10 | Test LCP-R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qilin | MMR | 1.00 | 0.372453 | 0.4095 | 0.3544 | 0.5599 | 0.4002 | 0.7947 | 0.2810 |
| Qilin | ICMF | 1.00 | 0.372453 | 0.4095 | 0.3544 | 0.5599 | 0.4002 | 0.7947 | 0.2810 |
| KuaiSearch-lite | MMR | 1.00 | 0.363108 | 0.3491 | 0.2335 | 0.5099 | 0.2779 | 0.8100 | 0.2493 |
| KuaiSearch-lite | ICMF | 0.90 | 0.365321 | 0.3474 | 0.2283 | 0.5119 | 0.2742 | 0.8213 | 0.2520 |

At λ = 1, both methods preserve the SASRec ranking. MMR drops the redundancy penalty and selects the remaining item with the highest SASRec score at each step. ICMF drops the history similarity penalty, leaving a strictly increasing sigmoid transformation of the SASRec score.

On KuaiSearch-lite, ICMF selected λ = 0.90. Validation Recall@10 was 0.365321 at λ = 0.90 and 0.363108 at λ = 1.00. The corresponding test scores were 0.3474 and 0.3491.

## Reproducing weight selection

Run `python verify.py` in this directory with Python 3.8 or later. The script selects λ from the validation rows in [grid.csv](grid.csv), prints the selected and recorded weights alongside the test scores, and summarizes changes in MMR rankings.

## Experimental records

| Dataset | MMR log | ICMF log |
|---|---|---|
| Qilin | [MMR](Qilin_MMR.log) | [ICMF](Qilin_ICMF.log) |
| KuaiSearch-lite | [MMR](KuaiSearch-lite_MMR.log) | [ICMF](KuaiSearch-lite_ICMF.log) |

The timestamped logs use `<LOCAL_PATH>` for local paths and normalized line endings. The Qilin ICMF log contains two evaluation passes.

[grid.csv](grid.csv) contains validation and test metrics from the MMR results and ICMF run records, with one CPU SASRec reference per split. The MMR export used a fixed catalog label for the sampled candidate pools. [selection.csv](selection.csv) lists the selection split and λ recorded at the end of each run.

## Ranking and metric comparisons

We aggregated the saved test outputs by method and weight.

- [MMR rank changes](mmr_rank_changes.csv) counts users by the number of changed top-20 positions and replaced top-10 items relative to SASRec. At λ = 1.00, all 646 Qilin and 1,906 KuaiSearch-lite rankings matched SASRec at every top-20 position. At λ = 0.95, 406 Qilin users had a different top-20 ranking and 50 had a different top-10 set.
- [Paired metrics](paired_metrics.csv) reports how many users matched SASRec on hits, recall and NDCG at each cutoff (`same_all`). On Qilin, ICMF at λ = 1.00 matched all 646 users at every cutoff. The ICMF archive contains per-user metrics but no ranked item lists.
