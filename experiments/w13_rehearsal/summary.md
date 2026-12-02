# W13 — Hasil evaluasi final (validation (rehearsal))

Dibuat otomatis oleh `run_w13_final.py` pada 2026-12-02T03:41:41+00:00. Model di-fit pada **train**, dievaluasi pada **validation (rehearsal)**, 11850 evaluable users. Semua hyperparameter dari `configs/final_config.json` (freeze W12), tanpa tuning ulang.

## Metrik utama (Top-10)

| Model | Recall@10 | NDCG@10 | Coverage@10 | Long-tail exposure@10 | Long-tail recall@10 | Gini@10 |
|---|---|---|---|---|---|---|
| popularity | 0.01336 | 0.00922 | 0.0008 | 0.0000 | 0.00000 | 0.9996 |
| mf | 0.01308 | 0.00783 | 0.0095 | 0.0000 | 0.00000 | 0.9972 |
| tfidf | 0.01224 | 0.00733 | 0.7238 | 0.2064 | 0.01065 | 0.7075 |
| rerank | 0.01201 | 0.00744 | 0.0306 | 0.1033 | 0.00000 | 0.9961 |
| hybrid | 0.01202 | 0.00746 | 0.5743 | 0.6390 | 0.02131 | 0.8286 |

## Uji berpasangan per user

Bootstrap 5000 resample (CI 95%), uji Wilcoxon dua sisi, dan p terkoreksi Holm atas seluruh perbandingan di tabel ini.

| A vs B | Metrik | Selisih relatif | CI 95% selisih | p | p (Holm) |
|---|---|---|---|---|---|
| hybrid vs popularity | ndcg@10 | -19.1% | [-0.00330; -0.00027] | 0.0041 | 0.0414 |
| hybrid vs popularity | recall@10 | -10.0% | [-0.00368; 0.00091] | 0.0602 | 0.4813 |
| hybrid vs mf | ndcg@10 | -4.7% | [-0.00152; 0.00083] | 0.1626 | 1.0000 |
| hybrid vs mf | recall@10 | -8.1% | [-0.00312; 0.00114] | 0.1801 | 1.0000 |
| hybrid vs tfidf | ndcg@10 | +1.8% | [-0.00076; 0.00104] | 0.8284 | 1.0000 |
| hybrid vs tfidf | recall@10 | -1.8% | [-0.00176; 0.00136] | 0.8350 | 1.0000 |
| hybrid vs rerank | ndcg@10 | +0.3% | [-0.00113; 0.00120] | 0.5075 | 1.0000 |
| hybrid vs rerank | recall@10 | +0.1% | [-0.00207; 0.00212] | 0.7304 | 1.0000 |
| rerank vs mf | ndcg@10 | -5.0% | [-0.00056; -0.00023] | 0.0000 | 0.0001 |
| rerank vs mf | recall@10 | -8.2% | [-0.00159; -0.00059] | 0.0000 | 0.0002 |
| popularity vs mf | ndcg@10 | +17.8% | [-0.00003; 0.00287] | 0.0207 | 0.1861 |
| popularity vs mf | recall@10 | +2.1% | [-0.00189; 0.00254] | 0.4711 | 1.0000 |

## NDCG@10 per segmen riwayat user

| Segmen | Users | popularity | mf | tfidf | rerank | hybrid |
|---|---|---|---|---|---|---|
| low_1_5 | 6295 | 0.01083 | 0.00738 | 0.00779 | 0.00687 | 0.00772 |
| medium_6_10 | 3167 | 0.00794 | 0.00804 | 0.00811 | 0.00783 | 0.00760 |
| high_gt10 | 2388 | 0.00668 | 0.00871 | 0.00507 | 0.00841 | 0.00657 |

## Cek terhadap freeze W12

Model final **cocok** dengan metrik validation di `configs/final_config.json` (toleransi relatif 0.001).

| Metrik | Freeze | Rebuild | Cocok |
|---|---|---|---|
| recall@10 | 0.012021 | 0.012021 | ya |
| ndcg@10 | 0.007458 | 0.007458 | ya |
| catalog_coverage@10 | 0.574342 | 0.574342 | ya |
| catalog_items_recommended@10 | 13068.000000 | 13068.000000 | ya |
| average_recommended_popularity@10 | 82.986911 | 82.992228 | ya |
| long_tail_exposure@10 | 0.639046 | 0.639038 | ya |
| head_exposure@10 | 0.221384 | 0.221392 | ya |
| exposure_gini@10 | 0.828611 | 0.828612 | ya |
| long_tail_relevant_hits@10 | 98.000000 | 98.000000 | ya |
| long_tail_recall@10 | 0.021309 | 0.021309 | ya |
