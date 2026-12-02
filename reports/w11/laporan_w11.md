# Laporan Hasil Eksperimen W11

## Ringkasan eksekutif

Eksperimen dijalankan dengan grid-search pada split validation, seed 42, dan 11.850 evaluable warm-start users.
Test split tidak dibuka atau digunakan.

Wilcoxon signed-rank test (two-sided) antara MF terpilih (f=32) dan reranker terpilih (α=5, β=12): NDCG@10 p=0.0002, Recall@10 p=0.0017. Penurunan NDCG signifikan secara statistik meskipun hanya −4.2%.

## Tabel hasil utama

| Model | Parameter | Terpilih | NDCG@10 | Recall@10 | Precision@10 | MAP@10 | MRR@10 | NDCG@20 | Recall@20 | Precision@20 | MAP@20 | MRR@20 | NDCG@50 | Recall@50 | Precision@50 | MAP@50 | MRR@50 | Coverage@10 | LT exposure@10 | LT recall@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Popularity | - | ya | 0.00922 | 0.01336 | 0.00320 | 0.00549 | 0.01312 | 0.01121 | 0.02029 | 0.00232 | 0.00593 | 0.01396 | 0.01614 | 0.04112 | 0.00182 | 0.00660 | 0.01516 | 0.00079 | 0.00000 | 0.00000 |
| MF | factors=32 | ya | 0.00783 | 0.01308 | 0.00278 | 0.00455 | 0.00956 | 0.01058 | 0.02212 | 0.00244 | 0.00515 | 0.01089 | 0.01515 | 0.04092 | 0.00186 | 0.00576 | 0.01204 | 0.00954 | 0.00000 | 0.00000 |
| TF-IDF | max_features=20000, ngram_max=1 | ya | 0.00733 | 0.01224 | 0.00218 | 0.00472 | 0.00800 | 0.00949 | 0.01980 | 0.00179 | 0.00522 | 0.00885 | 0.01300 | 0.03500 | 0.00132 | 0.00570 | 0.00969 | 0.72382 | 0.20638 | 0.01065 |
| MF rerank | mf_factors=32, alpha=5, beta=12 | ya | 0.00750 | 0.01221 | 0.00260 | 0.00444 | 0.00931 | 0.00843 | 0.01521 | 0.00169 | 0.00463 | 0.00985 | 0.00923 | 0.01883 | 0.00081 | 0.00474 | 0.01003 | 0.02391 | 0.09862 | 0.00109 |

## Perbandingan baseline dan track terbaik

| Model | Parameter | NDCG@10 | NDCG@20 | NDCG@50 | Recall@10 | Recall@20 | Recall@50 | Coverage@10 | LT exposure@10 |
|---|---|---|---|---|---|---|---|---|---|
| Popularity | - | 0.00922 | 0.01121 | 0.01614 | 0.01336 | 0.02029 | 0.04112 | 0.00079 | 0.00000 |
| MF | factors=32 | 0.00783 | 0.01058 | 0.01515 | 0.01308 | 0.02212 | 0.04092 | 0.00954 | 0.00000 |
| TF-IDF | max_features=20000, ngram_max=1 | 0.00733 | 0.00949 | 0.01300 | 0.01224 | 0.01980 | 0.03500 | 0.72382 | 0.20638 |
| MF rerank | mf_factors=32, alpha=5, beta=12 | 0.00750 | 0.00843 | 0.00923 | 0.01221 | 0.01521 | 0.01883 | 0.02391 | 0.09862 |

## Top-5 konfigurasi grid-search

| Eksperimen | Model | Parameter | NDCG@10 | Recall@10 | LT exposure@10 |
|---|---|---|---|---|---|
| E4 | mf_rerank | mf_factors=32, alpha=1, beta=0 | 0.00783 | 0.01309 | 0.00000 |
| E4 | mf_rerank | mf_factors=32, alpha=1, beta=6 | 0.00783 | 0.01309 | 0.00359 |
| E2 | mf | factors=32 | 0.00783 | 0.01308 | 0.00000 |
| E4 | mf_rerank | mf_factors=32, alpha=0, beta=0 | 0.00783 | 0.01308 | 0.00000 |
| E4 | mf_rerank | mf_factors=32, alpha=0, beta=6 | 0.00783 | 0.01308 | 0.00285 |

## Kondisi user

| Model | Segment | NDCG@10 | Users |
|---|---|---|---|
| Popularity | Sedikit (1-5) | 0.01083 | 6295 |
| Popularity | Menengah (6-10) | 0.00794 | 3167 |
| Popularity | Banyak (>10) | 0.00668 | 2388 |
| MF | Sedikit (1-5) | 0.00738 | 6295 |
| MF | Menengah (6-10) | 0.00804 | 3167 |
| MF | Banyak (>10) | 0.00871 | 2388 |
| TF-IDF | Sedikit (1-5) | 0.00779 | 6295 |
| TF-IDF | Menengah (6-10) | 0.00811 | 3167 |
| TF-IDF | Banyak (>10) | 0.00507 | 2388 |
| MF rerank | Sedikit (1-5) | 0.00703 | 6295 |
| MF rerank | Menengah (6-10) | 0.00783 | 3167 |
| MF rerank | Banyak (>10) | 0.00829 | 2388 |

## Jawaban awal terhadap RQ

Track reranking (`NDCG@10=0.00750`) dibanding MF dasar (0.00783) berubah -4.24% pada NDCG@10 dan dibanding popularity (0.00922) berubah -18.71%.
TF-IDF tetap menjadi pembanding terkuat untuk exposure: track rerank harus disikapi bersama hasil NDCG TF-IDF (0.00733), bukan hanya dengan MF dasar.

Jika RQ menanyakan apakah popularity-aware reranking mengurangi bias dan meningkatkan long-tail exposure tanpa penalti akurasi besar, bukti pada validation harus dibaca melalui trade-off: parameter alpha/beta meningkatkan exposure tetapi dapat menurunkan NDCG. Kesimpulan final belum boleh dibuat di test.

## Batasan

- Hasil hanya pada validation dan satu seed; belum ada interval kepercayaan.
- Pemilihan hyperparameter pada validation berisiko optimistis.
- Test set tetap terkunci sampai evaluasi final.

Bukti lengkap: `experiments/experiment_log.csv`, `experiments/selection.json`, `experiments/runs/`, dan folder `figures/`.