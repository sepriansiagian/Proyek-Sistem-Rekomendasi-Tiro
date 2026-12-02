# W12: Freeze Model dan Eksperimen

Kelompok 3, Track C: Popularity Bias & Long Tail. Dataset: Amazon Reviews 2023, Musical Instruments (5-core).

Semua angka di dokumen ini berasal dari **validation**. Test tidak dibuka dan baru dipakai satu kali di W13, tanpa tuning ulang.

## 1. Konfigurasi final

Sumber resmi: `configs/final_config.json` (salinannya ada di `reports/w12/final_freeze.json`).

| Komponen | Nilai |
|---|---|
| Model | E5 hybrid reranking (MF + TF-IDF + bonus long-tail) |
| Skor | `z_u(MF) + gamma*z_u(TFIDF) - alpha*pop_norm + beta*1[long tail]` |
| MF | truncated SVD pada rating 1–5, 32 faktor, tol 1e-4, maksimum 7.000 iterasi |
| TF-IDF | `title` + `content_text_basic`, 20.000 unigram, `min_df=2`; bobot profil `max(rating-3, 0,25)` |
| Bobot | gamma = 8, alpha = 0, beta = 24 |
| Seed | 42 |
| Versi | Python 3.12.7, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1 |
| Sidik data (SHA-256) | `221578629c83` |

Karena alpha = 0, penalti popularitas tidak aktif. Efek sadar-popularitas hanya berasal dari bonus long-tail.

## 2. Protokol evaluasi final

- **Split:** timestamp absolut resmi, tanpa pengacakan ulang. Model, profil user, dan popularitas hanya memakai train.
- **Kandidat:** 22.753 item warm yang sama untuk semua model, dikurangi item train milik user. Skor seri diurutkan berdasarkan `item_id`.
- **Relevan:** rating validation >= 4. Ada 11.850 user evaluable dan 24.707 target relevan, 4.599 di antaranya long-tail.
- **Long-tail:** item dengan <= 5 interaksi train, semua rating dihitung. Definisi ini sama dengan CP3 dan W10.
- **Metrik:** NDCG@10 (utama), Recall@10, serta Recall, Precision, NDCG, MAP, dan MRR pada K = 10, 20, 50. Metrik Track C dihitung pada K = 10: coverage, long-tail (LT) exposure, LT recall, LT hits, dan average recommended popularity (ARP).

## 3. Tuning terakhir

Metodenya grid search menyeluruh pada validation, total 212 konfigurasi. Rentang dan aturannya ditulis di `configs/w12_search_space.json` sebelum run W12.

| Model | Rentang | Alasan | Terpilih |
|---|---|---|---|
| E1 Popularity | tetap (1 konfigurasi) | baseline | - |
| E2 MF | faktor 8, 16, 32, 64, 128 | hasil W10 (32) ada di tepi grid | 32 |
| E3 TF-IDF | 20k, 40k, 100k fitur | hasil W10 (20k) ada di tepi grid | 20k |
| E4 MF rerank | 7 alpha x 9 beta = 63 | beta antara 12 dan 18 belum diuji | alpha=0, beta=15 |
| E5 Hybrid | 5 gamma x 4 alpha x 7 beta = 140 | eksplorasi W11, diulang dengan definisi long-tail CP3 | gamma=8, alpha=0, beta=24 |

**Aturan seleksi (tidak berubah sejak CP3):**

- **E2 dan E3:** NDCG@10 tertinggi.
- **E4, E5, dan model final:** LT exposure@10 tertinggi dengan NDCG@10 >= 0,95 x MF, yaitu >= 0,007436. Yang lolos: 26 dari 63 konfigurasi E4 dan 111 dari 140 konfigurasi E5.

**Catatan:** grid W12 adalah perluasan **post-hoc**, karena dibuat setelah hasil W10 dan W11 diketahui. Grid tidak diperluas lagi setelah hasil W12 keluar. Ablation tanpa MF dan bootstrap rasio NDCG ditambahkan setelah run W12 pertama. Keduanya tidak memengaruhi seleksi, dan hasil grid pada run ulang identik.

## 4. Hasil utama (validation)

| Model | Recall@10 | NDCG@10 | Coverage | LT exposure | LT hits | LT recall |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | **0,01336** | **0,00922** | 0,08% | 0,00% | 0 | 0,00% |
| MF, 32 faktor | 0,01308 | 0,00783 | 0,95% | 0,00% | 0 | 0,00% |
| TF-IDF, 20k | 0,01224 | 0,00733 | **72,38%** | 20,64% | 49 | 1,07% |
| MF rerank (0, 15) | 0,01201 | 0,00744 | 3,06% | 10,33% | 0 | 0,00% |
| **Hybrid (8, 0, 24), final** | 0,01202 | 0,00746 | 57,43% | **63,90%** | **98** | **2,13%** |

**Ablation model final (satu komponen dilepas, tanpa tuning ulang):**

| Varian | NDCG@10 | LT exposure | LT hits |
|---|---:|---:|---:|
| Lengkap | 0,00746 | 63,90% | 98 |
| Tanpa konten (gamma=0) | 0,00547 | 45,76% | 0 |
| Tanpa MF | 0,00605 | 73,81% | 109 |
| Tanpa bonus (beta=0) | 0,00907 | 14,93% | 44 |

**Perbandingan NDCG@10 (bootstrap berpasangan per user, 5.000 resample; p dari uji Wilcoxon, tanpa koreksi uji berganda):**

- **Hybrid vs MF:** -4,7%, CI 95% selisih [-0,00152; +0,00083], p = 0,163.
- **Hybrid vs Popularity:** -19,1%, CI 95% selisih [-0,00330; -0,00027], p = 0,004.
- **Rasio hybrid/MF:** CI 95% [0,815; 1,115]. Hanya 52,5% resample yang mencapai 0,95.

Uji ini bersifat deskriptif karena model dipilih pada data yang sama.

## 5. Keterbatasan

1. **Bisa gagal memenuhi batas di test.** NDCG@10 model final hanya 0,3% di atas batas, jadi di test nilainya bisa turun di bawah 95% MF.
2. **Semua bobot final ada di tepi grid.** Gamma dan beta ada di nilai maksimum, alpha di nilai minimum.
3. **LT exposure mungkin terlalu tinggi.** Nilainya 63,9%, padahal item long-tail hanya 25,6% dari katalog dan 18,6% dari target relevan. Hybrid mendapat sekitar 1,3 hit per 1.000 slot long-tail, sedangkan TF-IDF 2,0.
4. **LT exposure tidak sama dengan relevansi.** E4 (0, 15) punya exposure lebih tinggi daripada pilihan W10 (5, 12), tetapi hits-nya turun dari 5 menjadi 0.
5. **Model final bukan yang paling akurat.** Hybrid (4, 0, 0) punya NDCG@10 tertinggi di grid E5 (0,00944). Temuan ini post-hoc, dan selisihnya dari Popularity (0,00922) tidak diuji. Model ini tidak dipilih karena aturan seleksi tidak diubah setelah hasil keluar.
6. **Seed bukan ukuran ketidakpastian di sini.** Seed 7 menghasilkan NDCG@10 dan Recall@10 MF yang sama dengan seed 42. Karena itu, ketidakpastian diukur dengan bootstrap per user.

## 6. Cara reproduksi

Jalankan dari root repository dengan Python 3.12:

```powershell
py -3.12 -m pip install numpy==2.5.3 pandas==3.0.6 scipy==1.18.1
py -3.12 -m unittest discover -s tests       # unit test
py -3.12 run_w12_final.py --verify-freeze    # bangun ulang model final dan cocokkan metriknya
py -3.12 run_w12_final.py                    # tuning penuh, sekitar 10 menit; menimpa hasil W12 dan final_config.json
```

Hasil `--verify-freeze` pada 29 November 2026: 10 dari 10 metrik Top-10 cocok.

Run W12 dijalankan sebelum kodenya di-commit (commit dasar `da2874d`, `git_dirty: true`). Versi kode yang dipakai dicatat lewat SHA-256 di `final_config.json`, bagian `provenance.code_sha256_12`.

| File | Isi |
|---|---|
| `configs/w12_search_space.json` | Rentang dan aturan seleksi W12 |
| `configs/final_config.json` | Konfigurasi final |
| `experiments/w12_final/grid_results.csv` | Hasil 212 konfigurasi |
| `experiments/w12_final/selection.json` | Konfigurasi terpilih dan informasi run |
| `experiments/w12_final/main_results.csv` | Semua metrik model terpilih |
| `experiments/w12_final/ablation.csv`, `paired_stats.csv`, `user_segments.csv` | Ablation, uji statistik, dan segmen user |
| `experiments/w12_final/per_user.csv.gz` | Metrik per user |
| `experiments/experiment_log.csv` | Log 35 run W10 |
| `experiments/w11_positive/` | Eksplorasi W11 dengan definisi long-tail berbeda (hanya rating >= 4); jangan dibandingkan langsung dengan W12 |

## 7. Koreksi dari versi sebelumnya

- **Wilcoxon W11:** statistik untuk NDCG@10 (MF vs E4 W10) adalah **W = 254, n = 50**, bukan W = 233. Nilai p tetap 0,0002. Manuskrip W12 memakai perbandingan model yang baru.
- **Reproduksi W11:** `run_w11_improvements.py` memakai parameter `popularity_positive_rating_min`, yang tidak ada di `cp3_protocol.py`. Parameter itu ditambahkan kembali sebagai opsi, dan perilaku default tidak berubah. Run ulang W11 memilih konfigurasi yang sama. NDCG dan Recall kelima model utamanya sama, dengan selisih kecil pada beberapa metrik exposure.
- **Freeze lama:** file yang menetapkan E4 (5, 12) dipindahkan ke `reports/w12/arsip/final_freeze_w10_E4.json` dan tidak berlaku lagi.
- **Draf lama:** `draft_manuskrip_v1.md` dan `draft_manuskrip_v1.docx` masih memakai E4 (5, 12). Keduanya digantikan oleh `manuskrip/12S4054-manuscript.tex`. **Jangan dikumpulkan.**
