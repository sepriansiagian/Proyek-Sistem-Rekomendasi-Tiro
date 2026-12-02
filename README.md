# Proyek Sistem Rekomendasi Tiro

Kelompok 3 — Track C: Popularity Bias & Long Tail. Dataset: Amazon Reviews 2023 – Musical Instruments (5-core).

Gunakan Python 3.10+ dan install dependensi dari root repository:

```powershell
python -m pip install numpy pandas scipy
```

## CP3 — Desain eksperimen

| File | Isi |
|---|---|
| `cp3_protocol.py` | Protokol warm-start bersama: split, evaluable users, candidate set, metrik (Recall@10, NDCG@10, metrik Track C), dan guard leakage. Test split terkunci. |
| `cp3_models.py` | Popularity, Truncated SVD MF, TF-IDF CBF, dan MF popularity-aware reranking yang bisa diparametrisasi. |
| `configs/cp3_search_space.json` | Experiment matrix E1–E4, search space, seed, dan aturan model selection. |
| `run_experiments.py` | Menjalankan grid pada validation, mencatat setiap run, dan menerapkan aturan selection. |
| `check_w6_reproduction.py` | Memastikan pipeline CP3 mereproduksi metrik W6, serta menambahkan Recall@10. |
| `tests/test_cp3_protocol.py` | Sanity test metrik, ranking, dan guard leakage. |
| `reports/cp3/` | Draf teks Overleaf (Experimental Setup) dan progress report CP3. |

```powershell
python cp3_protocol.py                                 # laporan protokol + cek leakage -> outputs/cp3/protocol_report.json
python -m unittest discover -s tests -v                # sanity test metrik
python check_w6_reproduction.py                        # reproduksi W6 + Recall@10 -> outputs/cp3/w6_reproduction.json
python run_experiments.py --dry-run                    # daftar run id dalam experiment matrix
python run_experiments.py --experiments E1 E2 E3       # jalankan baseline (W10-W12)
python run_experiments.py --experiments E4             # Track C, memakai factors MF terpilih dari E2
python run_experiments.py --select                     # terapkan aturan selection -> experiments/selection.json
```

Setiap run menulis `experiments/runs/<run_id>/` (config, metrik, metrik per user) dan menambahkan satu baris ke `experiments/experiment_log.csv`. Baris tersebut memuat commit git, flag *dirty*, sidik data (SHA-256), seed, dan versi config. Commit perubahan kode sebelum menjalankan run yang akan dilaporkan.

Penamaan run: `<Eksperimen>_<model>_<parameter>_s<seed>`, misalnya `E2_mf_f64_s42` atau `E4_mf_rerank_f64_a10_b12_s42`.

## W10 — Evaluasi validation dan uji awal Track C

Hanya split validation yang dipakai; test terkunci. `BATCH = 128` di `run_experiments.py` (E4 menghitung 25 matriks skor per batch). Commit kode lebih dulu agar `git_dirty` di log bersih.

```powershell
python cp3_protocol.py                                      # cek leakage (temporal, overlap=0, 11.850 evaluable users)
python -m unittest discover -s tests -v                     # test metrik + validasi manual 3 user
python run_experiments.py --experiments E1 E2 E3            # baseline (10 run)
python run_experiments.py --experiments E4                  # Track C (25 run)
python run_experiments.py --select                          # -> experiments/selection.json
python make_w10_report.py                                   # -> reports/w10/hasil_validation.{csv,md}
```

| File | Isi |
|---|---|
| `make_w10_report.py` | Membaca `experiments/experiment_log.csv`; membuat tabel Recall@10, NDCG@10, coverage, long-tail exposure/recall. |
| `reports/w10/hasil_validation.md` / `.csv` | Tabel E1, E2, E3, dan E4 terpilih + grid alpha x beta. |
| `reports/w10/analisis_awal.md` | Analisis awal hasil, anomali, keterbatasan, dan insight W11–W12. |
| `reports/w10/validasi_manual_metrik.md` | Perhitungan manual metrik untuk 3 user (test: `tests/test_manual_metric_validation.py`). |

## W12 — Tuning terakhir dan freeze

```powershell
py -3.12 run_w12_final.py --verify-freeze   # bangun ulang model final dan cocokkan metriknya
py -3.12 run_w12_final.py                   # tuning penuh; menimpa experiments/w12_final/ dan configs/final_config.json
```

| File | Isi |
|---|---|
| `configs/w12_search_space.json` | Search space dan aturan seleksi W12. |
| `configs/final_config.json` | Konfigurasi final: model, hyperparameter, seed, dan protokol. |
| `experiments/w12_final/` | Hasil grid, ablation, uji statistik, dan metrik per user. |
| `reports/w12/freeze_model_dan_eksperimen.md` | Dokumentasi freeze. |

## W13 — Evaluasi final di test

Test hanya dibuka **satu kali**, dengan model yang di-freeze di W12 dan tanpa tuning ulang.

```powershell
python run_w13_final.py --rehearsal                       # gladi bersih di validation; test tetap tertutup
python run_w13_final.py --open-test --test-file data/interactions_test.csv --fit-on train+validation
```

| File | Isi |
|---|---|
| `run_w13_final.py` | Membangun ulang Popularity, MF, TF-IDF, rerank, dan model final dari `configs/final_config.json`, lalu mengevaluasinya. |
| `tests/test_w13_final.py` | Test pengaman: test hanya bisa dibuka sekali, deteksi perubahan kode setelah freeze, koreksi Holm, dan aturan CLI. |
| `experiments/w13_rehearsal/` | Hasil rehearsal di validation, termasuk cek kecocokan dengan metrik freeze W12. |
| `experiments/w13_final/` | Hasil test, `TEST_OPENED.json` (penanda run sekali pakai), dan `run_info.json` (hash file test, commit, cek leakage). |
| `reports/w13/hasil_test.md` | Tabel hasil test yang dibuat otomatis. |
| `make_w13_tradeoff.py` | Kurva trade-off NDCG@10 vs long-tail (Pareto front) dari 212 konfigurasi W12. Laporan: `reports/w13/analisis_tradeoff.md`, gambar: `reports/w13/tradeoff_ndcg_longtail.svg`. |
| `configs/w13_code_reverification.json` | Catatan verifikasi ulang kode yang berubah setelah freeze (`python run_w13_final.py --reverify-code "alasan"`). |
| `make_w13_stat_audit.py` | Audit statistik hasil W12 di validation: koreksi Holm dan uji post-hoc Hybrid (4, 0, 0). Laporan: `reports/w13/koreksi_uji_berganda.md`. |

Pengaman yang dijalankan sebelum test dibaca:

- Hash `cp3_protocol.py`, `cp3_models.py`, `run_w12_final.py`, data train/validation, `items.csv`, dan search space harus sama dengan yang dicatat di `configs/final_config.json`. Kalau berbeda, run dibatalkan. Kode model boleh berbeda hanya jika sudah lolos `--reverify-code` (semua metrik freeze tetap cocok); data dan search space tidak bisa diverifikasi ulang.
- `experiments/w13_final/TEST_OPENED.json` ditulis sebelum file test dibaca. Kalau file ini sudah ada, run kedua ditolak. Commit file ini bersama hasilnya.
- Test harus sepenuhnya setelah validation (timestamp) dan tidak boleh berbagi pasangan user-item dengan validation.

**Keputusan tim sebelum membuka test: `--fit-on`.** Pilihan ini wajib diisi secara eksplisit.

- `train`: model yang dievaluasi persis model yang di-freeze. Interaksi validation tidak dipakai untuk fitting dan tidak dikeluarkan dari kandidat.
- `train+validation`: hyperparameter sama, tetapi model di-fit ulang dengan semua data sebelum periode test. Popularitas, batas long-tail, dan item yang sudah dilihat user dihitung dari train + validation. Ini praktik umum untuk evaluasi final.

Hasil di test menambahkan p-value terkoreksi Holm (`wilcoxon_p_holm`) karena ada banyak perbandingan sekaligus.

## W6 — Baseline dan sanity check

```powershell
python run_baselines.py --output-dir outputs/w6_final
python run_sanity_audit.py --output-dir outputs/w6_sanity_final
```

`run_baselines.py` menjalankan Popularity, Truncated SVD MF, TF-IDF CBF, dan popularity-aware MF reranking. Sanity check membaca `outputs/w6/metrics.json`, membangun ulang ranking, lalu memeriksa jumlah rekomendasi, keunikan item, filtering item yang sudah dilihat, dan kecocokan metrik. Jangan menghapus atau mengganti isi `outputs/w6/`.

## Data dan aturan evaluasi

- `data/interactions_train.csv`: satu-satunya sumber untuk fitting model dan menghitung popularitas.
- `data/interactions_validation.csv`: target evaluasi dan model selection; tidak dipakai untuk fitting.
- `data/candidate_items_warm.csv`: candidate universe yang sama untuk seluruh model.
- `data/items.csv`: metadata produk (`title`, `content_text_basic`) untuk TF-IDF CBF.
- Relevansi: rating validation ≥4. Cutoff Top-10. Item train milik user dikeluarkan dari kandidat.
- Long-tail: item dengan ≤5 interaksi training.
- Test set tidak ada di repository dan hanya dibuka sekali lewat `run_w13_final.py --open-test`.
