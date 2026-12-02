# Proyek Sistem Rekomendasi Tiro

Kelompok 3 — Track C: Popularity Bias & Long Tail  
Dataset: Amazon Reviews 2023 – Musical Instruments (5-core)

## Deskripsi

Proyek ini membangun dan mengevaluasi sistem rekomendasi berbasis **warm-start** dengan fokus pada masalah *popularity bias* dan eksposur *long-tail items*. Empat model dievaluasi:

- **Popularity Baseline** — merekomendasikan item paling populer
- **Truncated SVD MF** — Matrix Factorization berbasis SVD
- **TF-IDF CBF** — Content-Based Filtering menggunakan metadata produk
- **MF Popularity-Aware Reranking** — MF dengan reranking untuk meningkatkan long-tail exposure

Metrik evaluasi: Recall@10, NDCG@10, Coverage, Long-Tail Exposure, Long-Tail Recall.

## Struktur Folder

```
├── configs/          # Konfigurasi eksperimen dan search space
├── data/             # Dataset (train, validation, kandidat item, metadata)
├── experiments/      # Log eksperimen dan hasil selection
├── figures/          # Visualisasi dan plot
├── outputs/          # Output per minggu (protokol, metrik, laporan)
├── reports/          # Draf laporan Overleaf dan progress report
├── scripts/          # Script utilitas (cek protokol, dll)
├── sisrek/           # Package utama (data, config, metrics, models, runner)
└── tests/            # Unit test dan validasi manual
```

## Instalasi

Python 3.10+ diperlukan. Install dependensi dari root repository:

```powershell
python -m pip install numpy pandas scipy
```

## Cara Menjalankan

### 1. Cek Protokol (Leakage Checklist)

```powershell
python scripts/02_check_protocol.py
# -> outputs/protocol/protocol_report.json
```

### 2. Sanity Test

```powershell
python -m unittest discover -s tests -v
```

### 3. Jalankan Eksperimen

```powershell
python run_experiments.py --dry-run                    # lihat daftar run
python run_experiments.py --experiments E1 E2 E3       # baseline
python run_experiments.py --experiments E4             # Track C
python run_experiments.py --select                     # -> experiments/selection.json
```

### 4. Buat Laporan

```powershell
python make_w10_report.py     # -> reports/w10/hasil_validation.{csv,md}
python make_w11_report.py     # -> reports/w11/
```

## Data

| File | Keterangan |
|---|---|
| `data/interactions_train.csv` | Sumber utama untuk fitting model dan menghitung popularitas |
| `data/interactions_validation.csv` | Target evaluasi dan model selection; tidak dipakai untuk fitting |
| `data/candidate_items_warm.csv` | Candidate universe yang sama untuk seluruh model |
| `data/items.csv` | Metadata produk (`title`, `content_text_basic`) untuk TF-IDF CBF |

**Aturan evaluasi:**
- Relevansi: rating validation ≥ 4
- Cutoff: Top-10
- Item train milik user dikeluarkan dari kandidat
- Long-tail: item dengan ≤ 5 interaksi training
- Test set tidak ada di repository dan tidak digunakan sebelum evaluasi final W13

## Progress Mingguan

### CP3 — Desain Eksperimen

| File | Isi |
|---|---|
| `cp3_protocol.py` | Protokol warm-start: split, evaluable users, candidate set, metrik, guard leakage |
| `cp3_models.py` | Implementasi keempat model |
| `configs/cp3_search_space.json` | Experiment matrix E1–E4, search space, seed, aturan model selection |
| `run_experiments.py` | Grid search pada validation, pencatatan run, penerapan aturan selection |
| `tests/test_cp3_protocol.py` | Sanity test metrik, ranking, dan guard leakage |

### W10 — Evaluasi Validation

```powershell
python run_experiments.py --experiments E1 E2 E3 E4
python run_experiments.py --select
python make_w10_report.py
```

| File | Isi |
|---|---|
| `reports/w10/hasil_validation.md` | Tabel E1–E4 + grid alpha × beta |
| `reports/w10/analisis_awal.md` | Analisis hasil, anomali, insight W11–W12 |
| `reports/w10/validasi_manual_metrik.md` | Perhitungan manual metrik untuk 3 user |

### W6 — Baseline dan Sanity Check

```powershell
python run_baselines.py --output-dir outputs/w6_final
python run_sanity_audit.py --output-dir outputs/w6_sanity_final
```

## Catatan Penting

- Setiap run menulis ke `experiments/runs/<run_id>/` (config, metrik, metrik per user)
- Setiap run menambahkan satu baris ke `experiments/experiment_log.csv` (commit git, flag dirty, SHA-256 data, seed, versi config)
- **Commit perubahan kode sebelum menjalankan run** agar `git_dirty` di log bersih
- Penamaan run: `<Eksperimen>_<model>_<parameter>_s<seed>` — contoh: `E2_mf_f64_s42`, `E4_mf_rerank_f64_a10_b12_s42`
- Jangan menghapus atau mengganti isi `outputs/w6/`
