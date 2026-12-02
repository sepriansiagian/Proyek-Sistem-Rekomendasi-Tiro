# W13 — Audit statistik hasil W12: koreksi uji berganda dan uji post-hoc

Semua angka di dokumen ini berasal dari **validation**. Test tidak dibuka. Freeze W12 (`configs/final_config.json`) tidak berubah.

Reproduksi: `python make_w13_stat_audit.py` (sekitar 1 menit). Hasil ada di `experiments/w13_stat_audit/`.

## 1. Ringkasan

1. **Satu kesimpulan W12 tidak bertahan setelah koreksi Holm.** Popularity unggul atas MF di NDCG@10 dengan p = 0,021 sebelum koreksi. Setelah koreksi, p menjadi 0,186 (atas 14 perbandingan) atau 0,083 (atas 7 perbandingan NDCG@10). CI 95% selisihnya juga menyentuh nol, yaitu [-0,00003; +0,00287]. Jadi selisih ini sebaiknya dilaporkan sebagai indikasi, bukan temuan.
2. **Kesimpulan utama W12 tetap berlaku.** Hybrid final lebih rendah daripada Popularity di NDCG@10 (p Holm = 0,041). Rerank lebih rendah daripada MF di NDCG@10 dan Recall@10 (p Holm = 0,0002). Hybrid vs MF tetap tidak signifikan.
3. **Hybrid (4, 0, 0), model paling akurat di grid, tidak terbukti lebih baik daripada Popularity di NDCG@10.** Selisihnya +2,4%, CI 95% [-0,0013; +0,0017], p = 0,81. Ini menjawab pertanyaan yang dibiarkan terbuka di keterbatasan nomor 5 laporan W12.

## 2. Koreksi Holm untuk uji W12

W12 melaporkan 14 uji Wilcoxon tanpa koreksi uji berganda (`experiments/w12_final/paired_stats.csv`). Holm-Bonferroni mengontrol peluang minimal satu positif palsu di seluruh kelompok uji, dan tidak seketat Bonferroni. Ada dua cara mengelompokkan uji:

- **Semua 14 uji.** Ini pilihan paling konservatif.
- **Hanya 7 uji NDCG@10.** NDCG@10 adalah metrik utama di `final_config.json`, sedangkan Recall@10 diperlakukan sebagai metrik pendukung.

| A vs B | Metrik | Selisih relatif | CI 95% selisih | p | p Holm (14) | p Holm (NDCG, 7) |
|---|---|---:|---|---:|---:|---:|
| Hybrid vs Popularity | NDCG@10 | -19,1% | [-0,00330; -0,00027] | 0,004 | **0,041** | **0,021** |
| Hybrid vs Popularity | Recall@10 | -10,0% | [-0,00368; +0,00091] | 0,060 | 0,481 | — |
| Hybrid vs MF | NDCG@10 | -4,7% | [-0,00152; +0,00083] | 0,163 | 1,000 | 0,488 |
| Hybrid vs MF | Recall@10 | -8,1% | [-0,00312; +0,00114] | 0,180 | 1,000 | — |
| Hybrid vs TF-IDF | NDCG@10 | +1,8% | [-0,00076; +0,00104] | 0,828 | 1,000 | 1,000 |
| Hybrid vs TF-IDF | Recall@10 | -1,8% | [-0,00176; +0,00136] | 0,835 | 1,000 | — |
| Hybrid vs Rerank | NDCG@10 | +0,3% | [-0,00113; +0,00120] | 0,508 | 1,000 | 1,000 |
| Hybrid vs Rerank | Recall@10 | +0,1% | [-0,00207; +0,00212] | 0,730 | 1,000 | — |
| Rerank vs MF | NDCG@10 | -5,0% | [-0,00056; -0,00023] | <0,001 | **<0,001** | **<0,001** |
| Rerank vs MF | Recall@10 | -8,2% | [-0,00159; -0,00059] | <0,001 | **<0,001** | — |
| **Popularity vs MF** | **NDCG@10** | **+17,8%** | **[-0,00003; +0,00287]** | **0,021** | **0,186** | **0,083** |
| Popularity vs MF | Recall@10 | +2,1% | [-0,00189; +0,00254] | 0,471 | 1,000 | — |
| Rerank W10 vs MF | NDCG@10 | -4,2% | [-0,00052; -0,00014] | <0,001 | **0,003** | **0,001** |
| Rerank W10 vs MF | Recall@10 | -6,6% | [-0,00144; -0,00031] | 0,002 | **0,018** | — |

Angka tebal di kolom Holm berarti signifikan pada α = 0,05. Baris Popularity vs MF di NDCG@10 adalah satu-satunya yang berubah dari signifikan menjadi tidak signifikan.

**Dampak ke laporan akhir:** kalimat bahwa Popularity lebih akurat daripada MF perlu dilunakkan. Contohnya: "Popularity memiliki NDCG@10 17,8% lebih tinggi daripada MF, tetapi selisih ini tidak signifikan setelah koreksi uji berganda (p Holm = 0,19)."

## 3. Uji post-hoc: Hybrid (4, 0, 0)

Laporan W12 (bagian 5, nomor 5) mencatat bahwa Hybrid (gamma = 4, alpha = 0, beta = 0) punya NDCG@10 tertinggi di grid, yaitu 0,00944, tetapi selisihnya dari Popularity (0,00922) belum diuji. Model ini dibangun ulang dengan pengaturan MF dan TF-IDF yang sama seperti freeze. NDCG@10 hasil rebuild cocok dengan `grid_results.csv`.

| Hybrid (4, 0, 0) vs | Metrik | Selisih relatif | CI 95% selisih | p | p Holm (6) |
|---|---|---:|---|---:|---:|
| Popularity | NDCG@10 | +2,4% | [-0,0013; +0,0017] | 0,810 | 0,810 |
| Popularity | Recall@10 | +22,4% | [+0,0005; +0,0054] | 0,050 | 0,100 |
| MF | NDCG@10 | +20,6% | [+0,0008; +0,0025] | 0,001 | **0,003** |
| MF | Recall@10 | +25,0% | [+0,0014; +0,0051] | <0,001 | **0,001** |
| Hybrid final (8, 0, 24) | NDCG@10 | +26,6% | [+0,0012; +0,0028] | <0,001 | **<0,001** |
| Hybrid final (8, 0, 24) | Recall@10 | +36,0% | [+0,0028; +0,0059] | <0,001 | **<0,001** |

Cara membaca:

- **Terhadap Popularity:** NDCG@10 praktis sama. Di Recall@10, CI bootstrap tidak memuat nol, tetapi Wilcoxon tidak signifikan setelah koreksi. Jadi ada indikasi keunggulan di Recall@10, tetapi belum cukup kuat.
- **Terhadap MF dan hybrid final:** Hybrid (4, 0, 0) jelas lebih akurat. Namun long-tail exposure-nya hanya 8,4%, dibanding 63,9% pada hybrid final. Ini adalah trade-off akurasi vs long tail yang menjadi inti Track C. Hybrid final dipilih karena aturan seleksi memprioritaskan long-tail exposure dengan batas NDCG@10 ≥ 95% MF.

**Bias seleksi:** Hybrid (4, 0, 0) adalah konfigurasi terbaik dari 212 konfigurasi yang dinilai di validation yang sama. Karena itu, keunggulannya di sini cenderung terlalu tinggi (*winner's curse*). Hasil ini hanya bersifat eksploratif, tidak mengubah freeze, dan tidak boleh dijadikan alasan untuk mengganti model final sebelum test.

## 4. Rekomendasi untuk evaluasi test (W13)

1. Laporkan p-value Holm di samping p mentah. `run_w13_final.py` sudah menulis kolom `wilcoxon_p_holm` di `paired_stats.csv`.
2. Tetapkan kelompok uji sebelum test dibuka. Usulan: kelompok utama adalah perbandingan NDCG@10 antara hybrid final dan setiap baseline. Uji lain dilaporkan sebagai pendukung.
3. Jika Hybrid (4, 0, 0) ingin ditampilkan di test, tandai sebagai analisis post-hoc. Jangan menyebutnya model terpilih.

## 5. File

| File | Isi |
|---|---|
| `make_w13_stat_audit.py` | Skrip audit: koreksi Holm dan uji post-hoc |
| `experiments/w13_stat_audit/holm_w12.csv` | Uji W12 + p Holm (dua cara pengelompokan) + penanda kesimpulan yang berubah |
| `experiments/w13_stat_audit/posthoc_best_ndcg.csv` | Uji berpasangan Hybrid (4, 0, 0) |
| `experiments/w13_stat_audit/run_info.json` | Waktu run, metrik Top-10 Hybrid (4, 0, 0), dan provenance |
