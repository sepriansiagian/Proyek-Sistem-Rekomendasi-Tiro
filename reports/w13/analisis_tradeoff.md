# W13 — Kurva trade-off akurasi vs long tail (RQ2)

Semua angka berasal dari **validation**, dari 212 konfigurasi grid W12 (`experiments/w12_final/grid_results.csv`). Tidak ada model yang dilatih ulang, dan test tidak dibuka.

Analisis ini menjawab tindak lanjut nomor 5 di `reports/w10/analisis_awal.md`: laporkan seluruh kurva trade-off, bukan hanya titik yang terpilih.

Reproduksi: `python make_w13_tradeoff.py` (beberapa detik).

![Trade-off NDCG@10 vs long-tail exposure@10](tradeoff_ndcg_longtail.svg)

## 1. Ringkasan

1. **Semua titik di Pareto front adalah hybrid (E5).** Front untuk NDCG@10 vs long-tail exposure@10 terdiri dari 23 konfigurasi, dan semuanya hybrid. Tidak ada rerank E4 maupun baseline yang masuk front. Artinya, untuk setiap rerank E4 selalu ada hybrid yang sama baiknya atau lebih baik di kedua metrik. Menambahkan TF-IDF ke skor MF menghasilkan trade-off yang lebih baik daripada hanya mengatur bobot popularitas dan bonus long-tail.
2. **Model final, Hybrid (8, 0, 24), berada di kedua Pareto front**, yaitu front exposure dan front long-tail recall. Model ini juga punya long-tail exposure dan long-tail recall tertinggi di antara 142 konfigurasi yang lolos batas NDCG. Jadi aturan seleksi W12 memilih titik yang efisien, bukan titik yang didominasi konfigurasi lain.
3. **Harga long tail dalam akurasi.** Dari titik NDCG tertinggi, Hybrid (4, 0, 0), ke model final:
   - NDCG@10 turun 21,0% (0,00944 → 0,00746);
   - long-tail exposure naik dari 8,4% ke 63,9%;
   - item long-tail relevan yang berhasil direkomendasikan naik dari 31 ke 98 (3,2 kali), dan long-tail recall naik dari 0,67% ke 2,13%.
4. **TF-IDF murni didominasi.** TF-IDF (20k) punya exposure 20,6% dengan NDCG@10 0,00733. Hybrid (4, 0, 6) mencapai exposure yang hampir sama (21,0%) dengan NDCG@10 0,00918, atau 25% lebih tinggi.

## 2. Pareto front: NDCG@10 vs long-tail exposure@10

Sebuah konfigurasi masuk front jika tidak ada konfigurasi lain yang sama atau lebih baik di kedua metrik dan lebih baik di salah satunya. Tabel lengkap ada di `experiments/w13_tradeoff/pareto_exposure.csv`. Berikut titik-titik pentingnya:

| Konfigurasi (gamma, alpha, beta) | NDCG@10 | % dari NDCG terbaik | LT exposure | LT recall | LT hits |
|---|---:|---:|---:|---:|---:|
| Hybrid (4, 0, 0), NDCG tertinggi | 0,00944 | 100,0% | 8,4% | 0,67% | 31 |
| Hybrid (4, 0, 6) | 0,00918 | 97,2% | 21,0% | 1,09% | 50 |
| Hybrid (4, 0, 9) | 0,00877 | 92,9% | 30,3% | 1,33% | 61 |
| Hybrid (8, 0, 12) | 0,00847 | 89,6% | 40,1% | 1,50% | 69 |
| Hybrid (8, 0, 18) | 0,00800 | 84,7% | 53,1% | 1,85% | 85 |
| **Hybrid (8, 0, 24), final** | **0,00746** | **79,0%** | **63,9%** | **2,13%** | **98** |
| Hybrid (4, 10, 24), exposure tertinggi | 0,00688 | 72,9% | 77,1% | 2,50% | 115 |

Batas seleksi W12 adalah NDCG@10 ≥ 95% MF = 0,00744. Semua titik front di atas model final lolos batas ini. Model final adalah titik front terakhir sebelum batas, dan titik front berikutnya sudah di bawah batas.

**Bentuk kurva.** Bagian awal front relatif datar. Exposure bisa dinaikkan dari 8% ke 21% dengan kehilangan NDCG hanya 2,8%. Setelah sekitar 40% exposure, setiap tambahan exposure makin mahal dalam NDCG. Jadi, kalau tujuan tim adalah meningkatkan long tail tanpa kehilangan banyak akurasi, wilayah exposure 20–30% memberi kompromi yang paling murah.

## 3. Pareto front: NDCG@10 vs long-tail recall@10

Exposure hanya mengukur seberapa sering item long-tail muncul, bukan apakah item itu relevan. Front kedua memakai long-tail recall, yaitu porsi item long-tail relevan yang berhasil direkomendasikan (`experiments/w13_tradeoff/pareto_lt_recall.csv`, 20 konfigurasi). Hasilnya konsisten:

- Semua titik front tetap hybrid (E5), dan model final tetap berada di front.
- Long-tail recall naik hampir searah dengan exposure (0,67% → 2,13% → 2,50%). Jadi, di grid ini, exposure long-tail yang lebih tinggi memang disertai lebih banyak hit long-tail yang relevan.

Keterbatasan nomor 3 di laporan W12 tetap berlaku. Exposure 63,9% jauh di atas porsi item long-tail di katalog (25,6%) dan di target relevan (18,6%). Jadi sebagian besar slot long-tail tetap tidak relevan.

## 4. Keterbatasan

1. **Hanya validation, dan grid-nya post-hoc.** Front dihitung dari data yang sama dengan yang dipakai untuk memilih model. Posisi titik-titik di test bisa bergeser, terutama untuk model final yang hanya 0,3% di atas batas NDCG.
2. **Tanpa ketidakpastian.** Titik-titik front tidak diberi interval kepercayaan. Banyak selisih NDCG antar titik yang berdekatan lebih kecil daripada lebar CI bootstrap di `reports/w13/koreksi_uji_berganda.md` (sekitar ±0,001). Bentuk umum kurva bisa dipercaya, tetapi urutan dua titik yang bersebelahan belum tentu.
3. **Grid terbatas.** Gamma hybrid hanya {0,5; 1; 2; 4; 8} dan beta paling tinggi 24. Semua titik front memakai gamma 4 atau 8, dan model final ada di gamma dan beta maksimum. Front di luar rentang ini belum diketahui (lihat keterbatasan nomor 2 di laporan W12).

## 5. Saran untuk laporan akhir

- Gunakan gambar `tradeoff_ndcg_longtail.svg` sebagai figur utama RQ2. Gambar ini menunjukkan seluruh trade-off, bukan hanya satu titik.
- Saat mengevaluasi di test (W13), cukup laporkan model final dan baseline. Jangan menghitung ulang front di test, karena itu sama dengan memilih ulang model.

## 6. File

| File | Isi |
|---|---|
| `make_w13_tradeoff.py` | Skrip analisis dan pembuat gambar |
| `experiments/w13_tradeoff/pareto_exposure.csv` | Front NDCG@10 vs LT exposure@10 (23 konfigurasi) |
| `experiments/w13_tradeoff/pareto_lt_recall.csv` | Front NDCG@10 vs LT recall@10 (20 konfigurasi) |
| `experiments/w13_tradeoff/summary.json` | Angka kunci yang dikutip di dokumen ini |
| `reports/w13/tradeoff_ndcg_longtail.svg` | Gambar trade-off (arahkan kursor ke titik untuk detail tiap konfigurasi) |
