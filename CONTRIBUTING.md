# Panduan Kontribusi

Terima kasih telah berkontribusi pada proyek ini!

## Alur Kerja

1. **Buat branch baru** dari `main` untuk setiap fitur atau perbaikan
   ```powershell
   git checkout main
   git pull origin main
   git checkout -b nama-branch-kamu
   ```

2. **Commit perubahan kamu** dengan pesan yang jelas
   ```powershell
   git add <file>
   git commit -m "Deskripsi singkat perubahan"
   ```

3. **Push ke remote** dan buat Pull Request ke `main`
   ```powershell
   git push origin nama-branch-kamu
   ```

## Aturan Penting

- **Jangan commit langsung ke `main`** — selalu lewat Pull Request
- **Commit kode sebelum menjalankan eksperimen** agar `git_dirty` di log bersih
- **Jangan hapus atau ubah isi `outputs/w6/`** — dipakai untuk reproduksi baseline
- **Test set tidak boleh digunakan** sebelum evaluasi final W13

## Menjalankan Test

Sebelum push, pastikan semua test lulus:

```powershell
python -m unittest discover -s tests -v
```

## Struktur Commit

Gunakan format pesan commit yang deskriptif:

```
<tipe>: <deskripsi singkat>

<detail opsional>
```

Tipe yang umum dipakai:
- `feat` — fitur baru
- `fix` — perbaikan bug
- `docs` — perubahan dokumentasi
- `refactor` — refaktor kode tanpa mengubah fungsionalitas
- `test` — tambah atau perbaiki test

## Konvensi Penamaan Run Eksperimen

Format: `<Eksperimen>_<model>_<parameter>_s<seed>`

Contoh:
- `E2_mf_f64_s42`
- `E4_mf_rerank_f64_a10_b12_s42`
