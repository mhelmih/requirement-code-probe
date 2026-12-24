# Requirement-Code Probe

Pertanyaan: saat LLM membaca sesuatu yang salah, apakah ada "tanda salah" di dalam aktivasinya?

| Langkah | Data | Status |
|---|---|---|
| 1. Replikasi | Kalimat kota benar/salah dari *Geometry of Truth* | Selesai |
| 2. Ekstensi | Satu kebutuhan perangkat lunak dan satu fungsi | Dataset: 5 dari 50 aturan |

Langkah 1 adalah replikasi **sebagian** dari Marks & Tegmark, [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824) (COLM 2024). Paper memakai LLaMA-2, sedangkan repo ini memakai Qwen2.5-1.5B. Repo ini juga tidak mengulang uji kausal dan metode CCS.

Baru pertama kali belajar? Mulai dari [notebook belajar](notebooks/01_belajar_probe.ipynb).

Laporan lengkap: [report/report.pdf](report/report.pdf).

## Cara menjalankan

```bash
uv sync
uv run python src/download_data.py
uv run python src/extract_activations.py
uv run python src/train_probe.py
uv run python src/compare_probes.py
uv run python src/report_results.py
```

Langkah kedua mengunduh Qwen2.5-1.5B (sekitar 3 GB) saat pertama kali berjalan.

## Metode

- **Model:** Qwen2.5-1.5B (base), revisi `8faed76`.
- **Data:** 1.496 kalimat tentang 748 kota, 50% benar.
- **Aktivasi:** token terakhir (tanda titik), di embedding dan 28 layer.
- **Probe:** logistic regression dan mass-mean. Mass-mean di sini tidak memakai koreksi kovarians yang dipakai paper untuk data uji yang sejenis dengan data latih.
- **Pembagian data:** 20% kota untuk uji akhir. Satu kota tidak pernah muncul di data latih dan data uji sekaligus.
- **Pemilihan layer:** 5-fold cross-validation, hanya pada 80% data latih.

## Hasil

![Akurasi probe per layer](results/cities_per_layer.png)

| Uji pada kota yang belum pernah dilihat | Logistic regression (layer 14) | Mass-mean (layer 11) |
|---|---|---|
| Kalimat biasa, akurasi | 99,3% | 98,0% |
| Kalimat negasi, akurasi | 46,0% | 49,3% |
| Kalimat negasi, AUC | 0,002 | 0,003 |
| Dilatih pada keduanya: kalimat biasa, akurasi | 99,3% | 89,7% |
| Dilatih pada keduanya: kalimat negasi, akurasi | 99,3% | 76,3% |

Baseline kata tanpa LLM mendapat 47,7%. Probe dengan label acak mendapat sekitar 50%.

### Arti hasil negasi

AUC 0,5 berarti tidak ada sinyal. AUC mendekati 0 berarti urutannya **terbalik**. Probe memberi skor lebih tinggi pada "Lodz is not in Poland" (salah) daripada "Lodz is not in the Dominican Republic" (benar).

Jadi, probe yang dilatih hanya pada kalimat biasa kemungkinan membaca "kota dan negara ini cocok" atau "kalimat ini mungkin", bukan "kalimat ini benar". Qwen memberi probabilitas lebih tinggi pada kalimat negasi yang benar hanya di 0,5% kota. Paper asli juga melaporkan pola terbalik ini di layer awal LLaMA-2-13B. Pada 5 pembagian data, pola ini paling jelas di layer 8-15 (AUC rata-rata di bawah 0,1), lalu melemah di layer berikutnya. Informasi benar/salah untuk kedua jenis kalimat tetap bisa dibaca secara linear jika probe dilatih pada keduanya.

## Dataset kebutuhan dan kode

Tulis aturan di `data/requirement_code/rules.toml`, lalu jalankan:

```bash
uv run python src/build_requirement_code.py
```

Skrip itu menjalankan setiap fungsi untuk memeriksa labelnya. Jika semua aturan valid, skrip membuat `pairs.csv`. Setiap aturan menghasilkan 4 contoh: 2 cocok dan 2 tidak cocok. Setiap kebutuhan dan setiap kode muncul sekali di masing-masing label.

Cara menambah aturan:

1. Tulis kebutuhan A dan kebalikannya, kebutuhan B.
2. Isi `cases` dari kebutuhannya, sebelum menulis kode. Sertakan nilai batas.
3. Tulis kode A dan kode B dengan nama fungsi yang sama dan netral.
4. Variasikan jenis logika dan kata-katanya. Jangan selalu memasangkan "at least" dengan `>=`.
5. Jangan selalu menaruh jenis logika yang sama di versi A.

### Apakah probe lain lebih akurat?

Akurasi uji rata-rata dari 5 pembagian kota. Layer ditentukan sebelum melihat hasil, dan setting probe tidak dioptimalkan.

| Probe | Layer 5 | Layer 8 | Layer 11 | Layer 14 | Layer 20 | Layer 28 |
|---|---|---|---|---|---|---|
| Mass-mean | 47,1% | 76,7% | 97,8% | 97,4% | 95,3% | 79,1% |
| Logistic regression | 79,8% | 94,4% | 99,5% | 99,7% | 99,6% | 98,6% |
| LDA | 78,8% | 94,7% | 99,3% | 99,7% | 99,7% | 99,4% |
| Linear SVM | 80,0% | 94,2% | 99,5% | 99,7% | 99,7% | 99,0% |
| k-NN (k=5) | 71,6% | 87,5% | 98,2% | 98,5% | 98,7% | 96,7% |
| MLP (64 neuron) | 79,1% | 94,2% | 99,1% | 99,1% | 99,2% | 99,1% |

Probe nonlinear (MLP dan k-NN) tidak mengalahkan logistic regression secara berarti. LDA pada dasarnya adalah mass-mean dengan koreksi kovarians, dan akurasinya tetap tinggi di layer 28. Jadi, penurunan mass-mean di layer akhir berasal dari metode yang disederhanakan, bukan dari hilangnya informasi.

## Keterbatasan

- Hanya satu model dan satu topik. Tabel hasil utama di atas memakai satu pembagian data. Laporan memakai rata-rata 5 pembagian, jadi angkanya sedikit berbeda.
- Model dipilih karena terbuka dan muat di laptop, bukan dari perbandingan antar-model.
- Model memberi probabilitas lebih tinggi pada kalimat benar di 99,9% kota. Karena itu, dataset ini tidak bisa memisahkan "benar" dari "mungkin".
- Probe menunjukkan bahwa informasi itu ada, bukan bahwa model memakainya. Belum ada uji kausal.

## Data

`src/download_data.py` mengunduh dataset dari [repo penulis](https://github.com/saprmarks/geometry-of-truth). Dataset itu tidak disalin ke sini karena repo asalnya tidak mencantumkan lisensi.
