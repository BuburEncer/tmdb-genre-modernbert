# Evaluasi ModernBERT untuk klasifikasi genre

Laporan ini membahas run final `modernbert-base-v11` (Kaggle, kernel versi 31) pada dataset TMDB Movies v11. Run sebelumnya memakai TMDB 5000. Barisnya tetap ada di `results/results.csv` sebagai log, tapi tidak dibahas lagi di sini karena data dan test set-nya berbeda.

## Setup run

| | |
|---|---|
| Data | Kaggle `ibnuqayyim/tmdb-movies-v11`, 1.538.765 baris. Setelah disaring tersisa 76.689 film: `id` unik, punya `overview` dan `genres`, bukan film dewasa, `vote_count >= 10`, label `TV Movie` dibuang |
| Split | 70/15/15 dengan iterative stratification, seed 42: 53.743 / 11.471 / 11.475 film (hash `261c3d1f…`, `splits/split_v2.json`) |
| Model | `answerdotai/ModernBERT-base`, 18 output sigmoid, loss BCE dengan `pos_weight = sqrt(neg/pos)` per genre dari data train |
| GPU | Tesla T4, fp16, sekitar 85 menit untuk seluruh notebook |
| Training | lr 5e-5, batch 32, `max_length` 224, maksimal 5 epoch, seed 42, `full_determinism=True` |
| Checkpoint | 5 epoch dijalankan, checkpoint terbaik dari epoch 3 (macro-F1 validasi @0.5 = 0.670) |
| Threshold | di-tune per genre di validasi, grid 0.05 sampai 0.95 |
| Library | torch 2.11.0, transformers 5.20.2, scikit-learn 1.6.1, iterative-stratification 0.1.9 |

Nilai `pos_weight` dari 1.16 (Drama) sampai 7.36 (Western).

## Kurva training

| Epoch | train loss | val loss | val macro-F1 | val micro-F1 |
|---|---|---|---|---|
| 1 | 0.368 | 0.296 | 0.669 | 0.685 |
| 2 | 0.245 | 0.287 | 0.669 | 0.687 |
| 3 | 0.151 | 0.343 | **0.670** | 0.693 |
| 4 | 0.070 | 0.438 | 0.670 | 0.691 |
| 5 | 0.024 | 0.496 | 0.663 | 0.688 |

Model sudah hampir di puncak setelah satu epoch. Mulai epoch 3, val loss naik terus sementara train loss turun ke 0.02, jadi model mulai menghafal data train. Macro-F1 validasi tidak ikut turun sampai epoch 5, sehingga early stopping (patience 2) tidak sempat menghentikan training. Checkpoint epoch 3 yang dipakai.

## Hasil test

Threshold dipilih dari validasi, lalu dipakai satu kali pada 11.475 film test.

| Metrik | Test |
|---|---|
| micro-F1 | 0.6983 |
| macro-F1 | 0.6775 |
| samples-F1 | 0.7079 |
| mAP | 0.7216 |

Tuning threshold hanya menaikkan macro-F1 validasi sedikit, dari 0.670 ke 0.676. Threshold berkisar dari 0.40 (Mystery) sampai 0.80 (Animation). Comedy, Fantasy dan Thriller tetap 0.5.

Aturan threshold bersama untuk genre dengan kurang dari 25 contoh validasi tidak aktif di run ini. Genre paling langka, Western, punya ratusan contoh di validasi.

## F1 per genre

Dihitung ulang dari `test_predictions.csv`. Rata-ratanya sama dengan macro-F1 test (0.6775).

| Genre | F1 | Support | FP | FN |
|---|---|---|---|---|
| Documentary | 0.846 | 916 | 136 | 144 |
| Western | 0.821 | 209 | 21 | 49 |
| Animation | 0.806 | 943 | 160 | 198 |
| Horror | 0.800 | 1452 | 255 | 314 |
| Drama | 0.764 | 4893 | 1520 | 928 |
| Comedy | 0.754 | 3683 | 1155 | 756 |
| Science Fiction | 0.725 | 783 | 200 | 224 |
| War | 0.714 | 324 | 90 | 94 |
| Music | 0.696 | 459 | 155 | 131 |
| Action | 0.681 | 1622 | 515 | 519 |
| Romance | 0.638 | 1725 | 753 | 565 |
| Family | 0.636 | 865 | 292 | 325 |
| Thriller | 0.635 | 1952 | 983 | 586 |
| Crime | 0.622 | 1167 | 583 | 378 |
| Adventure | 0.556 | 912 | 413 | 402 |
| Fantasy | 0.541 | 716 | 399 | 303 |
| History | 0.493 | 407 | 311 | 172 |
| Mystery | 0.466 | 705 | 693 | 280 |

Genre yang dulu paling lemah di TMDB 5000, yaitu Documentary, Western dan War, sekarang termasuk yang terbaik. Di test v11 ketiganya punya 209 sampai 916 film, sedangkan di test TMDB 5000 hanya 12 sampai 22 film, jadi angkanya juga jauh lebih stabil.

Genre yang paling sulit adalah Mystery, History, Fantasy dan Adventure. Mystery punya 693 tebakan salah (FP) dari threshold 0.40, lebih banyak daripada film Mystery yang terlewat.

## Genre yang tumpang tindih

| Genre kecil | Film di test | Juga genre besar | Terlewat | Terlewat, tapi genre besar ditebak |
|---|---|---|---|---|
| Mystery (besar: Thriller) | 705 | 406 | 280 | 116 |
| History (besar: Drama) | 407 | 309 | 172 | 110 |

Sebagian besar film Mystery dan History juga berlabel genre besarnya. Saat model melewatkan genre kecil ini, sekitar 40 sampai 65 persen di antaranya tetap menebak genre besarnya. Model menangkap "film ini thriller" atau "film ini drama", tapi belum bisa membedakan unsur misteri atau sejarahnya.

## Contoh prediksi test

| Hasil | Film | Genre asli | Prediksi |
|---|---|---|---|
| benar | Avengers: Endgame | Action, Adventure, Science Fiction | Action, Adventure, Science Fiction |
| benar | Captain America: Civil War | Action, Adventure, Science Fiction | Action, Adventure, Science Fiction |
| benar | Captain America: The First Avenger | Action, Adventure, Science Fiction | Action, Adventure, Science Fiction |
| benar | Harry Potter and the Order of the Phoenix | Adventure, Fantasy | Adventure, Fantasy |
| benar | The Revenant | Adventure, Drama, Western | Adventure, Drama, Western |
| salah | Joker | Crime, Drama, Thriller | Crime, Horror, Thriller |
| salah | The Lord of the Rings: The Fellowship of the Ring | Action, Adventure, Fantasy | Adventure, Animation, Fantasy |
| salah | The Wolf of Wall Street | Comedy, Crime, Drama | Crime, Drama |
| salah | Doctor Strange | Action, Adventure, Fantasy | Action, Adventure, Fantasy, Science Fiction |
| salah | Se7en | Crime, Mystery, Thriller | Crime, Horror, Mystery, Thriller |

Contoh diambil dari urutan pertama di file prediksi test. Kelima contoh salah tetap menebak dua sampai tiga genre yang benar. *Doctor Strange* dan *Se7en* mendapat semua genre yang benar ditambah satu genre lain. Science Fiction untuk *Doctor Strange* dan Horror untuk *Se7en* masih tebakan yang wajar.

Di seluruh test:

- 3.373 dari 11.475 film (29%) tepat semua genre.
- 7.466 film lain punya minimal satu genre benar, jadi 94% film punya minimal satu genre benar.
- 45 film tidak mendapat genre sama sekali.
- Rata-rata 2.27 genre ditebak per film, sedikit lebih banyak dari label asli (2.07).

## Keterbatasan

- Satu run, satu seed. Variasi antar seed belum diukur.
- Film hanya dibuang ganda berdasarkan `id`. Dicek setelah run: 24 film test punya `overview` yang persis sama dengan film lain di train atau validasi (misalnya rilis ulang dengan `id` berbeda). Itu 0,2% dari test, jadi pengaruhnya ke metrik kecil, tapi angkanya bisa sedikit optimis.
- Model overfit setelah epoch 2 (val loss naik). Epoch lebih sedikit atau learning rate lebih kecil mungkin memberi hasil yang sama dengan waktu lebih singkat, tapi belum dicoba.
- Hasil tidak bisa dibandingkan langsung dengan run TMDB 5000 (macro-F1 test 0.6594), karena data, label dan test set-nya berbeda.
- Saringan `vote_count >= 10` membuat model hanya dilatih dan diuji pada film yang cukup dikenal. Performa untuk film yang sangat jarang ditonton tidak diketahui.
- 28% film tidak punya keywords, jadi teks inputnya hanya judul, tagline dan sinopsis.
- Model hanya melihat teks. Pemeran, sutradara dan durasi tidak dipakai, sesuai scope proyek.
- Genre TMDB diisi manual oleh pengguna, jadi sebagian "kesalahan" bisa jadi tebakan yang wajar.
- Belum dicek ke dosen apakah dataset selain TMDB 5000 boleh dipakai untuk UAS.
