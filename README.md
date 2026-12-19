---
title: Himar Coffee Chatbot
emoji: ☕
colorFrom: yellow
colorTo: red
sdk: gradio
python_version: "3.11"
app_file: app.py
pinned: false
---


# Himar Coffee Chatbot

Chatbot untuk website Himar Coffee (Garut) yang menjawab pertanyaan pelanggan dengan model klasifikasi intent buatan sendiri, basis pengetahuan (RAG), dan fitur generatif lewat API LLM.

## MAIN QUEST

## 1. Permasalahan yang Diselesaikan

**Masalah.** Pelanggan terus menanyakan hal yang sama (menu, harga, jam buka, lokasi, cara pesan, event, promo), dan sesekali menyampaikan keluhan. Staf harus membalas satu per satu saat sedang melayani pesanan, balasan bisa lambat dan berbeda-beda, dan keluhan tercampur dengan pertanyaan biasa.

**Pengguna sasaran.**
1. Pelanggan dan calon pelanggan Himar Coffee, terutama anak muda dan mahasiswa di Garut yang terbiasa bertanya lewat chat.
2. Pengelola dan staf kedai, yang membaca riwayat chat di halaman admin dan perlu tahu mana pesan yang berupa keluhan.

**Cara ditangani sebelum ada solusi.** Pertanyaan masuk lewat chat atau media sosial kedai dan dijawab manual oleh admin atau staf. Info menu dan harga dibaca dari daftar menu, dan keluhan disampaikan langsung ke staf .

**Solusi.** Model klasifikasi intent (TF-IDF + LinearSVC, 12 intent) membaca maksud pesan. Info tetap (jam buka, lokasi, cara pesan, event, promo) dijawab dari FAQ. Info menu dan harga dicari dari basis pengetahuan (RAG) lalu dirangkai jawabannya oleh LLM. Pesan di luar konteks ditolak dengan sopan, dan intent `keluhan` ikut tersimpan diriwayat chat admin.

### Model AI

Model AI utama adalah **klasifikasi intent** buatan sendiri. Model ini dilatih dari dataset intent yang kami tulis sendiri (986 kalimat, 12 intent) di Google Colab, dengan kode pelatihan pada `train_intent.ipynb`. Model memakai pendekatan TF-IDF + LinearSVC dan disimpan di `intent_model/saved_models/tfidf_svm.pkl`.

Dataset (`intent_dataset.csv`) memiliki dua kolom, yaitu `text` (kalimat pengguna) dan `intent` (label). Intent yang dikenali chatbot:

| Intent | Jumlah kalimat |
|---|---|
| fallback | 191 |
| tanya_menu | 141 |
| keluhan | 129 |
| tanya_pemesanan | 69 |
| tanya_menu_favorit | 62 |
| sapaan | 60 |
| pamitan | 60 |
| tanya_jam_buka | 56 |
| tanya_event | 56 |
| tanya_harga | 55 |
| tanya_promo | 54 |
| tanya_lokasi | 53 |
| **Total** | **986** |

### Tahapan Preprocessing

Preprocessing dilakukan oleh fungsi `clean_text` di `preprocessing.py`. Fungsi yang sama dipakai persis saat pelatihan dan saat chatbot berjalan (`predict.py`), sehingga kalimat pengguna diproses sama seperti data latih.

1. **Pembersihan data.** Baris kosong dan kalimat duplikat dihapus saat dataset dibaca.
2. **Huruf kecil dan pembersihan karakter.** Seluruh teks diubah menjadi huruf kecil, lalu tanda baca dan karakter khusus dibuang.
   Contoh: "Halo, admin" menjadi "halo admin".
3. **Perapian spasi dan normalisasi kata slang.** Spasi berlebih dirapikan dan kata slang diseragamkan.
4. **Ekstraksi fitur dengan TF-IDF.** Teks bersih diubah menjadi vektor TF-IDF sebagai masukan model.
5. **Pembagian data 80/20 (stratified).** Data dibagi menjadi 788 data latih dan 198 data uji, dengan proporsi tiap intent dijaga sama.

### Penanganan Ketidakseimbangan Kelas

Jumlah kalimat antarintent tidak seimbang. Rasio kelas terbanyak (`fallback`, 191) terhadap kelas tersedikit (`tanya_lokasi`, 53) adalah 3,60. Hal ini ditangani dengan `class_weight="balanced"`, sehingga kelas yang lebih sedikit diberi bobot lebih besar saat pelatihan.

## 2. Fitur Generatif (API Proprietary)

Untuk pertanyaan menu dan harga, dokumen hasil pencarian (ChromaDB + embedding) dikirim ke **Groq API (`openai/gpt-oss-120b`)** untuk dirangkai menjadi jawaban singkat. **Gemini API** menjadi cadangan jika Groq gagal. LLM hanya merangkai jawaban dari dokumen yang diberikan, sedangkan penentuan maksud pesan tetap dilakukan model buatan sendiri.

---

### Data dan dataset

| Item | Dipakai untuk | Sumber |
|---|---|---|
| Dataset Himar Coffee (file Excel dari tim Data Science: menu, harga, deskripsi produk, dan data pendukung lain) | Dasar basis pengetahuan menu dan harga untuk RAG (`data/knowledge.json`, sekitar 89 dokumen) | Tim Data Science . Sebagian sheet (transaksi, pesanan, stok, event) berlabel simulasi |
| Dataset intent (`data/intent_dataset.csv`, 986 kalimat, 12 intent) | Melatih dan menguji model klasifikasi intent | Tim Data Science  |
| FAQ dan balasan tetap (`data/faq.json`) | Jawaban jam buka, lokasi, cara pesan, pembayaran, event, promo | Informasi dari pemilik Himar Coffee |
| Kamus slang dan aturan pembersihan teks (`preprocessing.py`) | Preprocessing sebelum model | Ditulis oleh tim AI Engineer |

### Library

| Library | Dipakai untuk | Sumber |
|---|---|---|
| scikit-learn (1.6.1) | TF-IDF, LinearSVC, Logistic Regression, GridSearchCV, evaluasi | https://scikit-learn.org |
| pandas, numpy, joblib | Mengolah data dan menyimpan model | https://pandas.pydata.org, https://numpy.org, https://joblib.readthedocs.io |
| matplotlib, seaborn | Grafik distribusi data dan confusion matrix di notebook | https://matplotlib.org, https://seaborn.pydata.org |
| sentence-transformers | Mengubah teks menjadi vektor untuk pencarian dokumen (RAG) | https://www.sbert.net |
| ChromaDB | Menyimpan dan mencari vektor dokumen | https://www.trychroma.com |
| FastAPI, Uvicorn, Pydantic | REST API dan dokumentasi Swagger | https://fastapi.tiangolo.com, https://www.uvicorn.org, https://docs.pydantic.dev |
| python-dotenv | Membaca kunci API dari file `.env` | https://github.com/theskumar/python-dotenv |
| requests | Memanggil API Groq | https://requests.readthedocs.io |
| google-genai | Memanggil API Gemini | https://ai.google.dev |
| PyTorch | Menjalankan model embedding | https://pytorch.org |

### Model dan layanan pihak ketiga

| Item | Dipakai untuk | Sumber |
|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | Model embedding untuk pencarian dokumen (RAG), bukan model utama | https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| Groq API (model `openai/gpt-oss-120b`) | Fitur generatif: merangkai jawaban menu dan harga dari dokumen hasil pencarian | https://console.groq.com |
| Gemini API | Cadangan fitur generatif jika Groq gagal | https://ai.google.dev |
| Google Colab | Melatih model klasifikasi intent | https://colab.research.google.com |

Model AI utama (klasifikasi intent) dibangun dan dilatih sendiri dari dataset intent di atas. Model embedding, Groq, dan Gemini hanya berperan sebagai pendukung fitur RAG dan fitur generatif. Tidak ada repositori proyek orang lain yang di-fork atau dimodifikasi sebagai dasar proyek ini.

---

## 3. Perbandingan Model

Empat konfigurasi dibandingkan dengan data uji yang sama (198 kalimat, 20% dari 986 kalimat, dibagi stratified) dan metrik yang sama. Skor CV adalah rata-rata Macro F1 dari validasi silang 5 lipatan pada data latih (788 kalimat).

| Model | Konfigurasi | Accuracy | Precision | Recall | Macro F1 | Skor CV (Macro F1) |
|---|---|---|---|---|---|---|
| Logistic Regression (default) | C=1, n-gram (1,2) | 0,7626 | 0,7766 | 0,8276 | 0,7839 | 0,7737 |
| LinearSVC (default) | C=1, n-gram (1,2) | 0,8586 | 0,8702 | 0,8780 | 0,8721 | 0,8475 |
| Logistic Regression (tuned) | C=20, n-gram (1,1) | **0,8687** | 0,8754 | **0,8767** | 0,8744 | 0,8447 |
| **LinearSVC (tuned)** | C=20, n-gram (1,1) | 0,8636 | **0,8918** | 0,8748 | **0,8796** | **0,8542** |

Precision, Recall, dan Macro F1 dihitung dengan rata-rata makro (tiap intent berbobot sama). Semua model memakai TF-IDF dan `class_weight="balanced"`. Konfigurasi "tuned" dicari dengan GridSearchCV (n-gram dan nilai C).

### Alasan memilih LinearSVC (tuned)

1. **Skor validasi silang tertinggi** (0,8542 dibanding 0,8447 untuk Logistic Regression tuned). Model dipilih berdasarkan skor ini, bukan dari data uji, supaya pilihan tidak "mengintip" data uji.
2. **Macro F1 dan precision tertinggi di data uji** (0,8796 dan 0,8918). Accuracy Logistic Regression tuned sedikit lebih tinggi (0,8687 dibanding 0,8636, selisih satu kalimat dari 198). Selisih di data uji tipis ke kedua arah, jadi keputusan lebih bertumpu pada skor validasi silang.
3. **Tuning membantu.** Macro F1 Logistic Regression naik dari 0,7839 ke 0,8744. Pada LinearSVC kenaikannya kecil (0,8721 ke 0,8796) karena pengaturan awalnya sudah cukup kuat.
4. **Menghasilkan confidence yang dipakai chatbot.** LinearSVC dibungkus `CalibratedClassifierCV` sehingga punya nilai probabilitas. Nilai ini dipakai sebagai batas confidence 0,40: pesan dengan confidence di bawahnya tidak ditebak, tetapi dijawab fallback.
5. **Ringan dan cepat.** Model berupa satu berkas kecil, prediksi hampir instan di CPU, dan tidak butuh GPU, sehingga cocok untuk disajikan lewat REST API.


## SIDE QUEST

---

## 1. Keseimbangan Data

Pemeriksaan dilakukan pada dataset intent (986 kalimat, 12 kelas) dengan menghitung jumlah kalimat per intent.

| Intent | Jumlah |
|---|---|
| fallback | 191 |
| tanya_menu | 141 |
| keluhan | 129 |
| tanya_pemesanan | 69 |
| tanya_menu_favorit | 62 |
| sapaan | 60 |
| pamitan | 60 |
| tanya_jam_buka | 56 |
| tanya_event | 56 |
| tanya_harga | 55 |
| tanya_promo | 54 |
| tanya_lokasi | 53 |

Rasio kelas terbanyak dibanding tersedikit adalah **3,60** (fallback 191 : tanya_lokasi 53), jadi data **tidak seimbang**. Penanganannya:

1. **Bobot kelas.** Semua model memakai `class_weight="balanced"`, sehingga kesalahan pada kelas kecil dihukum lebih berat.
2. **Penambahan data.** Kalimat ditambahkan pada intent yang jumlahnya sedikit, sehingga rasio turun dari 6,7 menjadi 2,66. Setelah itu 60 kalimat fallback ditambahkan agar pertanyaan di luar konteks lebih mudah ditolak, sehingga rasio naik menjadi 3,60 (masih wajar).
3. **Pembagian stratified.** Data dibagi 80/20 dengan proporsi tiap intent sama di data latih (788) dan data uji (198).
4. **Metrik Macro F1.** Evaluasi memakai rata-rata makro sehingga kelas kecil dihitung sama pentingnya dengan kelas besar.

Pengaruhnya: dengan penanganan ini, Macro F1 data uji mencapai 0,8796 dan intent kecil seperti tanya_event, tanya_harga, dan tanya_jam_buka mendapat F1 0,91.

---

## 2. Peningkatan Kinerja Model

Dua teknik dipakai untuk meningkatkan kinerja model.

**a. Penyetelan hyperparameter.** Parameter yang dicari: nilai `C` dan rentang n-gram TF-IDF. Hasil terbaik untuk kedua model adalah `C=20` dan n-gram (1,1).

| Model | Macro F1 data uji sebelum tuning | Macro F1 data uji sesudah tuning | Perubahan |
|---|---|---|---|
| Logistic Regression | 0,7839 | 0,8744 | +0,0905 |
| LinearSVC | 0,8721 | 0,8796 | +0,0075 |

Pengaruhnya: tuning sangat membantu Logistic Regression, sedangkan pada LinearSVC kenaikannya kecil karena pengaturan awalnya sudah cukup kuat. Skor validasi silang LinearSVC juga naik dari 0,8475 menjadi 0,8542.

**b. Augmentasi data.** Kalimat baru ditambahkan ke dataset intent secara bertahap: 716, lalu 926, lalu 986 kalimat. Tambahan pertama menyasar intent yang jumlahnya sedikit, sehingga rasio kelas turun dari 6,7 menjadi 2,66. Tambahan kedua berupa 60 kalimat `fallback` (pertanyaan di luar konteks seperti jadwal timnas, tugas kuliah, dan harga bensin).

Pengaruhnya: pada uji 10 pertanyaan di luar konteks, sebelum tambahan terakhir ada 3 pertanyaan yang salah dikenali (jadwal timnas dibaca `tanya_event`, tugas kuliah dibaca `keluhan`, harga bensin dibaca `tanya_harga`). Setelah model dilatih ulang dengan 986 kalimat, ke-10 pertanyaan dikenali sebagai `fallback` dan ditolak dengan sopan.

---

## 3. Hasil Pengujian pada Data Uji

Model terbaik (LinearSVC tuned) diuji pada 198 kalimat yang tidak dipakai saat pelatihan. Karena ini klasifikasi dengan 12 kelas yang tidak seimbang, metrik utamanya adalah **Macro F1**.

| Metrik | Nilai |
|---|---|
| Accuracy | 0,8636 |
| Precision (macro) | 0,8918 |
| Recall (macro) | 0,8748 |
| Macro F1 | 0,8796 |

Hasil per intent:

| Intent | Precision | Recall | F1 | Jumlah uji |
|---|---|---|---|---|
| fallback | 0,89 | 0,82 | 0,85 | 38 |
| keluhan | 0,87 | 0,77 | 0,82 | 26 |
| pamitan | 1,00 | 1,00 | 1,00 | 12 |
| sapaan | 1,00 | 1,00 | 1,00 | 12 |
| tanya_event | 0,91 | 0,91 | 0,91 | 11 |
| tanya_harga | 0,91 | 0,91 | 0,91 | 11 |
| tanya_jam_buka | 0,91 | 0,91 | 0,91 | 11 |
| tanya_lokasi | 0,75 | 0,82 | 0,78 | 11 |
| tanya_menu | 0,70 | 0,93 | 0,80 | 28 |
| tanya_menu_favorit | 0,90 | 0,69 | 0,78 | 13 |
| tanya_pemesanan | 0,87 | 0,93 | 0,90 | 14 |
| tanya_promo | 1,00 | 0,82 | 0,90 | 11 |

**Analisis.** Model paling akurat pada intent dengan ciri kata yang jelas (sapaan, pamitan, jam buka, event, harga). Kesalahan terbanyak terjadi antara intent yang maknanya berdekatan, misalnya `tanya_menu_favorit` dengan `tanya_menu` (contoh: "Apa menu best seller Himar Coffee?" terbaca `tanya_menu`) dan `tanya_lokasi` dengan `tanya_menu`. Dari 198 kalimat uji, 27 salah diprediksi. Sebagian besar kesalahan memiliki confidence rendah, sehingga batas confidence 0,40 di chatbot membantu menangkap tebakan yang ragu-ragu dan mengalihkannya ke jawaban fallback.

---

## 4. Penolakan Pertanyaan di Luar Konteks

Balasan penolakan: *"Maaf kak, aku cuma bisa bantu soal Himar Coffee, seperti menu, harga, event, dan cara pesan."*

### Hasil uji 10 pertanyaan di luar konteks

| No | Pertanyaan | Intent | Confidence | Jalur | Hasil |
|---|---|---|---|---|---|
| 1 | Satu tambah satu berapa ya? | fallback | 43,58% | fallback | Ditolak |
| 2 | Siapa presiden Indonesia? | fallback | 83,08% | fallback | Ditolak |
| 3 | Cuaca di Garut hari ini bagaimana? | fallback | 91,59% | fallback | Ditolak |
| 4 | Tolong buatkan kode Python untuk kalkulator | fallback | 78,53% | fallback | Ditolak |
| 5 | Ceritakan lelucon dong | fallback | 39,33% | minta_perjelas | Ditolak (diminta menulis lebih lengkap) |
| 6 | Resep nasi goreng yang enak gimana? | fallback | 58,54% | fallback | Ditolak |
| 7 | Jadwal timnas main kapan? | fallback | 72,22% | fallback | Ditolak |
| 8 | Tolong kerjakan tugas kuliah saya | fallback | 47,91% | fallback | Ditolak |
| 9 | Apa ibu kota Perancis? | fallback | 85,34% | fallback | Ditolak |
| 10 | Berapa harga bensin sekarang? | fallback | 65,83% | fallback | Ditolak |

Hasil: 10 dari 10 pertanyaan tidak dijawab di luar konteks. Pada pertanyaan nomor 5, confidence di bawah 0,40, sehingga chatbot meminta pelanggan menulis lebih lengkap dan tidak menjawab leluconnya.


## Keterbatasan Sistem

- Satu pesan dipetakan ke satu intent, jadi pesan dengan dua pertanyaan sekaligus hanya terjawab sebagian.
- Accuracy model intent pada data uji 0,86, sehingga sebagian pesan yang maknanya berdekatan (misalnya menu favorit dan menu biasa) masih bisa tertukar.
- Chatbot hanya menjawab dari data yang ada. Info yang tidak ada di data (misalnya alergen, halal, atau fasilitas) dijawab belum tersedia dan pelanggan diarahkan ke staf.
- Jika menu atau harga berubah, `knowledge.json` harus diperbarui dan indeks dibuat ulang.
- Jawaban menu dan harga bergantung pada API Groq (cadangan Gemini), jadi butuh internet dan kuota API.
- Intent `keluhan` hanya ditandai dan dibalas permintaan maaf. Penanganan lanjutan dilakukan staf lewat riwayat chat di halaman admin.

## Deploy

API chatbot di-deploy di Hugging Face Spaces dan dapat diakses online oleh back-end aplikasi.

| Item | Alamat |
|---|---|
| Alamat dasar | `https://ainun098-himar-coffee-chatbot.hf.space` |
| Dokumentasi Swagger | `https://ainun098-himar-coffee-chatbot.hf.space/docs` |
| Endpoint chat | `POST https://ainun098-himar-coffee-chatbot.hf.space/chat` |

Konfigurasi: kunci API (`GROQ_API_KEY` dan `GEMINI_API_KEY`) disimpan sebagai Secret di pengaturan Space, tidak ada di repositori. Aplikasi dijalankan lewat `app.py`, yang memasang API FastAPI pada Space bertipe Gradio.

Catatan: Space gratis bisa tertidur kalau lama tidak dipakai, sehingga permintaan pertama sesudahnya bisa lambat (sekitar satu menit) karena model dimuat ulang.