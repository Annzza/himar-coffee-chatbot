# Himar Coffee Chatbot — Gen AI

Chatbot untuk website Himar Coffee (Garut) yang menjawab pertanyaan pelanggan dengan model klasifikasi intent buatan sendiri, basis pengetahuan (RAG), dan fitur generatif lewat API LLM.

> Dokumen ini adalah README bagian Gen AI yang sudah diselaraskan dengan implementasi di repo (`ai-service/`) dan deployment Space Hugging Face.

## MAIN QUEST

## 1. Permasalahan yang Diselesaikan

**Masalah.** Pelanggan terus menanyakan hal yang sama (menu, harga, jam buka, lokasi, cara pesan, event, promo), dan sesekali menyampaikan keluhan. Staf harus membalas satu per satu saat sedang melayani pesanan, balasan bisa lambat dan berbeda-beda, dan keluhan tercampur dengan pertanyaan biasa.

**Pengguna sasaran.**
1. Pelanggan dan calon pelanggan Himar Coffee, terutama anak muda dan mahasiswa di Garut yang terbiasa bertanya lewat chat.
2. Pengelola dan staf kedai, yang membaca riwayat chat di halaman admin dan perlu tahu mana pesan yang berupa keluhan.

**Cara ditangani sebelum ada solusi.** Pertanyaan masuk lewat chat atau media sosial kedai dan dijawab manual oleh admin atau staf. Info menu dan harga dibaca dari daftar menu, dan keluhan disampaikan langsung ke staf.

**Solusi.** Model klasifikasi intent (TF-IDF + LinearSVC, 12 intent) membaca maksud pesan. Info tetap (jam buka, lokasi, cara pesan, event, promo) dijawab dari FAQ. Info menu dan harga dicari dari basis pengetahuan (RAG) lalu dirangkai jawabannya oleh LLM. Pesan di luar konteks ditolak dengan sopan, dan intent `keluhan` ikut tersimpan di riwayat chat admin serta menampilkan tombol "Hubungi pemilik" (WhatsApp).

### Model AI

Model AI utama adalah **klasifikasi intent** buatan sendiri. Model ini dilatih dari dataset intent milik tim Data Science (986 kalimat, 12 intent) di Google Colab, dengan kode pelatihan pada `ai-service/training/train_intent.ipynb`. Model memakai pendekatan TF-IDF + LinearSVC (dibungkus `CalibratedClassifierCV` agar memiliki nilai probabilitas) dan disimpan di `ai-service/models/tfidf_svm.pkl`.

Dataset (`ai-service/training/intent_dataset.csv`) memiliki dua kolom, yaitu `text` (kalimat pengguna) dan `intent` (label). Intent yang dikenali chatbot:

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

Preprocessing dilakukan oleh fungsi `clean_text` di `ai-service/src/preprocessing.py`. Fungsi yang sama dipakai persis saat pelatihan (`training/train_intent.ipynb`) dan saat chatbot berjalan (`src/intent.py`), sehingga kalimat pengguna diproses sama seperti data latih.

1. **Pembersihan data.** Baris kosong dan kalimat duplikat dihapus saat dataset dibaca.
2. **Huruf kecil dan pembersihan karakter.** Seluruh teks diubah menjadi huruf kecil, lalu tanda baca dan karakter khusus/emoji dibuang.
   Contoh: "Halo, admin" menjadi "halo admin".
3. **Perapian spasi dan normalisasi kata slang.** Spasi berlebih dirapikan dan kata slang diseragamkan memakai kamus `SLANG_DICTIONARY` (misalnya `gmn` → `bagaimana`, `brp` → `berapa`, `gak` → `tidak`, `hrg` → `harga`).
4. **Ekstraksi fitur dengan TF-IDF.** Teks bersih diubah menjadi vektor TF-IDF sebagai masukan model.
5. **Pembagian data 80/20 (stratified).** Data dibagi menjadi 788 data latih dan 198 data uji, dengan proporsi tiap intent dijaga sama.

### Penanganan Ketidakseimbangan Kelas

Jumlah kalimat antarintent tidak seimbang. Rasio kelas terbanyak (`fallback`, 191) terhadap kelas tersedikit (`tanya_lokasi`, 53) adalah 3,60. Hal ini ditangani dengan `class_weight="balanced"`, sehingga kelas yang lebih sedikit diberi bobot lebih besar saat pelatihan.

### Prompt Terstruktur (Template + Few-Shot)

Prompt untuk fitur generatif disusun di `ai-service/src/llm.py` melalui fungsi `build_messages(question, context, intent)` dan terdiri dari tiga bagian:

1. **System prompt (`SYSTEM_PROMPT`).** Menetapkan peran sebagai barista Himar Coffee Garut yang ramah dan menyapa pelanggan dengan "kak", dengan aturan:
   - jawab **hanya** berdasarkan bagian `KONTEKS` yang diberikan, jangan mengarang menu, harga, jadwal, atau angka;
   - jika konteks tidak memuat jawabannya, katakan dengan sopan bahwa informasinya belum tersedia dan sarankan menghubungi kedai;
   - pertanyaan di luar Himar Coffee (politik, coding, matematika, cuaca, dll.) ditolak dengan sopan dan ditawari bantuan seputar menu, event, atau pemesanan Himar;
   - jawaban ringkas, maksimal 4 kalimat, tanpa markdown berlebihan;
   - akhiri dengan satu kalimat penutup sesuai `PETUNJUK PENUTUP` yang ditulis dengan kalimat sendiri, tanpa basa-basi seperti "Selamat menikmati" atau "Semoga membantu".
2. **Format pesan pengguna.**

   ```
   KONTEKS:
   <dokumen hasil retrieval RAG>

   PETUNJUK PENUTUP: <penutup sesuai intent>

   Pertanyaan: <pertanyaan pengguna>
   ```

3. **Few-shot (3 contoh).** Setiap contoh berisi pasangan pesan pengguna dan jawaban asisten untuk: (a) menanyakan harga menu, (b) menanyakan menu favorit/bestseller, dan (c) menanyakan event. Contoh-contoh ini menjaga jawaban tetap ringkas, menyebut harga/fakta dari konteks, dan mengarahkan ke halaman/tombol yang benar.

**Penutup per intent (`PENUTUP`).** Kalimat penutup disesuaikan dengan intent agar tombol yang disebut sama dengan tombol yang ditambahkan backend (`backend/src/controllers/chatController.js`):
- `tanya_menu`, `tanya_harga`, `tanya_menu_favorit` → mengarahkan ke halaman Menu dengan tombol "Lihat menu";
- `tanya_event` → mengarahkan ke halaman Event dengan tombol "Lihat jadwal event";
- intent lain → arahan umum ke halaman Menu website tanpa menyebut tombol.

**Parameter generasi.** `temperature=0.3`, `max_tokens=500` untuk Groq (`openai/gpt-oss-120b`), dan `max_output_tokens=800` untuk Gemini (`gemini-flash-latest`).

---

## 2. Fitur Generatif (API Proprietary)

Untuk pertanyaan menu dan harga, dokumen hasil pencarian (ChromaDB + embedding) dikirim ke **Groq API (`openai/gpt-oss-120b`)** untuk dirangkai menjadi jawaban singkat. **Gemini API** menjadi cadangan jika Groq gagal (`GEMINI_API_KEY` diisi; penyedia dapat diatur lewat `LLM_PROVIDER`). LLM hanya merangkai jawaban dari dokumen yang diberikan, sedangkan penentuan maksud pesan tetap dilakukan model buatan sendiri.

**Alur RAG.** Dokumen pengetahuan dibangun dari katalog live backend (`ai-service/src/catalog.py`, `ai-service/src/knowledge.py`): produk/menu, kategori, grup menu (minuman kopi, non-kopi, makanan dan camilan), bestseller, event, ditambah info statis kedai. Dokumen diindeks ke ChromaDB (`ai-service/vectorstore/chroma_db`, koleksi `himar_knowledge`, cosine) memakai model embedding `paraphrase-multilingual-MiniLM-L12-v2`. Saat pertanyaan masuk, `ai-service/src/rag.py` mengambil maksimal 3 dokumen relevan (jarak cosine ≤ `BATAS_JARAK`, default 0,60) sesuai intent: dokumen event untuk `tanya_event`, bestseller di depan untuk `tanya_menu_favorit`, dokumen grup/kategori bila pertanyaan menyebut kelompok menu, dan dokumen menu yang disebut persis namanya selalu diprioritaskan. Jika tidak ada dokumen yang lolos batas, pertanyaan ditolak dan LLM tidak dipanggil.

### Data dan dataset

| Item | Dipakai untuk | Sumber |
|---|---|---|
| Dataset Himar Coffee (file Excel dari tim Data Science: menu, harga, deskripsi produk, dan data pendukung lain) | Dasar basis pengetahuan menu dan harga untuk RAG (dokumen produk, kategori, grup menu, bestseller, event, dan info kedai yang dibangun lewat `ai-service/src/knowledge.py`; saat ini ±90 dokumen) | Tim Data Science. Sebagian sheet (transaksi, pesanan, stok, event) berlabel simulasi |
| Dataset intent (`ai-service/training/intent_dataset.csv`, 986 kalimat, 12 intent) | Melatih dan menguji model klasifikasi intent | Tim Data Science |
| FAQ dan balasan tetap (`ai-service/data/faq.json`) | Jawaban jam buka, lokasi, cara pesan, pembayaran, event, promo | Informasi dari pemilik Himar Coffee |
| Kamus slang dan aturan pembersihan teks (`ai-service/src/preprocessing.py`) | Preprocessing sebelum model | Ditulis oleh tim AI Engineer |

### Library

| Library | Dipakai untuk | Sumber |
|---|---|---|
| scikit-learn (1.6.1) | TF-IDF, LinearSVC, Logistic Regression, GridSearchCV, evaluasi | https://scikit-learn.org |
| pandas, numpy, joblib | Mengolah data dan menyimpan model | https://pandas.pydata.org, https://numpy.org, https://joblib.readthedocs.io |
| matplotlib, seaborn | Grafik distribusi data dan confusion matrix di notebook | https://matplotlib.org, https://seaborn.pydata.org |
| sentence-transformers (6.3.0) | Mengubah teks menjadi vektor untuk pencarian dokumen (RAG) | https://www.sbert.net |
| ChromaDB (1.5.9) | Menyimpan dan mencari vektor dokumen | https://www.trychroma.com |
| FastAPI, Uvicorn, Pydantic | REST API dan dokumentasi Swagger | https://fastapi.tiangolo.com, https://www.uvicorn.org, https://docs.pydantic.dev |
| httpx | Mengambil katalog menu, bestseller, dan event dari backend | https://www.python-httpx.org |
| python-dotenv | Membaca kunci API dari file `.env` | https://github.com/theskumar/python-dotenv |
| groq (SDK Python) | Memanggil API Groq | https://console.groq.com/docs |
| google-genai | Memanggil API Gemini | https://ai.google.dev |
| PyTorch (2.15.0, CPU) | Menjalankan model embedding | https://pytorch.org |
| pytest | Pengujian otomatis layanan AI | https://docs.pytest.org |

### Model dan layanan pihak ketiga

| Item | Dipakai untuk | Sumber |
|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | Model embedding untuk pencarian dokumen (RAG), bukan model utama | https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| Groq API (model `openai/gpt-oss-120b`) | Fitur generatif: merangkai jawaban menu dan harga dari dokumen hasil pencarian | https://console.groq.com |
| Gemini API (`gemini-flash-latest`) | Cadangan fitur generatif jika Groq gagal | https://ai.google.dev |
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
4. **Menghasilkan confidence yang dipakai chatbot.** LinearSVC dibungkus `CalibratedClassifierCV` sehingga punya nilai probabilitas. Nilai ini dipakai sebagai batas confidence: 0,40 pada deployment Space HF (sesuai tabel hasil uji di dokumen ini); varian layanan internal `ai-service/src/intent.py` memakai `CONFIDENCE_THRESHOLD = 0.50`. Pesan dengan confidence di bawah batas tidak ditebak, tetapi dijawab fallback/minta diperjelas.
5. **Ringan dan cepat.** Model berupa satu berkas kecil, prediksi hampir instan di CPU, dan tidak butuh GPU, sehingga cocok untuk disajikan lewat REST API.

---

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

---

## 5. Penanganan Input Tidak Valid dan Kegagalan Layanan AI

| Kondisi | Perilaku |
|---|---|
| Pesan kosong, bukan string, atau lebih dari 500 karakter | Ditolak validasi skema: AI service mengembalikan HTTP 422 (`{"error": {...}}`); backend memvalidasi lebih dulu dengan Joi dan mengembalikan HTTP 400 `VALIDATION_ERROR` dengan pesan yang jelas |
| `session_id` tidak valid (bukan 8–64 karakter alfanumerik/`_`/`-`) | Backend menolak dengan HTTP 400 `VALIDATION_ERROR` sebelum memanggil AI service |
| Pesan hanya berisi emoji/tanda baca (setelah preprocessing bersih teksnya kosong) | Dibalas sopan sebagai `di_luar_konteks`/fallback, bukan error 500 |
| Kunci Groq kena batas kuota (HTTP 429) | AI service mencoba kunci Groq berikutnya pada `GROQ_API_KEYS` secara otomatis (`src/llm.py`); kunci terakhir yang berhasil dicoba lebih dulu |
| Groq gagal/timeout dan kunci Gemini tersedia | AI service mencoba Gemini sebagai penyedia cadangan dalam satu anggaran waktu (`LLM_TIMEOUT_S`, default 12 detik) |
| Semua penyedia LLM gagal, timeout, atau mengembalikan jawaban kosong | HTTP 200; balasan disusun dari dokumen hasil retrieval dengan pembuka *"Maaf kak, asisten AI sedang sibuk, jadi ini info yang kutemukan:"* (`fallback_from_context`) + arahan halaman sesuai intent |
| Tidak ada dokumen RAG yang lolos `BATAS_JARAK` | Pertanyaan ditolak dengan balasan sopan; LLM tidak dipanggil |
| Backend mati saat startup/reindex layanan internal | AI service tetap berjalan; index lama dipertahankan (atau dokumen statis kedai bila index kosong); startup mencoba ulang 3 kali (jeda 2, 5, 10 detik) |
| AI service mati, timeout, atau balasan tidak sesuai kontrak (batas waktu backend `AI_TIMEOUT_MS`, default 20 detik) | Backend mengembalikan HTTP 503 `AI_UNAVAILABLE` dengan pesan *"Asisten sedang tidak tersedia. Silakan coba lagi sebentar lagi atau pesan langsung via WhatsApp."* |
| Terlalu banyak permintaan dari satu klien | Backend mengembalikan HTTP 429 `RATE_LIMITED` (pembatasan permintaan) atau `AI_RATE_LIMITED` (AI service membalas 429) dengan pesan *"Asisten sedang ramai. Coba lagi dalam beberapa saat."* |
| Gagal menyimpan `chat_logs` | Bersifat best effort; balasan chatbot tetap dikirim ke pengguna |

`GET /health` tidak memuat model, jadi aman untuk health check platform.

---

## 6. Kontrak API dan Dokumentasi

Kontrak API disepakati bersama tim Full-stack. Backend memanggil layanan AI secara server-ke-server (browser tidak memanggil langsung).

### A. Space Hugging Face (mode `simple`, dipakai backend produksi)

Backend produksi memakai `AI_SERVICE_MODE=simple` (lihat `render.yaml`) sehingga memanggil `POST {AI_SERVICE_URL}/chat` dengan body `{ "text": ... }` tanpa kunci internal.

| Endpoint | Request | Response sukses |
|---|---|---|
| `GET /health` | - | `200` status sehat |
| `POST /predict-intent` | `{"text": string 1–500}` | `200 {"intent": string, "confidence": number}` |
| `POST /chat` | `{"text": string 1–500}` | `200 {"intent": string, "confidence": number, "reply": string, "routing": string}` |
| `GET /docs` | - | Swagger UI / OpenAPI 3.1 |

Contoh request: `{"text": "Harga Spanish Latte berapa?"}`. Nilai `routing` adalah jalur penanganan, misalnya `rag_groq` atau `minta_perjelas`. Jika body tidak sesuai skema, layanan mengembalikan HTTP 422 dengan format `{"error": {...}}`.

### B. Layanan internal repo `ai-service/` (mode `AI_SERVICE_MODE=internal`)

Endpoint `/api/v1/chat` dan `/api/v1/reindex` wajib membawa header `X-Internal-Key` yang sama dengan `INTERNAL_API_KEY` di backend. Tanpa kunci yang benar (atau bila kunci server kosong), permintaan ditolak 401.

| Endpoint | Request | Response sukses |
|---|---|---|
| `GET /health` | - | `200 {"status": "ok"}` |
| `POST /api/v1/chat` | header `X-Internal-Key`; `{"session_id": string 8–64, "message": string 1–500}` | `200 {"intent": string, "confidence": float, "reply": string}` |
| `POST /api/v1/reindex` | header `X-Internal-Key`; body kosong | `202 {"message": "Reindexing triggered"}` |

Kode error layanan internal (format FastAPI `{"detail": ...}`):

| Status | Kode | Kapan |
|---|---|---|
| 401 | `UNAUTHORIZED` | Header `X-Internal-Key` tidak ada atau salah |
| 422 | - | Body tidak sesuai skema (panjang `session_id`/`message`) |
| 500 | `INTERNAL_ERROR` | Error tak terduga di pipeline |

Nilai `intent`: `sapaan`, `pamitan`, `tanya_menu`, `tanya_menu_favorit`, `tanya_harga`, `tanya_event`, `tanya_jam_buka`, `tanya_lokasi`, `tanya_pemesanan`, `tanya_promo`, `keluhan`, `di_luar_konteks`. `reply` selalu terisi; kegagalan LLM tidak pernah menjadi error.

### C. Kontrak backend → frontend

Frontend memanggil backend `POST /api/v1/chat` dengan body `{"session_id": string, "message": string}`. Response sukses berformat `{"success": true, "data": {"reply", "intent", "confidence", "actions"}}`, dengan `actions` (tombol) ditentukan dari intent: menu/harga/favorit → "Lihat menu", event → "Lihat jadwal event", lokasi/jam → "Lihat lokasi & jam", pemesanan → checkout + WhatsApp, promo → WhatsApp, keluhan → "Hubungi pemilik" (WhatsApp).

Format error: `{"success": false, "error": {"code", "message"}}`.

| Status | Kode | Kapan |
|---|---|---|
| 400 | `VALIDATION_ERROR` | Input chat tidak valid (divalidasi Joi sebelum memanggil AI service) |
| 429 | `RATE_LIMITED` / `AI_RATE_LIMITED` | Terlalu banyak permintaan dari klien / AI service membalas 429 |
| 503 | `AI_UNAVAILABLE` | AI service mati, timeout, atau balasan tidak sesuai kontrak |

---

## Keterbatasan Sistem

- Satu pesan dipetakan ke satu intent, jadi pesan dengan dua pertanyaan sekaligus hanya terjawab sebagian.
- Accuracy model intent pada data uji 0,86, sehingga sebagian pesan yang maknanya berdekatan (misalnya menu favorit dan menu biasa) masih bisa tertukar.
- Chatbot hanya menjawab dari data yang ada. Info yang tidak ada di data (misalnya alergen, halal, atau fasilitas) dijawab belum tersedia dan pelanggan diarahkan ke staf.
- Jika menu atau harga berubah, indeks RAG harus dibangun ulang (`POST /api/v1/reindex` pada layanan internal; pada deployment Space HF dengan data statis perlu deploy ulang).
- Jawaban menu dan harga bergantung pada API Groq (cadangan Gemini), jadi butuh internet dan kuota API. Jika semua penyedia gagal, chatbot memakai jawaban dari dokumen retrieval.
- Intent `keluhan` hanya ditandai dan dibalas permintaan maaf; backend mencatat percakapan ke `chat_logs` (bisa difilter intent `keluhan` di halaman admin) dan menampilkan tombol "Hubungi pemilik" (WhatsApp). Penanganan lanjutan dilakukan staf.
- Terdapat dua varian layanan dengan ambang confidence berbeda: Space HF memakai 0,40, sedangkan `ai-service/src/intent.py` di repo memakai 0,50. Angka evaluasi pada dokumen ini mengacu pada deployment Space HF; samakan ambang bila ingin perilaku identik.

## Deploy

API chatbot di-deploy di Hugging Face Spaces dan dapat diakses online oleh back-end aplikasi (mode `simple` pada backend produksi).

| Item | Alamat |
|---|---|
| Alamat dasar | `https://ainun098-himar-coffee-chatbot.hf.space` |
| Dokumentasi Swagger | `https://ainun098-himar-coffee-chatbot.hf.space/docs` |
| Endpoint chat | `POST https://ainun098-himar-coffee-chatbot.hf.space/chat` |
| Health check | `GET https://ainun098-himar-coffee-chatbot.hf.space/health` |
| Prediksi intent | `POST https://ainun098-himar-coffee-chatbot.hf.space/predict-intent` |

Konfigurasi: kunci API (`GROQ_API_KEY`/`GROQ_API_KEYS` dan `GEMINI_API_KEY` bila dipakai) disimpan sebagai Secret di pengaturan Space, tidak ada di repositori. Aplikasi dijalankan lewat `app.py`, yang memasang API FastAPI pada Space bertipe Gradio.

Varian layanan yang sama tersedia di repo ini pada folder `ai-service/` (FastAPI `src/main.py`, dijalankan lewat `uvicorn src.main:app` atau `ai-service/Dockerfile`), dengan endpoint internal `/api/v1/chat` dan header `X-Internal-Key`.

### Variabel lingkungan utama

| Variabel | Default | Keterangan |
|---|---|---|
| `GROQ_API_KEY` | kosong | Kunci Groq (LLM utama); bila tidak ada kunci sama sekali, jawaban memakai fallback dokumen |
| `GROQ_API_KEYS` | kosong | Opsional: beberapa kunci Groq dipisah koma/spasi; pindah kunci otomatis saat kena batas 429 |
| `GEMINI_API_KEY` | kosong | Opsional: kunci Gemini API untuk cadangan/pengganti penyedia |
| `LLM_PROVIDER` | kosong (otomatis) | `gemini`, `groq`, atau kosong (Gemini bila kuncinya ada, selain itu Groq) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model Groq |
| `GEMINI_MODEL` | `gemini-flash-latest` | Model Gemini |
| `LLM_TIMEOUT_S` | `12` | Batas waktu panggilan LLM (detik) |
| `BATAS_JARAK` | `0.60` | Jarak cosine maksimum agar dokumen RAG dipakai |
| `INTERNAL_API_KEY` | wajib (layanan internal) | Kunci header `X-Internal-Key` untuk `/api/v1/chat` dan `/api/v1/reindex` |
| `BACKEND_URL` | `http://localhost:4000` | Sumber data katalog untuk membangun index RAG |

Catatan: Space gratis bisa tertidur kalau lama tidak dipakai, sehingga permintaan pertama sesudahnya bisa lambat (sekitar satu menit) karena model dimuat ulang.

Pengujian otomatis layanan AI: `cd ai-service && .venv/bin/pytest -q` (status saat ini: 131 passed).

---

## Lampiran: Pemetaan Checklist Gen AI

| Bagian | Status | Bukti di dokumen |
|---|---|---|
| **Main Quest** — Menjelaskan permasalahan yang diselesaikan | Terpenuhi | MAIN QUEST 1 |
| **Main Quest** — Model AI sesuai data tim Data Science | Terpenuhi | Model AI |
| **Main Quest** — Menerapkan tahapan preprocessing | Terpenuhi | Tahapan Preprocessing |
| **Main Quest** — Mencantumkan sumber setiap item di README | Terpenuhi | Data dan dataset, Library, Model dan layanan pihak ketiga |
| **Main Quest** — Fitur generatif dengan API proprietary | Terpenuhi | Fitur Generatif (Groq, cadangan Gemini) |
| **Main Quest** — Perbandingan ≥2 model/konfigurasi + alasan | Terpenuhi | Perbandingan Model |
| **Main Quest** — REST API FastAPI untuk serving model, online | Terpenuhi | Kontrak API dan Dokumentasi, Deploy |
| **Side Quest** — Keseimbangan data antar-kelas dan penanganannya | Terpenuhi | SIDE QUEST 1 |
| **Side Quest** — Peningkatan kinerja model (tuning + augmentasi) | Terpenuhi | SIDE QUEST 2 |
| **Side Quest** — Uji data uji tersisih + metrik + hasil di README | Terpenuhi | SIDE QUEST 3 |
| **Side Quest** — Model tambahan (mis. klasifikasi sentimen ≥2 kelas) | Belum (opsional) | - |
| **Side Quest** — Sistem RAG (generation + embedding + vector DB) | Terpenuhi | Fitur Generatif (Groq + MiniLM + ChromaDB) |
| **Side Quest** — Model intent ≥4 intent untuk routing | Terpenuhi | Model AI, Fitur Generatif, Kontrak API (12 intent; keluhan tercatat dan tombol Hubungi pemilik) |
| **Side Quest** — Prompt terstruktur (template, few-shot) | Terpenuhi | Prompt Terstruktur |
| **Side Quest** — Penolakan luar konteks + uji ≥10 pertanyaan | Terpenuhi | SIDE QUEST 4 |
| **Side Quest** — Kontrak API dengan Full-stack (endpoint, request/response, error) | Terpenuhi | SIDE QUEST 6 |
| **Side Quest** — Penanganan input tidak valid & kegagalan layanan AI | Terpenuhi | SIDE QUEST 5 |
| **Side Quest** — Integrasi ke kanal UMKM (Telegram/WhatsApp) | Belum (opsional) | Baru tombol WhatsApp dari website |
| **Side Quest** — Dokumentasi API yang bisa dicoba langsung (Swagger/OpenAPI) | Terpenuhi | Deploy (`/docs`) |
| **Bonus** — SLM/LLM open-source di-host lokal | Belum (opsional) | - |
