import hashlib
import json
import os
import re
from difflib import SequenceMatcher
import chromadb

from embedding import embedding_engine

BASE_DIR = os.path.dirname(__file__)
VECTORSTORE_PATH = os.path.join(BASE_DIR, "vectorstore", "chroma_db")
KNOWLEDGE_FILE = os.path.join(BASE_DIR, "data", "knowledge.json")
HASH_FILE = os.path.join(BASE_DIR, "vectorstore", "knowledge.hash")
COLLECTION_NAME = "himar_knowledge"
BATAS_JARAK = float(os.getenv("BATAS_JARAK", "0.50"))

def lipat_huruf(s):
    return re.sub(r"(.)\1+", r"\1", s)

def mirip_nama(nama, q, batas=0.85):
    kata = re.findall(r"\w+", q)
    n = len(nama.split())
    nama_rapat = lipat_huruf(nama.replace(" ", ""))               
    for ukuran in {max(1, n - 1), n, n + 1}:
        for i in range(len(kata) - ukuran + 1):
            potongan = lipat_huruf("".join(kata[i:i + ukuran]))   
            if SequenceMatcher(None, nama_rapat, potongan).ratio() >= batas:
                return True
    return False


def hitung_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


class KnowledgeRetriever:
    def __init__(self, persist_directory=VECTORSTORE_PATH):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None
        self.siapkan_index()
        with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            self.dokumen = json.load(f).get("dokumen", [])

    def siapkan_index(self):
        hash_sekarang = hitung_hash(KNOWLEDGE_FILE)
        hash_lama = ""
        if os.path.exists(HASH_FILE):
            hash_lama = open(HASH_FILE).read().strip()

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

        if self.collection.count() == 0 or hash_sekarang != hash_lama:
            print("Membuat index dari knowledge.json ...")
            self.index_knowledge()
            with open(HASH_FILE, "w") as f:
                f.write(hash_sekarang)
        else:
            print("Index sudah ada, jumlah dokumen:", self.collection.count())

    def index_knowledge(self, file_path=KNOWLEDGE_FILE):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dokumen = data.get("dokumen", [])
        if len(dokumen) == 0:
            print("Tidak ada dokumen di knowledge.json")
            return

        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

        ids, teks_list, metadatas = [], [], []
        for doc in dokumen:
            meta = doc.get("metadata", {})
            ids.append(str(doc["id"]))
            teks_list.append("[" + doc.get("judul", "") + "] " + doc.get("teks", ""))
            metadatas.append({
                "id": str(doc["id"]),
                "judul": str(doc.get("judul", "")),
                "jenis": str(doc.get("jenis", "umum")),
                "kategori": str(meta.get("kategori", "")),
                "direkomendasikan": bool(meta.get("direkomendasikan", False)),
            })

        embeddings = embedding_engine.get_embeddings(teks_list)
        self.collection.add(ids=ids, documents=teks_list, embeddings=embeddings, metadatas=metadatas)
        print("Selesai, dokumen terindeks:", len(ids))

    def cari_nama(self, query):
        q = query.lower()
        cocok = []
        for doc in self.dokumen:
            nama = doc.get("judul", "").lower()
            if doc.get("jenis") not in ("produk", "event") or len(nama) < 5:
                continue
            if nama in q:
                cocok.append(doc)
            elif len(nama) >= 6 and mirip_nama(nama, q):  # salah ketik
                cocok.append(doc)
        cocok.sort(key=lambda d: len(d["judul"]), reverse=True)  
        return ["[" + d["judul"] + "] " + d["teks"] for d in cocok[:2]]

    def search(self, query, top_k=3, filter_jenis=None):
        vektor = embedding_engine.get_embedding(query)
        where = {"jenis": filter_jenis} if filter_jenis else None
        hasil = self.collection.query(query_embeddings=[vektor], n_results=top_k, where=where)

        daftar = []
        for teks, meta, jarak in zip(hasil["documents"][0], hasil["metadatas"][0], hasil["distances"][0]):
            daftar.append({"text": teks, "metadata": meta, "distance": jarak})
        return daftar
_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = KnowledgeRetriever()
    return _retriever


def retrieve(query, k=3):

    r = get_retriever()
    hasil = r.cari_nama(query)  
    for h in r.search(query, top_k=k):
        if h["distance"] <= BATAS_JARAK and h["text"] not in hasil:
            hasil.append(h["text"])
    return hasil[:k]

def ada_nama_menu(query):
    return bool(get_retriever().cari_nama(query))



if __name__ == "__main__":
    pertanyaan = [
        "berapa harga cappucino?",
        "apakah ada menu dessert?",
        "dimana alamat himar coffe?",
        "apakah hari minggu caffe buka?",
        "2 kali 2 berapa?",
        "apakah anda bisa membantu saya membuat code coding?"
    ]

    r = get_retriever()

    print(f"Batas jarak retrieval: {BATAS_JARAK}")

    for q in pertanyaan:
        print("\nPertanyaan:", q)

        hasil_search = r.search(q, top_k=2)

        for i, h in enumerate(hasil_search, 1):
            status = (
                "DITERIMA"
                if h["distance"] <= BATAS_JARAK
                else "DITOLAK"
            )

            print(
                f"  #{i} jarak={h['distance']:.2f} "
                f"[{h['metadata']['judul']}] "
                f"-> {status}"
            )

        hasil = retrieve(q, k=2)

        if not hasil:
            print("  Hasil akhir: Tidak ditemukan informasi relevan.")
        else:
            print("  Hasil akhir:")
            for teks in hasil:
                print("   ", teks[:150])
