from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingEngine:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self.model = None  # model baru dimuat saat pertama dipakai, biar import tidak lama

    def _muat_model(self):
        if self.model is None:
            print("Memuat model embedding:", self.model_name)
            self.model = SentenceTransformer(self.model_name, device="cpu")

    def get_embedding(self, text):
        self._muat_model()
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def get_embeddings(self, texts):
        self._muat_model()
        return self.model.encode(texts, convert_to_numpy=True).tolist()


embedding_engine = EmbeddingEngine()

if __name__ == "__main__":
    vektor = embedding_engine.get_embedding("The Lost Sheep termasuk kategori Signature Coffee")
    print("dimensi vektor:", len(vektor))
    print("5 nilai pertama:", vektor[:5])
