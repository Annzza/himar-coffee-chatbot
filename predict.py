import os
import joblib
import numpy as np
from preprocessing import clean_text

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "intent_model", "saved_models", "tfidf_svm.pkl"
)

# Nilai threshold confidence
CONFIDENCE_THRESHOLD = 0.50

class IntentPredictor:
    def __init__(self, model_path: str = MODEL_PATH, threshold: float = CONFIDENCE_THRESHOLD):
        self.model_path = model_path
        self.threshold = threshold
        self.model = self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file tidak ditemukan di: {self.model_path}. "
            )
        return joblib.load(self.model_path)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        
        # Jika teks kosong setelah dibersihkan
        if not cleaned:
            return {
                "text": text,
                "clean_text": cleaned,
                "intent": "fallback",
                "raw_intent": "fallback",
                "confidence": 0.0,
                "is_fallback": True
            }
        
        probs = self.model.predict_proba([cleaned])[0]
        best_idx = np.argmax(probs)
        best_intent = self.model.classes_[best_idx]
        best_confidence = float(probs[best_idx])

        # Aturan threshold
        is_fallback = best_confidence < self.threshold
        final_intent = best_intent if not is_fallback else "fallback"

        return {
            "text": text,
            "clean_text": cleaned,
            "intent": final_intent,
            "raw_intent": best_intent,
            "confidence": round(best_confidence, 4),
            "is_fallback": is_fallback
        }

# Instance global 
predictor = IntentPredictor()

if __name__ == "__main__":
    # Pengujian mandiri
    print(f"=== UJI COBA INTENT PREDICTOR (Threshold: {CONFIDENCE_THRESHOLD}) ===")
    test_queries = [
        "Halo selamat siang min",
        "ada menu apa aja kak?",
        "menu andalan atau best seller di himar coffee apa ya?",
        "kopi susu harganya berapa ya min",
        "hari minggu kafenya buka jam berapa",
        "alamat lengkap himar coffee garut di mana",
        "bisa pesan lewat website gak?",
        "pelayanannya lambat banget nih mengecewakan",
        "siapa presiden pertama indonesia",
        "apakah ada live music malam minggu nanti"
    ]

    for q in test_queries:
        res = predictor.predict(q)
        status = "⚠️ ROUTE KE RAG/FALLBACK" if res["is_fallback"] else "✅ TEPAT"
        print(f"\nInput     : '{res['text']}'")
        print(f"Prediksi  : {res['intent']} (Keyakinan: {res['confidence']:.2%}) -> {status}")