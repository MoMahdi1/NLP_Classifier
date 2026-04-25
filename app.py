from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import re
import pickle
import os
from threading import Lock
from fastapi.middleware.cors import CORSMiddleware  
from fastapi.responses import HTMLResponse 


app = FastAPI(title="Unified Text Classifier API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# =========================
# Language Detection
# =========================

def detect_language(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Empty text")

    letters = re.findall(r'[A-Za-z\u0600-\u06FF\u0750-\u077F]', text)
    if not letters:
        return 'english'

    arabic_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F]', text)
    ratio = len(arabic_chars) / len(letters)

    if len(arabic_chars) >= 3 and ratio > 0.35:
        return 'arabic'
    return 'english'



LABEL_MAP = {
    'arabic': {
        0: 'سلبي',
        1: 'إيجابي',
        2: 'محايد',
    },
    'english': {
        0: 'Negative',
        1: 'Positive',
        2: 'Neutral',
    }
}



MODEL_PATHS = {
    'arabic': {
        'model':  'models_ara/model_svc.pkl',
        'tfidf':  'models_ara/tfidf.pkl',
        'labels': 'models_ara/label_encoder.pkl',
    },
    'english': {
        'model':  'models_eng/model_st.pkl',
        'tfidf':  'models_eng/tfidf.pkl',
        'labels': 'models_eng/label_encoder.pkl',
    }
}

class ModelStore:
    def __init__(self):
        self._models = {}
        self._lock = Lock()

    def load(self, lang: str):
        with self._lock:
            if lang in self._models:
                return self._models[lang]

            paths = MODEL_PATHS[lang]

            for key, path in paths.items():
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Missing file: {path}")

            with open(paths['model'], 'rb') as f:
                model = pickle.load(f)
            with open(paths['tfidf'], 'rb') as f:
                tfidf = pickle.load(f)
            with open(paths['labels'], 'rb') as f:
                labels = pickle.load(f)

            self._models[lang] = {
                'model': model,
                'tfidf': tfidf,
                'labels': labels
            }

            return self._models[lang]

store = ModelStore()



class TextRequest(BaseModel):
    text: str



@app.post("/predict")
def predict(req: TextRequest):
    try:
        text = req.text
        lang = detect_language(text)

        bundle = store.load(lang)
        model  = bundle['model']
        tfidf  = bundle['tfidf']
        labels = bundle['labels']

        vec      = tfidf.transform([text])
        pred_idx = int(model.predict(vec)[0])

        if hasattr(labels, "inverse_transform"):
            label = str(labels.inverse_transform([pred_idx])[0])
        elif isinstance(labels, (list, tuple)):
            label = str(labels[pred_idx])
        else:
            label = str(pred_idx)

        
        label_name = LABEL_MAP[lang].get(pred_idx, label)

        confidence = None
        if hasattr(model, "predict_proba"):
            proba      = model.predict_proba(vec)[0]
            

        return {
            "text":      text,          
            "language":   lang,
            "label_id":    pred_idx,   
            "label":      label_name,
            
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.get("/", response_class=HTMLResponse)
def ui():
    return open("index.html", encoding="utf-8").read()

