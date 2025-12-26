import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Hugging Face model ID
# Kendi fine-tune modelini HF Hub'a koyunca burayı değiştireceksin
MODEL_ID = os.getenv("MODEL_ID", "dbmdz/bert-base-turkish-cased")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_MAP = {0: "Negatif", 1: "Pozitif"}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=2
).to(DEVICE)

def predict_sentiment(text):
    text = (text or "").strip()
    if not text:
        return "Lütfen bir film yorumu girin."

    inputs = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)
        pred = int(torch.argmax(probs, dim=1))
        confidence = float(probs[0][pred])

    return f"{LABEL_MAP[pred]} (Güven: {confidence:.2f})"

demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        label="Film Yorumu Yazın",
        placeholder="Örn: Harika bir filmdi, çok etkilendim..."
    ),
    outputs=gr.Textbox(label="Duygu Tahmini"),
    title="Türkçe Film Yorumları Duygu Analizi (BERT)"
)

if __name__ == "__main__":
    demo.launch()
