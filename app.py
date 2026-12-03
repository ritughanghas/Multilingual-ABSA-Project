import gradio as gr
import torch
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "Ritu4u/Multilingual-ABSA-XLMR"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

id_to_label = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
    3: "Mixed"
}

aspects = {
    "battery": r"battery|बैटरी|charging",
    "camera": r"camera|कैमरा|फोटो|तस्वीर",
    "display": r"display|screen|डिस्प्ले|स्क्रीन|brightness",
    "sound": r"sound|audio|speaker|volume|आवाज़|आवाज",
    "software": r"software|app|सॉफ्टवेयर",
    "design": r"design|डिजाइन|डिज़ाइन",
    "price": r"price|cost|कीमत|महंगा|महंगी",
    "performance": r"performance|speed|lag|slow"
}

def predict(review):
    results = []

    for aspect, pattern in aspects.items():
        if not re.search(pattern, review, re.IGNORECASE):
            continue

        clauses = re.split(
            r"\bbut\b|\bhowever\b|\balthough\b|लेकिन|पर|मगर",
            review,
            flags=re.IGNORECASE
        )

        contexts = [
            c.strip() for c in clauses
            if re.search(pattern, c, re.IGNORECASE)
        ]

        if not contexts:
            continue

        context = " ".join(contexts)

        inputs = tokenizer(
            f"Aspect: {aspect} Context: {context}",
            return_tensors="pt",
            truncation=True,
            max_length=256
        )

        with torch.no_grad():
            output = model(**inputs)

        probabilities = torch.softmax(output.logits, dim=1)[0]
        sentiment = id_to_label[int(torch.argmax(probabilities))]
        confidence = float(torch.max(probabilities))

        results.append([
            aspect,
            context,
            sentiment,
            round(confidence, 4)
        ])

    return results if results else [["No aspect found", review, "Unknown", 0]]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, label="Enter Product Review"),
    outputs=gr.Dataframe(
        headers=["Aspect", "Context", "Sentiment", "Confidence"],
        label="ABSA Results"
    ),
    title="Multilingual Aspect-Based Sentiment Analysis",
    description="XLM-RoBERTa based ABSA for product reviews"
)

demo.launch(server_name="0.0.0.0", server_port=7860)
