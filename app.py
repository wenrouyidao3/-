import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  

from flask import Flask, request, jsonify
from transformers import BertTokenizer, BertForSequenceClassification
import torch

app = Flask(__name__)

model_path = "./elevator_model" 
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

id2label = {0: "机械故障", 1: "电气故障", 2: "门系统故障"}

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=1).squeeze()
    pred_id = torch.argmax(probs).item()
    confidence = probs[pred_id].item()
    return id2label[pred_id], confidence

@app.route('/predict', methods=['POST'])
def predict_api():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "请提供 text 字段"}), 400
    text = data['text']
    label, confidence = predict(text)
    return jsonify({
        "text": text,
        "predicted_label": label,
        "confidence": confidence
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)