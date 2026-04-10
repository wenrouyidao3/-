import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import pandas as pd
import torch
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from transformers import BertTokenizer
from transformers import BertForSequenceClassification
from transformers import Trainer
from transformers import TrainingArguments

df = pd.read_csv("data/elevator_faults.csv")

labels = {"机械故障":0,"电气故障":1,"门系统故障":2}
df["label"] = df["label"].map(labels)

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42
) 

tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

train_encodings = tokenizer(train_texts, truncation=True, padding=True)
val_encodings = tokenizer(val_texts, truncation=True, padding=True)

class FaultDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings                                        
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    accuracy = accuracy_score(labels, predictions)
    return {"accuracy": accuracy}

train_dataset = FaultDataset(train_encodings, train_labels)
val_dataset = FaultDataset(val_encodings, val_labels)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-chinese",
    num_labels=3
)
training_args = TrainingArguments(
    output_dir="./results",        
    num_train_epochs=3,            
    per_device_train_batch_size=8,  
    per_device_eval_batch_size=8,    
    logging_dir="./logs",        
    eval_strategy="epoch",  
    save_strategy="epoch",       
    load_best_model_at_end=True,     
    metric_for_best_model="accuracy",
    greater_is_better=True,
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
) 

trainer.train() 

predictions = trainer.predict(val_dataset)

preds = predictions.predictions.argmax(-1)

acc = accuracy_score(val_labels, preds)

print("验证集准确率:", acc)

model.save_pretrained("./elevator_model") 
tokenizer.save_pretrained("./elevator_model")
print("模型已保存至 ./elevator_model")