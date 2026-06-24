import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Uyarıları azaltmak için

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, TrainingArguments, Trainer
from datasets import Dataset
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# 1. VERİ SETİ
# -----------------------------
try:
    df = pd.read_csv('medical_qa_fine_tune_dataset.csv')
except FileNotFoundError:
    from datasets import load_dataset
    dataset = load_dataset("lavita/medical-eval-sphere")
    split_name = list(dataset.keys())[0]
    df_original = pd.DataFrame(dataset[split_name])
    
    # Fine-tuning formatı
    df_a = df_original[['medical_question', 'response_a']].copy()
    df_a.columns = ['medical_question', 'answer']
    df_b = df_original[['medical_question', 'response_b']].copy()
    df_b.columns = ['medical_question', 'answer']
    df = pd.concat([df_a, df_b], ignore_index=True)
    df.to_csv('medical_qa_fine_tune_dataset.csv', index=False, encoding='utf-8')

print(f"Veri seti boyutu: {df.shape}")

# Dataset formatına dönüştür
dataset = Dataset.from_pandas(df)

# Train-validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

print(f"Train dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")

# -----------------------------
# 2. MODEL & TOKENIZER
# -----------------------------
model_name = "bert-base-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# -----------------------------
# 3. PREPROCESS FUNCTION
# -----------------------------
def preprocess_function(examples):
    questions = examples['medical_question'] if isinstance(examples, dict) else [item['medical_question'] for item in examples]
    answers = examples['answer'] if isinstance(examples, dict) else [item['answer'] for item in examples]
    
    texts = [f"Soru: {q} Cevap: {a}" for q, a in zip(questions, answers)]
    inputs = tokenizer(
        texts,
        max_length=256,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    inputs["start_positions"] = torch.tensor([0] * len(texts))
    inputs["end_positions"] = torch.tensor([len(tokenizer.encode(a)) for a in answers])
    return inputs

# Küçük batch ile test
sample_batch = train_dataset[:2]
_ = preprocess_function(sample_batch)
print("Tokenization testi başarılı!")

# -----------------------------
# 4. DİZİN OLUŞTUR
# -----------------------------


import os

base_dir = r"C:\temp\fine_tuning"
os.makedirs(base_dir, exist_ok=True)

results_dir = os.path.join(base_dir, "results_bert-base-cased")
fine_tuned_dir = os.path.join(base_dir, "fine_tuned_bert-base-cased")
os.makedirs(results_dir, exist_ok=True)
os.makedirs(fine_tuned_dir, exist_ok=True)


# -----------------------------
# 5. TRAINING ARGUMENTS
# -----------------------------
training_args = TrainingArguments(
    output_dir=results_dir,  # checkpoint ve loglar buraya
    logging_dir=results_dir,  # TensorBoard logları aynı dizine
    evaluation_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    logging_steps=50,
    learning_rate=3e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=2,
    weight_decay=0.01,
    remove_unused_columns=False,
)


# -----------------------------
# 6. CUSTOM TRAINER
# -----------------------------
class QATrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            start_positions=inputs.get("start_positions"),
            end_positions=inputs.get("end_positions")
        )
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

trainer = QATrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=lambda data: preprocess_function(data)
)

# -----------------------------
# 7. FINE-TUNING
# -----------------------------
print("Fine-tuning başlıyor...")
trainer.train()
trainer.save_model(fine_tuned_dir)
tokenizer.save_pretrained(fine_tuned_dir)

print("Fine-tuning tamamlandı ve model kaydedildi!")

# -----------------------------
# 8. TEST MODEL
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fine_tuned_tokenizer = AutoTokenizer.from_pretrained(fine_tuned_dir)
fine_tuned_model = AutoModelForQuestionAnswering.from_pretrained(fine_tuned_dir)
fine_tuned_model.to(device)
fine_tuned_model.eval()
print("Fine-tuned model yüklendi ve eval moduna alındı")

def test_model(model, tokenizer, question, context, device):
    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    start_idx = torch.argmax(outputs.start_logits, dim=1).item()
    end_idx = torch.argmax(outputs.end_logits, dim=1).item()
    answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
    return tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()

# Örnek test verisi
test_data = [
    {"question": "What are the symptoms of pneumonia?", "answer": "fever, cough, chest pain, difficulty breathing"},
    {"question": "How to treat hypertension?", "answer": "lifestyle changes, medication, diet control"},
    {"question": "What causes diabetes?", "answer": "insulin resistance, genetic factors, obesity"},
    {"question": "What is the normal blood pressure range?", "answer": "120/80 mmHg"},
    {"question": "How to diagnose COVID-19?", "answer": "PCR test, rapid antigen test, symptoms evaluation"}
]

# Karşılaştırma
for item in test_data:
    question = item["question"]
    context = f"The medical answer is: {item['answer']}"
    pred = test_model(fine_tuned_model, fine_tuned_tokenizer, question, context, device)
    print(f"Soru: {question}")
    print(f"Gerçek Cevap: {item['answer']}")
    print(f"Predicted Cevap: {pred}\n")


