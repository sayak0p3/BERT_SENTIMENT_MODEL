import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd
import re
import emoji
from tqdm import tqdm
import os
import seaborn as sns
import matplotlib.pyplot as plt


# 🔹 STEP 1: Clean Social Media Text

def clean_social_text(text):
    text = text.lower()
    text = re.sub(r'@\w+', '', text)              # remove @mentions
    text = re.sub(r'http\S+', '', text)           # remove URLs
    text = re.sub(r'#', '', text)                 # remove hashtag symbol
    text = emoji.replace_emoji(text, replace='')  # remove emojis
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)    # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# 🔹 STEP 2: Dataset Class

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# 🔹 STEP 3: Training Function

def train_fn(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return total_loss / len(dataloader)


# 🔹 STEP 4: Evaluation Function (Added Confusion Matrix)

def eval_fn(model, dataloader, device):
    model.eval()
    preds, true_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(true_labels, preds)
    f1 = f1_score(true_labels, preds)
    print("\nClassification Report:\n", classification_report(true_labels, preds))

    # ✅ Confusion Matrix Section
    cm = confusion_matrix(true_labels, preds)
    print("\nConfusion Matrix:\n", cm)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    return acc, f1


# 🔹 STEP 5: Main Function

def main():

    # Generate Example Social Media Dataset

    data = {
        'text': [
            "I love this new phone! 🔥🔥 #awesome",
            "Worst service ever 😡 I'm never ordering again!",
            "Just had a great workout 💪 feeling amazing!",
            "This product is terrible, waste of money!",
            "So happy with my new job! 😊 #grateful",
            "I hate how slow this app is 😤",
            "Best concert ever!! 🎶❤️",
            "Feeling sad today... nothing’s going right.",
            "The update made everything worse 😠",
            "Customer support was super helpful 👍",
            "Absolutely loved the movie, so emotional ❤️",
            "Not worth the price at all.",
            "The website keeps crashing again and again 😡",
            "Amazing user experience after the new update!",
            "Disappointed by the battery life 😔",
            "Great camera and smooth performance 🔥",
            "The delivery was super late 😠",
            "Happy to see such improvements in the new version!",
            "This app consumes too much data 😩",
            "Fantastic event! Had the best time ever ❤️"
        ],
        'label': [1,0,1,0,1,0,1,0,0,1,1,0,0,1,0,1,0,1,0,1]
    }

    df = pd.DataFrame(data)
    df['text'] = df['text'].apply(clean_social_text)

    # Split into train & validation
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

-
    # Load BERT Tokenizer and Prepare Datasets

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    train_dataset = SentimentDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer)
    val_dataset = SentimentDataset(val_df['text'].tolist(), val_df['label'].tolist(), tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4)


    # Model, Optimizer, Scheduler

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * 3  # 3 epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)


    # Training and Evaluation

    best_f1 = 0
    for epoch in range(3):
        print(f"\n========== EPOCH {epoch+1}/3 ==========")
        train_loss = train_fn(model, train_loader, optimizer, scheduler, device)
        print(f"Training Loss: {train_loss:.4f}")
        acc, f1 = eval_fn(model, val_loader, device)
        print(f"Validation Accuracy: {acc:.4f} | F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained("bert_sentiment_model")
            print("✅ Model saved (Best F1 Score so far!)")


    # Test Predictions

    test_texts = [
        "I absolutely love this movie!",
        "This is the worst app update ever 😡",
        "Feeling great today! #positivevibes",
        "Not happy with the latest features 😞"
    ]
    cleaned = [clean_social_text(t) for t in test_texts]
    enc = tokenizer(cleaned, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
    outputs = model(**enc)
    preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

    print("\n🔮 Predictions:")
    for txt, p in zip(test_texts, preds):
        sentiment = "Positive" if p == 1 else "Negative"
        print(f"[{sentiment}] {txt}")

if __name__ == "__main__":
    main()

