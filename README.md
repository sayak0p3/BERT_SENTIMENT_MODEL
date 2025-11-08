## run this 
pip install torch transformers scikit-learn pandas emoji tqdm


## then 
python bert_sentiment.py

## SAVE THE FILE
from transformers import BertForSequenceClassification
model = BertForSequenceClassification.from_pretrained("bert_sentiment_model")


## Database
https://www.kaggle.com/datasets/kazanova/sentiment140





