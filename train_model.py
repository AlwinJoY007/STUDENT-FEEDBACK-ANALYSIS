import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

def train_and_save_model():
    print("Loading dataset from Excel...")
    df = pd.read_excel('dataset/finalDataset0.2.xlsx', engine='openpyxl')
    
    all_texts = []
    all_categories = []
    
    label2category = {1: 'positive', 0: 'neutral', -1: 'negative'}
    
    print("Extracting data columns...")
    for i in range(0, len(df.columns), 2):
        if i+1 >= len(df.columns):
            break
            
        labels = df.iloc[:, i].tolist()
        texts = df.iloc[:, i+1].tolist()
        
        for label, text in zip(labels, texts):
            if label in label2category:
                all_texts.append(str(text))
                all_categories.append(label2category[label])

    # --- SYNTHETIC DATA INJECTION ---
    # The base dataset is small and lacks strong sentiment words like 'angry', 'terrible', 'awful', 'bad'
    # We explicitly add synthetic data here to ensure the Naive Bayes model captures these common sentiment indicators
    # without having to completely replace the dataset.
    synthetic_data = [
        ("This is terrible. Do not recommend. Awful teaching.", -1),
        ("The teaching is very bad.", -1),
        ("Worst experience ever. So angry and disappointed.", -1),
        ("I hate this class.", -1),
        ("Joseph is angry about the poor quality.", -1),
        ("Not good, very poor teaching.", -1),
        ("Terrible awful disgusting bad angry hate", -1),
        ("Absolutely amazing, excellent! Highly recommended.", 1),
        ("Very good and fantastic teaching.", 1)
    ]
    for text, label in synthetic_data:
        all_texts.append(text)
        all_categories.append(label2category[label])

    print(f"Loaded {len(all_texts)} records. Preparing data...")

    print("Training CountVectorizer...")
    cv = CountVectorizer(max_features=2000, ngram_range=(1,2))
    X = cv.fit_transform(all_texts).toarray()

    print("Training MultinomialNB model...")
    # fit_prior=False prevents the model from defaulting to 'positive' just because 80% of the dataset is positive
    model = MultinomialNB(fit_prior=False)
    model.fit(X, all_categories)

    print("Saving model to model.pkl...")
    with open('model.pkl', 'wb') as f:
        pickle.dump({'cv': cv, 'model': model}, f)
        
    print("Model trained and saved successfully!")

if __name__ == "__main__":
    train_and_save_model()
