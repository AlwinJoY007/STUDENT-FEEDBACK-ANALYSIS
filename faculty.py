import pickle
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
import os

label2category = {1: 'positive' , 0: 'neutral' , -1: 'negative'}
category2label = {cat:label for label , cat in label2category.items()}

# Global variable to hold the loaded model
_model_data = None

def _load_model():
    global _model_data
    if _model_data is None:
        model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
        with open(model_path, 'rb') as f:
            _model_data = pickle.load(f)
    return _model_data

def predict(text_array): 
    model_data = _load_model()
    cv = model_data['cv']
    model = model_data['model']
    
    # Model was trained with string labels ('positive', 'neutral', 'negative')
    preds = model.predict(cv.transform(text_array).toarray())
    
    analysis = {'positive':0 , 'neutral':0 , 'negative':0}
    for label in preds:
        analysis[label] += 1
   
    return analysis['positive'] , analysis['neutral'] , analysis['negative']
