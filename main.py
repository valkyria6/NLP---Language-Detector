import pandas as pd
import re
import joblib  
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def cleaning(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Zа-яА-Я\s]', ' ', text)
    return ' '.join(text.split())

print("Analyzing data...")
r = pd.read_csv('Language Detection.csv')
r['cleaned']=r['Text'].apply(cleaning)

X = r["Text"]
y = r["Language"]

whole_info, part_info, analyze, answer = train_test_split(r['cleaned'], r['Language'], test_size=0.3, random_state=40)

c = CountVectorizer() 
cw = c.fit_transform(whole_info)
guess = MultinomialNB()
guess.fit(cw, analyze)

cw = c.transform(part_info)
predictions = guess.predict(cw)
acc = accuracy_score(answer, predictions)

print(f"Accuracy: {acc * 100:.2f}%")

joblib.dump(guess, "trained_model.joblib")
joblib.dump(c, "vectorizer.joblib")
