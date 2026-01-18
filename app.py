from flask import Flask
from flask import render_template
from flask import request
import pickle
import pandas as pd
import numpy as np
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import joblib               # saving and loading large python objects
import re       
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer , CountVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import VotingClassifier     #used to improve model performance by combining predictions from multiple individual classifiers
from sklearn.pipeline import Pipeline         # used to chain multiple data processing steps
from sklearn.metrics import accuracy_score, classification_report

app = Flask(__name__)

model = joblib.load(r"D:\Simpthon\web\static\genre_classifier_model.pkl")

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html')

@app.route("/", methods=["GET", "POST"])
def home():
    if(request.method=="POST"):
        lyrics = request.form['lyrics'] #input from textarea

        genre = model.predict([lyrics])[0]

        # genre = "Some Genre" # Placeholder for genre prediction logic
        return render_template("index.html", genre=genre)
    else:
        return render_template("index.html", genre=None)


if __name__ == "__main__":
    app.run(debug=True)