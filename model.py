from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Text to number converter
vectorizer = CountVectorizer()

# ML model
model = MultinomialNB()
