import pickle

# Load trained model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# User input
email = input("Enter email message: ")

# Convert input to vector
email_vector = vectorizer.transform([email])

# Predict
prediction = model.predict(email_vector)

if prediction[0] == "spam":
    print("🚨 This is a SPAM email")
else:
    print("✅ This is NOT a spam email")
