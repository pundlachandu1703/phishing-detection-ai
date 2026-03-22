from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("phishing_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    if request.method == "POST":
        email_text = request.form["email"]

        data = vectorizer.transform([email_text])
        result = model.predict(data)

        if result[0] == 1:
            prediction = "⚠️ Phishing Email Detected"
        else:
            prediction = "✅ Legitimate Email"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
