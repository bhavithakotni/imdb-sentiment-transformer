from flask import Flask, request, jsonify, render_template
from src.imdb.pipeline.predict import PredictionPipeline

app = Flask(__name__)
pipeline = PredictionPipeline()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form.get('review')
    result = pipeline.predict(review)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=False)