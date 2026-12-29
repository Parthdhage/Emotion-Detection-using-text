from pathlib import Path
import pickle
from flask import Flask, render_template, request, jsonify
from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
def load_artifact(name):
    with (ROOT / name).open('rb') as source: return pickle.load(source)

def create_app():
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
    model = load_artifact('emotion_model.pkl')
    vectorizer = load_artifact('vectorizer.pkl')
    encoder = load_artifact('label_encoder.pkl')

    def classify(raw_text):
        if not isinstance(raw_text, str) or len(raw_text) > 2000:
            raise ValueError('Enter a sentence of 1–2,000 characters containing words.')
        text = clean_text(raw_text)
        if not text:
            raise ValueError('Enter a sentence containing words.')
        vector = vectorizer.transform([text])
        if vector.nnz == 0:
            raise LookupError('No words matched the training vocabulary. Try an English sentence.')
        label = str(encoder.inverse_transform([model.predict(vector)[0]])[0])
        scores = model.predict_proba(vector)[0]
        labels = encoder.inverse_transform(model.classes_.astype(int))
        return {'label': label, 'scores': {str(name): float(score) for name, score in zip(labels, scores)}, 'matched_features': int(vector.nnz)}

    @app.post('/predict')
    def predict():
        data = request.get_json(silent=True)
        try:
            result = classify(data.get('text') if isinstance(data, dict) else None)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except LookupError as error:
            return jsonify(error=str(error)), 422
        return jsonify(**result, note='Dataset-based classification, not a psychological assessment.')

    @app.route('/', methods=['GET', 'POST'])
    def index():
        raw_text = request.form.get('text', '') if request.method == 'POST' else ''
        prediction = error = ''
        details = None
        status = 200
        if request.method == 'POST':
            try:
                details = classify(raw_text)
                prediction = f"Detected emotion: {details['label'].capitalize()}"
            except ValueError as exc:
                error, status = str(exc), 400
            except LookupError as exc:
                error, status = str(exc), 422
        return render_template('index.html', prediction=prediction, error=error, text=raw_text, details=details), status
    return app

app = create_app()
if __name__ == '__main__': app.run(host='127.0.0.1', port=5000)
