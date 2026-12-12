from pathlib import Path
import pickle
from flask import Flask, render_template, request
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

    @app.route('/', methods=['GET', 'POST'])
    def index():
        raw_text = request.form.get('text', '') if request.method == 'POST' else ''
        prediction = error = ''
        status = 200
        if request.method == 'POST':
            text = clean_text(raw_text)
            if not text or len(raw_text) > 2000:
                error, status = 'Enter a sentence of 1–2,000 characters containing words.', 400
            else:
                vector = vectorizer.transform([text])
                if vector.nnz == 0:
                    error, status = 'No words matched the training vocabulary. Try an English sentence.', 422
                else:
                    label = encoder.inverse_transform([model.predict(vector)[0]])[0]
                    prediction = f'Detected emotion: {label.capitalize()}'
        return render_template('index.html', prediction=prediction, error=error, text=raw_text), status
    return app

app = create_app()
if __name__ == '__main__': app.run(host='127.0.0.1', port=5000)
