"""Evaluate the saved model without fitting on validation or test examples."""
import json
import pickle
from pathlib import Path
import sklearn
import xgboost
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from preprocessing import load_rows

ROOT = Path(__file__).resolve().parent
def evaluate():
    artifacts = []
    for name in ['emotion_model.pkl', 'vectorizer.pkl', 'label_encoder.pkl']:
        with (ROOT / name).open('rb') as source: artifacts.append(pickle.load(source))
    model, vectorizer, encoder = artifacts
    output = {'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__, 'splits': {}}
    for split in ['val', 'test']:
        texts, labels = zip(*load_rows(ROOT / f'{split}.txt'))
        expected = encoder.transform(labels)
        actual = model.predict(vectorizer.transform(texts))
        output['splits'][split] = {'rows': len(labels), 'accuracy': float(accuracy_score(expected, actual)),
            'report': classification_report(expected, actual, target_names=encoder.classes_, output_dict=True, zero_division=0),
            'labels': encoder.classes_.tolist(), 'confusion_matrix': confusion_matrix(expected, actual).tolist()}
    (ROOT / 'evaluation.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    for split, result in output['splits'].items(): print(split, result['rows'], 'rows; accuracy:', round(result['accuracy'], 4), 'macro F1:', round(result['report']['macro avg']['f1-score'], 4))

if __name__ == '__main__': evaluate()
