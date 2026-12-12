"""Reproduce the original unweighted TF-IDF/XGBoost experiment."""
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from preprocessing import load_rows

ROOT = Path(__file__).resolve().parent
def train():
    texts, labels = zip(*load_rows(ROOT / 'train.txt'))
    vectorizer = TfidfVectorizer(max_features=5000)
    features = vectorizer.fit_transform(texts)
    encoder = LabelEncoder()
    target = encoder.fit_transform(labels)
    model = XGBClassifier(objective='multi:softmax', num_class=len(encoder.classes_),
                          eval_metric='mlogloss', max_depth=6, n_estimators=300,
                          learning_rate=0.1, random_state=42, n_jobs=2)
    # No class weights are applied. Inspect per-class scores before changing this.
    model.fit(features, target)
    for name, artifact in [('emotion_model.pkl', model), ('vectorizer.pkl', vectorizer), ('label_encoder.pkl', encoder)]:
        with (ROOT / name).open('wb') as output: pickle.dump(artifact, output)

if __name__ == '__main__': train()
