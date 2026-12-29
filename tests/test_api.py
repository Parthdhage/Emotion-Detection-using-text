from app import app

def test_json_prediction_and_invalid_input():
    client = app.test_client()
    response = client.post('/predict', json={'text': 'I feel happy today'})
    assert response.status_code == 200
    assert response.json['label'] in {'anger', 'fear', 'joy', 'love', 'sadness', 'surprise'}
    assert client.post('/predict', json={'text': 3}).status_code == 400
    assert client.post('/predict', json={'text': ' '}).status_code == 400
    assert client.post('/predict', json={'text': 'zzzzzzzzzzzzzzzz'}).status_code == 422


def test_score_distribution():
    result = app.test_client().post('/predict', json={'text': 'I am happy and excited today'}).json
    assert set(result['scores']) == {'anger', 'fear', 'joy', 'love', 'sadness', 'surprise'}
    assert abs(sum(result['scores'].values()) - 1.0) < 1e-5
    assert result['matched_features'] > 0
    assert result['label'] == max(result['scores'], key=result['scores'].get)
