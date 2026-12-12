import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from preprocessing import clean_text

@pytest.mark.parametrize('text', ['', '   ', '!!!', 'x' * 2001])
def test_unusable_input_is_rejected(text):
    assert app.test_client().post('/', data={'text': text}).status_code in (400, 422)

def test_missing_form_field_is_a_validation_error():
    assert app.test_client().post('/', data={}).status_code == 400

def test_out_of_vocabulary_input_is_not_a_confident_prediction():
    response = app.test_client().post('/', data={'text': 'zzzxxyyqqq'})
    assert response.status_code == 422
    assert b'No words matched' in response.data

def test_real_saved_model_predicts_a_sentence():
    response = app.test_client().post('/', data={'text': 'I am happy and excited today'})
    assert response.status_code == 200
    assert b'Detected emotion:' in response.data

def test_cleaning_matches_training_rule():
    assert clean_text('  I FEEL Happy!!! ') == 'i feel happy'
