# Changes and explanation

- Moved text cleaning to one module so training and the web app use the same rule.
- Resolved model paths from the script directory rather than the terminal's current folder.
- Rejected missing, empty, overlong and unknown-vocabulary inputs instead of returning a misleading class label.
- Preserved the submitted sentence and displayed readable form errors.
- Replaced the environment dump with direct dependencies and added a real Render configuration.
- Added train.py and evaluate.py. Training uses only train.txt; evaluation reports val.txt and test.txt separately. See evaluation.json for measured numbers.
- Removed unused balancing calculations from the historical notebook. The original model never used them; this does not claim a new balanced model.

To demonstrate: enter punctuation and see validation, enter an English sentence and see a prediction, then run evaluate.py and compare macro F1 with overall accuracy. Explain that TF-IDF turns familiar words into sparse numeric features, XGBoost chooses a label, and the encoder maps its number back to text. This cleanup used coding-assistant help; review the code and run it before discussing it in an interview.
