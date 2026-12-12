"""Text cleaning used by both the training script and web application."""
import re

def clean_text(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip()

def load_rows(path):
    rows = []
    with open(path, encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            parts = line.rstrip('\n').rsplit(';', 1)
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f'{path.name}:{line_number}: expected text;label')
            rows.append((clean_text(parts[0]), parts[1]))
    return rows
