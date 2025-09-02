# Novelty-Seeking Detection

Detecting Novelty Seeking from Online Travel Reviews using Deep Learning (BERT + BiGRU + CNN).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# train on processed.csv
python -m novelty_nsf.train --data_csv data/processed.csv --epochs 10

# predict one review
python -m novelty_nsf.predict --text "The trek was thrilling and new!"
```

