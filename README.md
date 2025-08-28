# QA with Transformers — Streamlit + CLI + Evaluation

Build a span-extraction Question Answering system using pre-trained transformer models
(BERT, DistilBERT, RoBERTa) fine-tuned for SQuAD-style tasks.

## Features
- Streamlit app with polished UI and answer highlighting
- Try multiple models easily (DistilBERT, BERT, RoBERTa)
- CLI for quick local Q&A
- Evaluation script: Exact Match (EM) and F1 on SQuAD v1.1-format JSON
- Sample mini SQuAD-style dataset included for testing

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3a) Run the Streamlit app
streamlit run app.py

# 3b) CLI usage
python cli.py --model distilbert-base-uncased-distilled-squad \  --context "The Eiffel Tower is located in Paris, France." \  --question "Where is the Eiffel Tower?"

# 3c) Evaluate on a dataset (SQuAD v1.1-style JSON)
python evaluate.py --model distilbert-base-uncased-distilled-squad --data data/sample_squad.json
```

## Supported Models (feel free to add more)
- `distilbert-base-uncased-distilled-squad` (fast + great baseline)
- `bert-large-uncased-whole-word-masking-finetuned-squad`
- `deepset/roberta-base-squad2` *(SQuAD2, works fine for v1.1 contexts too)*

> The first run will download model weights from Hugging Face.
> You can add more models by editing `qa.py` (`AVAILABLE_MODELS`).

## Data
A tiny sample is provided in `data/sample_squad.json` (3 QAs).
To evaluate on the full SQuAD v1.1 dev set, place the JSON at `data/dev-v1.1.json`
or pass `--data /path/to/dev-v1.1.json` to `evaluate.py`.

## Project Structure
```
qa_transformers_project/
├── app.py                # Streamlit app
├── cli.py                # Simple command-line interface
├── evaluate.py           # EM/F1 evaluation on SQuAD-style JSON
├── qa.py                 # Model loading and inference helpers
├── requirements.txt
├── README.md
└── data/
    └── sample_squad.json # Mini dataset for quick testing
```

## Notes
- EM and F1 implementations follow standard SQuAD normalization
  (lowercasing, article & punctuation removal, whitespace fix).
- Streamlit app provides highlighting of the predicted span in the context.
- For best performance, prefer GPU (CUDA). CPU works for small tests.
