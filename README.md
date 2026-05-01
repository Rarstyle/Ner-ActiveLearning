# Annotation-Efficient NER with Active Learning

This repository contains a university case study project about annotation-efficient Named Entity Recognition (NER). The main idea is to simulate a limited annotation budget: we start with a small labelled seed set, treat the rest of the training data as unlabelled, and then compare active learning strategies that decide which sentences should be labelled next.

The labels are simulated from the CoNLL-2003 dataset. In a real project, these labels would be created manually by annotators; here we reveal the existing labels only after a sentence is selected.

The notebook first tries to load the canonical Hugging Face dataset name `conll2003`. If the installed `datasets` version no longer supports that old dataset script, it falls back to the parquet-backed mirror `lhoestq/conll2003` with the same standard NER label mapping.

## How To Run The Smoke Test Locally

The smoke test is only a correctness check. It uses tiny settings, a tiny model, and very few training steps, so the F1 score is not meaningful.

Recommended local setup:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
RUN_MODE=smoke_test jupyter nbconvert --to notebook --execute active_learning_ner.ipynb --output active_learning_ner_smoke_executed.ipynb --output-dir /tmp
```

The smoke test checks that dataset loading, token-label alignment, model training, evaluation, active learning selection, CSV saving, and plot saving all run from start to finish.

If you run the notebook interactively and see an error like `ModuleNotFoundError: No module named 'evaluate'`, run the first environment setup cell in the notebook or install the requirements with `python -m pip install -r requirements.txt`.

## Full Kaggle Mode

The notebook defaults to:

```python
RUN_MODE = "full_kaggle"
```

For the real experiment, upload the repository files to Kaggle, turn on GPU acceleration, install the packages from `requirements.txt` if needed, and run the notebook from top to bottom. The full mode now uses a stronger `bert-base-cased` model, a larger training pool, 3 epochs, and a final budget of 2000 labelled sentences.

If runtime is too long, reduce the values in the `CONFIGS["full_kaggle"]` dictionary, especially `INITIAL_SEED_SIZE`, `QUERY_SIZE`, `MAX_TRAIN_POOL_SIZE`, `MAX_EVAL_SIZE`, or `NUM_EPOCHS`. A faster fallback is to change `MODEL_NAME` back to `distilbert-base-cased`.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── active_learning_ner.ipynb
└── poster.pdf
```

## Main Experiment

The notebook compares three sentence selection strategies:

- Random sampling baseline
- Least confidence uncertainty sampling
- Entropy sampling

For each strategy and active learning round, the notebook records the number of labelled sentences, approximate number of labelled tokens, precision, recall, and F1. The same initial labelled seed set is used for all strategies.

## Expected Outputs

The submitted notebook already contains the final executed tables and plots. If the notebook is rerun, it will also recreate output files under `outputs/`, but these generated files are not required for the clean Moodle/GitHub submission.

Final reported results for the case study poster should be produced in `full_kaggle` mode, not from `smoke_test` mode. Add the final poster PDF as `poster.pdf` before submitting the repository link.

## Development Note

The local smoke test was executed successfully with `RUN_MODE=smoke_test`. It verified the full logical pipeline, including dataset loading, token-label alignment, model training, evaluation, active learning selection, CSV saving, and plot saving. The final results shown in the submitted notebook come from `full_kaggle` mode.
