# simple_gpn_interpretability_code

Runnable minimal implementation of the paper-style sequential world modeling task:
- continuous 2D world coordinates in `[-4, 4]`
- 4-6 tokens per world
- random gaze-like displacements
- GRU predicts next token from current token + displacement

This folder intentionally focuses on a clean minimal loop:
- world generation
- training
- inference/evaluation

It does not include decoder or intervention analyses from the full repository.

## 1) Setup

```bash
cd simple_gpn_interpretability_code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Quick smoke run

```bash
python run_minimal_train.py --profile quick-smoke --output-dir outputs --run-name smoke
python run_inference.py --checkpoint outputs/smoke/epoch_1.pth --test-worlds 50
```

## 3) Medium profile for 8GB GPU (default)

```bash
python run_minimal_train.py --profile medium-gpu8g --device cuda --output-dir outputs --run-name medium8g
python run_inference.py --checkpoint outputs/medium8g/epoch_19.pth --test-worlds 500
```

Optional curve export (requires matplotlib):

```bash
python run_inference.py --checkpoint outputs/medium8g/epoch_19.pth --test-worlds 500 --save-plot outputs/medium8g/eval_curve.png
```

## 4) Paper-like reference profile

```bash
python run_minimal_train.py --profile paper-like-ref --device cuda --output-dir outputs --run-name paper_ref
```

## 5) Profiles

List available profiles:

```bash
python run_minimal_train.py --list-profiles
```

Profiles:
- `quick-smoke`: 2 epochs, small model, fast sanity check.
- `medium-gpu8g` (default): balanced for an 8GB GPU.
- `paper-like-ref`: closer to repository defaults / paper scale.

## 6) Paper differences (explicit)

This minimal version differs from the full paper pipeline in scope and defaults:
- Includes only generation + training + inference.
- Excludes SVM decoding and intervention notebooks/scripts.
- Default profile is reduced for practical 8GB GPU usage.

Configuration relation to original code/paper:
- Original training script in the repository uses 80 epochs and `batch_per_epoch=200`.
- Paper text reports 40960 batches of 200 scenes.
- The provided `paper-like-ref` profile keeps 80 epochs and 200 batches/epoch, but uses the repository's batch style (`batch_size=512`) for practical equivalence in total sample scale.

## 7) Output artifacts

Each training run writes to `outputs/<run-name>/`:
- `run_config.json`: effective config used.
- `epoch_*.pth`: checkpoints.
- `train_history.json`: epoch metrics.

Inference writes:
- `eval_metrics.json` (or custom `--output-json` path)
- optional plot via `--save-plot`
