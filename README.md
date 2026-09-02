# Efficient AI (CS6013)

## Model Compression and Evaluation

This directory contains scripts for checking the compression rate of submitted models and evaluating their performance.

### 1. Check Compression

`check_compression.py` measures the size of a submitted compressed model and compares it with the original/base model to determine the **actual compression rate**.

It can be used to:

- Measure the stored size of a model/checkpoint.
- Calculate the actual compression percentage.
- Compare the compressed model against the base model.
- Assign the result to the appropriate compression-rate slab.
- Save compression measurements and results in JSON format.

### Usage

```bash
python check_compression.py \
    --student /path/to/student_03.ptz \
    --output-dir results

```

### 2. Evaluation

`run_eval.py` evaluates a submitted model on the specified evaluation benchmark/dataset and reports its performance.

### Usage

```bash
python run_eval.py \
    --config path/to/config.yaml
```
