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

A SLURM job script is provided to run the evaluation on a GPU node. The script starts the vLLM server, waits for it to become ready, and runs the evaluation using the specified configuration.

```bash
#!/bin/bash

conda activate vllm

# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model <MODEL_PATH> \
    --served-model-name <MODEL_NAME> \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 33000 \
    --port 8000 \
    > logs/vllm_server.log 2>&1 &

# Wait for the server to become ready
until curl -s http://localhost:8000/v1/models >/dev/null; do
    sleep 10
done

# Run evaluation
python run_eval.py --config config.yaml

```
