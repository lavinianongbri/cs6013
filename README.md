# Efficient AI (CS6013)

## Model Compression and Evaluation

This directory contains scripts for checking the compression rate of submitted models and evaluating their performance.

### 1. Check Compression

Will update soon.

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
