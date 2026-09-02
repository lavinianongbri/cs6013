# Qwen3.5-4B Compression Evaluation

This repository checks the compression of **Qwen3.5-4B** checkpoints.

## Features

- Supports `.safetensors`, `.ptz`, `.pt`, `.pth`, and `.bin` checkpoints.
- Excludes the Qwen3.5-4B vision encoder when calculating tensor-based model size.
- Calculates compression percentage, size/storage ratio, size reduction percentage, parameter count ratio, parameter reduction percentage
- Stores the measured base-model size and parameter count in a JSON file.
- Does not inspect or extract `.ptz` archives.

### Check Student Compression

```bash
python check_compression.py \
    --student /path/to/student_03.ptz \
    --output-dir results

```

## Metrics

The code calculates the following metrics:

  ```text
    Compression (%) =
        (Compressed Model Size / Original Model Size) × 100

    Size/Storage Ratio =
        Original Model Size / Compressed Model Size

    Size Reduction (%) =
        (1 - Compressed Model Size / Original Model Size) × 100

    Parameter Count Ratio =
        Original Parameter Count / Compressed Parameter Count

    Parameter Reduction (%) =
        (1 - Compressed Parameter Count / Original Parameter Count) × 100

```

For the Qwen3.5-4B model, the base model is approximately **8.68 GiB**. 

The compression targets correspond to the percentage of the original model size that remains after compression:

- **40% compression target** → **40%** of the original size remains → **60% reduction** → approximately **3.47 GiB**
- **20% compression target** → **20%** of the original size remains → **80% reduction** → approximately **1.74 GiB**
- **10% compression target** → **10%** of the original size remains → **90% reduction** → approximately **0.87 GiB**