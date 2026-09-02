import argparse
import json
from pathlib import Path

from checkpoint import compute_stored_bytes
from compute_parameters import compute_parameter_count
from config import base_size_file


def load_base_size() -> dict:
    """Load the base model measurements from JSON."""

    if not base_size_file.exists():
        raise FileNotFoundError(
            f"Base size file not found: {base_size_file}"
        )

    data = json.loads(
        base_size_file.read_text()
    )

    required_fields = {
        "base_bytes",
        "base_parameters",
    }

    missing_fields = (
        required_fields - data.keys()
    )

    if missing_fields:
        raise ValueError(
            f"Invalid base size file. "
            f"Missing fields: {sorted(missing_fields)}"
        )

    return data


def calculate_size_metrics(
    base_bytes: int,
    student_bytes: int,
) -> tuple[float, float, float]:
    """
    Calculate compression achieved, size/storage ratio,
    and size reduction percentage.

    Compression achieved:
        (Compressed Model Size / Original Model Size) × 100

    Size/storage ratio:
        Original Model Size / Compressed Model Size

    Size reduction percentage:
        (1 - Compressed Model Size / Original Model Size) × 100
    """

    if base_bytes <= 0:
        raise ValueError(
            "Base model size must be greater than zero."
        )

    if student_bytes <= 0:
        raise ValueError(
            "Student model size must be greater than zero."
        )

    compression_achieved_percent = (
        student_bytes / base_bytes
    ) * 100

    size_storage_ratio = (
        base_bytes / student_bytes
    )

    size_reduction_percent = (
        1 - student_bytes / base_bytes
    ) * 100

    return (
        compression_achieved_percent,
        size_storage_ratio,
        size_reduction_percent,
    )


def calculate_parameter_metrics(
    base_parameters: int,
    student_parameters: int,
) -> tuple[float, float]:
    """
    Calculate parameter count ratio and reduction percentage.

    Parameter count ratio:
        Original Parameter Count / Compressed Parameter Count

    Parameter reduction percentage:
        (1 - Compressed Parameter Count /
        Original Parameter Count) × 100
    """

    if base_parameters <= 0:
        raise ValueError(
            "Base parameter count must be greater than zero."
        )

    if student_parameters <= 0:
        raise ValueError(
            "Student parameter count must be greater than zero."
        )

    parameter_count_ratio = (
        base_parameters / student_parameters
    )

    parameter_reduction_percent = (
        1 - student_parameters / base_parameters
    ) * 100

    return (
        parameter_count_ratio,
        parameter_reduction_percent,
    )


def compute_student_compression(
    student_checkpoint: str | Path,
    output_dir: str | Path,
) -> None:
    """Calculate and save compression metrics."""

    student_checkpoint = Path(
        student_checkpoint
    ).expanduser()

    output_dir = Path(
        output_dir
    ).expanduser()

    if not student_checkpoint.exists():
        raise FileNotFoundError(
            f"Student checkpoint not found: "
            f"{student_checkpoint}"
        )

    # Load base model measurements.
    base_data = load_base_size()

    base_bytes = base_data["base_bytes"]
    base_parameters = base_data["base_parameters"]

    # Calculate student storage size.
    student_bytes = compute_stored_bytes(
        student_checkpoint
    )

    if student_bytes <= 0:
        raise ValueError(
            "Student checkpoint contains no stored data."
        )

    # Calculate student parameter count.
    student_parameters = compute_parameter_count(
        student_checkpoint
    )

    # Calculate size metrics.
    (
        compression_achieved_percent,
        size_storage_ratio,
        size_reduction_percent,
    ) = calculate_size_metrics(
        base_bytes,
        student_bytes,
    )

    # Calculate parameter metrics when available.
    if student_parameters is not None:

        (
            parameter_count_ratio,
            parameter_reduction_percent,
        ) = calculate_parameter_metrics(
            base_parameters,
            student_parameters,
        )

    else:

        parameter_count_ratio = None
        parameter_reduction_percent = None

    # Build result.
    result = {
        "student_checkpoint": str(
            student_checkpoint
        ),

        "original_model": {
            "size_bytes": base_bytes,
            "size_gib": base_bytes / 2**30,
            "parameter_count": base_parameters,
        },

        "compressed_model": {
            "size_bytes": student_bytes,
            "size_gib": student_bytes / 2**30,
            "parameter_count": student_parameters,
        },

        "metrics": {
            "compression_achieved_percent": (
                compression_achieved_percent
            ),
            "size_storage_ratio": (
                size_storage_ratio
            ),
            "size_reduction_percent": (
                size_reduction_percent
            ),
            "parameter_count_ratio": (
                parameter_count_ratio
            ),
            "parameter_reduction_percent": (
                parameter_reduction_percent
            ),
        },
    }

    # Save results.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / f"{student_checkpoint.name}.json"
    )

    output_file.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    # Print summary.
    print()
    print(
        f"Student:                  "
        f"{student_checkpoint.name}"
    )
    print(
        f"Original size:            "
        f"{base_bytes / 2**30:.2f} GiB"
    )
    print(
        f"Compressed size:          "
        f"{student_bytes / 2**30:.2f} GiB"
    )
    print(
        f"Compression achieved:     "
        f"{compression_achieved_percent:.2f}%"
    )
    print(
        f"Size/storage ratio:       "
        f"{size_storage_ratio:.2f}x"
    )
    print(
        f"Size reduction:           "
        f"{size_reduction_percent:.2f}%"
    )

    if student_parameters is not None:

        print(
            f"Original parameters:      "
            f"{base_parameters:,}"
        )
        print(
            f"Compressed parameters:    "
            f"{student_parameters:,}"
        )
        print(
            f"Parameter count ratio:    "
            f"{parameter_count_ratio:.2f}x"
        )
        print(
            f"Parameter reduction:      "
            f"{parameter_reduction_percent:.2f}%"
        )

    else:

        print(
            "Parameter metrics:        "
            "Not calculated for .ptz"
        )

    print(
        f"Saved to:                 "
        f"{output_file}"
    )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate model compression."
    )

    parser.add_argument(
        "--student",
        required=True,
        metavar="PATH",
        help="Path to the student checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        metavar="PATH",
        help="Directory where results are saved.",
    )

    args = parser.parse_args()

    compute_student_compression(
        student_checkpoint=args.student,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()