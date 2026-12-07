import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from fastapi import HTTPException


@dataclass(frozen=True)
class EvaluationExample:
    post_id: int
    expected_image_id: int


@dataclass(frozen=True)
class EvaluationFailure:
    example: EvaluationExample
    top_image_id: int | None
    reason: str


@dataclass(frozen=True)
class EvaluationReport:
    examples: int
    correct_top1: int
    failures: tuple[EvaluationFailure, ...]

    @property
    def top1_precision(self) -> float:
        return self.correct_top1 / self.examples if self.examples else 0.0


def load_evaluation_examples(path: Path) -> list[EvaluationExample]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("examples")
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a list or an object with examples")

    examples = []
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Evaluation example {index + 1} must be an object")
        post_id = row.get("post_id")
        expected_image_id = row.get("expected_image_id")
        if (
            not isinstance(post_id, int)
            or isinstance(post_id, bool)
            or post_id < 1
            or not isinstance(expected_image_id, int)
            or isinstance(expected_image_id, bool)
            or expected_image_id < 1
        ):
            raise ValueError(
                f"Evaluation example {index + 1} must contain positive integer "
                "post_id and expected_image_id values"
            )
        examples.append(EvaluationExample(post_id, expected_image_id))
    return examples


def _value(record: object, key: str, default: object = None) -> object:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def calculate_evaluation(
    examples: Sequence[EvaluationExample],
    responses: Mapping[tuple[int, int], object],
    failure_reasons: Mapping[tuple[int, int], str] | None = None,
) -> EvaluationReport:
    failure_reasons = failure_reasons or {}
    failures = []
    correct_top1 = 0

    for example in examples:
        key = (example.post_id, example.expected_image_id)
        response = responses.get(key)
        suggestions = _value(response, "suggestions", [])
        accepted = [
            item for item in suggestions or [] if _value(item, "accepted") is True
        ]
        top_image_id = (
            _value(accepted[0], "image_id") if accepted else None
        )
        if top_image_id == example.expected_image_id:
            correct_top1 += 1
            continue

        reason = failure_reasons.get(key)
        if reason is None and response is not None:
            reason_value = _value(response, "reason")
            reason = reason_value if isinstance(reason_value, str) else None
        if reason is None:
            if top_image_id is None:
                reason = "No accepted image match."
            else:
                reason = (
                    f"Top accepted image {top_image_id} does not match expected "
                    f"image {example.expected_image_id}."
                )
        failures.append(EvaluationFailure(example, top_image_id, reason))

    return EvaluationReport(len(examples), correct_top1, tuple(failures))


def evaluate_database(examples: Sequence[EvaluationExample]) -> EvaluationReport:
    from src import api
    from src.database import SessionLocal
    from src.models import Image

    expected_model = (
        api.LOCAL_EMBEDDING_MODEL
        if api.EMBEDDING_MODE == "local"
        else api.EMBEDDING_MODEL
    )
    responses = {}
    failure_reasons = {}
    with SessionLocal() as database:
        for example in examples:
            key = (example.post_id, example.expected_image_id)
            expected_image = database.get(Image, example.expected_image_id)
            if expected_image is None:
                failure_reasons[key] = (
                    f"Expected image {example.expected_image_id} is not registered."
                )
                continue
            if (
                expected_image.embedding_status != "embedded"
                or expected_image.embedding_model != expected_model
                or not api._is_valid_embedding(expected_image.embedding)
            ):
                failure_reasons[key] = (
                    f"Expected image {example.expected_image_id} has no compatible "
                    "embedding yet."
                )
                continue

            try:
                responses[key] = api.match_post_images(
                    example.post_id, limit=50, database=database
                )
            except HTTPException as error:
                if error.status_code == 404:
                    failure_reasons[key] = f"Post {example.post_id} was not found."
                elif error.status_code == 503:
                    failure_reasons[key] = (
                        f"Post {example.post_id} has no usable embedding: "
                        f"{error.detail}."
                    )
                else:
                    raise

    return calculate_evaluation(examples, responses, failure_reasons)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate labeled FlyRank matches")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/examples.json"),
        help="JSON file containing labeled post_id and expected_image_id examples",
    )
    args = parser.parse_args(argv)
    if not args.dataset.is_file():
        print(
            f"No labeled evaluation dataset found at {args.dataset}. "
            "No evaluation examples were run."
        )
        return 0

    try:
        examples = load_evaluation_examples(args.dataset)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not load evaluation dataset: {error}", file=sys.stderr)
        return 2
    if not examples:
        print("Evaluation dataset contains no labeled examples. No evaluation run.")
        return 0

    report = evaluate_database(examples)
    print(f"Evaluation examples: {report.examples}")
    print(f"Correct top-1: {report.correct_top1}")
    print(f"Top-1 precision: {report.top1_precision:.2f}")
    for failure in report.failures:
        top_image_id = (
            str(failure.top_image_id)
            if failure.top_image_id is not None
            else "no match"
        )
        print(
            f"Failure: post_id={failure.example.post_id}, "
            f"expected image_id={failure.example.expected_image_id}, "
            f"top_image_id={top_image_id}; {failure.reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
