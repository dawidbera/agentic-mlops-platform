"""Instruction-tuning dataset preparation for QLoRA domain adaptation."""

import json
from pathlib import Path

from mlops.data_gen import generate_predictive_maintenance_dataset

_SYSTEM_PROMPT = (
    "You are an enterprise industrial reliability and MLOps assistant. "
    "Explain asset risk using sensor telemetry and governance policies."
)


def build_maintenance_instruction_dataset(
    n_samples: int = 40,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Build deterministic ChatML/Alpaca instruction samples from telemetry and SOPs."""
    df = generate_predictive_maintenance_dataset(n_samples=n_samples, seed=seed)
    records: list[dict[str, str]] = []

    for _, row in df.iterrows():
        asset_id = str(row["asset_id"])
        temp = float(row["temperature_c"])
        vib = float(row["vibration_mm_s"])
        err = int(row["error_count_24h"])
        risk = int(row["failure_risk"])
        region = str(row["facility_region"])

        action = (
            "Schedule immediate bearing inspection and lubrication check per SOP v2."
            if risk == 1
            else "Continue routine telemetry monitoring; all parameters within safe bounds."
        )
        records.append(
            {
                "system": _SYSTEM_PROMPT,
                "instruction": f"Assess maintenance risk for {asset_id} in {region}.",
                "input": (
                    f"temperature_c={temp:.1f}, vibration_mm_s={vib:.2f}, error_count_24h={err}"
                ),
                "output": f"risk_label={risk}. {action}",
            }
        )
    return records


def export_jsonl_dataset(records: list[dict[str, str]], output_path: Path) -> Path:
    """Write instruction-tuning samples to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=True) for rec in records]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def load_jsonl_dataset(path: Path) -> list[dict[str, str]]:
    """Load instruction-tuning samples from a JSONL file."""
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            parsed: dict[str, str] = json.loads(stripped)
            rows.append(parsed)
    return rows
