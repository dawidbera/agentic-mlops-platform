"""Unit tests for QLoRA dataset preparation, PEFT adapter training, and vLLM evaluation."""

from pathlib import Path

import pytest

from finetuning.evaluate_vllm import evaluate_base_vs_finetuned
from finetuning.prepare_dataset import (
    build_maintenance_instruction_dataset,
    export_jsonl_dataset,
    load_jsonl_dataset,
)
from finetuning.train_qlora import QLoraTrainingConfig, train_qlora_adapter


def test_qlora_dataset_training_and_mlflow_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify JSONL dataset prep, PEFT LoRA adapter training, and base vs. tuned eval."""
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    records = build_maintenance_instruction_dataset(n_samples=24, seed=42)
    jsonl_path = export_jsonl_dataset(records, tmp_path / "data" / "train.jsonl")
    loaded = load_jsonl_dataset(jsonl_path)
    assert len(loaded) == 24
    assert "risk_label=" in loaded[0]["output"]

    train_res = train_qlora_adapter(
        loaded[:18],
        output_dir=tmp_path / "outputs",
        tracking_uri=tracking_uri,
        config=QLoraTrainingConfig(epochs=4),
    )
    assert (train_res.adapter_dir / "adapter_config.json").exists()
    assert 0.0 < train_res.trainable_pct < 25.0
    assert train_res.final_loss > 0.0

    eval_res = evaluate_base_vs_finetuned(
        loaded[18:],
        tracking_uri=tracking_uri,
        adapter_dir=train_res.adapter_dir,
        artifact_dir=tmp_path / "eval_artifacts",
    )
    assert eval_res.finetuned_accuracy > eval_res.base_accuracy
    assert eval_res.improvement_delta > 0.0
    assert (tmp_path / "eval_artifacts" / "eval_comparison.json").exists()
