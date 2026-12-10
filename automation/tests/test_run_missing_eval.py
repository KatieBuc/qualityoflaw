import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from automation.src.concurrency import ConcurrencyLimiter
from automation.src.config_loader import (
    ChunkingConfig,
    ConcurrencyConfig,
    HybridBM25Config,
    PipelinePaths,
    RerankerConfig,
    ResolvedPipelineConfig,
    RetrievalConfig,
    StorageConfig,
)
from automation.src.constants import AUTOMATION_ROOT, CHUNKING_FALLBACK_PROMPT, PROJECT_ROOT
from automation.src.llm.model_profile import ModelProfile
from automation.src.run_eval import _has_eval_report, run_evaluation_step
from automation.tests.test_eval_parallel import fake_flat


@pytest.fixture
def pipeline_config(tmp_path):
    translate_model = ModelProfile(name="test-translate", deployment="gpt-5.2", temperature=0.2)
    eval_model = ModelProfile(name="test-eval", deployment="gpt-4o", temperature=0.1)
    diagnosis_model = ModelProfile(name="test-diagnosis", deployment="gpt-5.2", temperature=0.2)
    translation_qa_model = ModelProfile(name="test-translation-qa", deployment="gpt-5.2", temperature=0.1)
    return ResolvedPipelineConfig(
        experiment_name="test",
        translation_model=translate_model,
        translation_qa_model=translation_qa_model,
        evaluation_model=eval_model,
        discrepancy_diagnosis_model=diagnosis_model,
        translation_prompt_path=AUTOMATION_ROOT / "prompts" / "translation" / "v1" / "prompt.txt",
        translation_qa_template_path=AUTOMATION_ROOT / "prompts" / "translation_qa" / "v1" / "prompt_template.txt",
        evaluation_criteria_dir=AUTOMATION_ROOT / "prompts" / "quality_eval" / "v1",
        evaluation_template_path=AUTOMATION_ROOT / "prompts" / "quality_eval" / "v1" / "prompt_template.txt",
        discrepancy_diagnosis_template_path=(
            AUTOMATION_ROOT / "prompts" / "discrepancy_diagnosis" / "v1" / "prompt_template.txt"
        ),
        paths=PipelinePaths(
            input_dir=tmp_path / "input",
            golden_csv=PROJECT_ROOT / "data" / "processed" / "long_policy_encoding.csv",
            index_schema=PROJECT_ROOT / "data" / "mapping" / "index_schema.yaml",
        ),
        concurrency=ConcurrencyConfig(enabled=True, max_workers=3),
        chunking=ChunkingConfig(
            enabled=False, safe_limit=32000, fallback_prompt_path=CHUNKING_FALLBACK_PROMPT
        ),
        storage=StorageConfig(enabled=True, batch_size=16),
        retrieval=RetrievalConfig(
            top_k=10,
            hybrid_bm25=HybridBM25Config(enabled=False, rrf_k=60),
            reranker=RerankerConfig(enabled=False),
            evidence_verification_enabled=True,
        ),
        pipeline_config_path=AUTOMATION_ROOT / "config" / "pipeline_config.yaml",
        model_config_path=AUTOMATION_ROOT / "config" / "model_config.yaml",
    )


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setattr("automation.src.config_loader.OUTPUT_DIR_OVERRIDE", tmp_path)
    return tmp_path


def test_has_eval_report_by_policy_file(data_root):
    eval_dir = data_root / "eval"
    eval_dir.mkdir()
    report = {"policy_file": "A.txt", "evaluation_results": {}}
    (eval_dir / "01012025120000-gpt-4o-A.json").write_text(json.dumps(report), encoding="utf-8")

    assert _has_eval_report(eval_dir, "A.txt") is True
    assert _has_eval_report(eval_dir, "B.txt") is False


def test_has_eval_report_by_filename_suffix(data_root):
    eval_dir = data_root / "eval"
    eval_dir.mkdir()
    (eval_dir / "01012025120000-gpt-4o-ACEH_BIREUEN.json").write_text("{}", encoding="utf-8")

    assert _has_eval_report(eval_dir, "ACEH_BIREUEN.txt") is True


def test_run_evaluation_step_skips_existing_by_default(pipeline_config, data_root):
    run_dir = data_root
    translation_dir = run_dir / "results" / "translation"
    evaluation_dir = run_dir / "results" / "evaluation"
    translation_dir.mkdir(parents=True)
    evaluation_dir.mkdir(parents=True)

    (translation_dir / "A.txt").write_text("policy A", encoding="utf-8")
    (translation_dir / "B.txt").write_text("policy B", encoding="utf-8")
    (evaluation_dir / "01012025120000-gpt-4o-A.json").write_text(
        json.dumps({"policy_file": "A.txt", "evaluation_results": {}}),
        encoding="utf-8",
    )

    outcome = (
        {
            "policy_file": "B.txt",
            "model": "gpt-4o",
            "evaluated_at": "2026-01-01T00:00:00+00:00",
            "prompt_version": "v1",
            "completed_dimensions": ["01.txt"],
            "failed_dimensions": [],
            "errors": [],
            "evaluation_results": {"1.1": {"id": "1.1", "included": "Yes"}},
        },
        {},
    )

    wrapper = MagicMock()
    wrapper.profile.deployment = "gpt-4o"
    wrapper.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    embedder = MagicMock()
    limiter = ConcurrencyLimiter(max_workers=2, enabled=True)

    seen = []
    with patch("automation.src.run_eval._evaluate_policies_flat", fake_flat(lambda p: outcome, seen)), patch(
        "automation.src.run_eval.finalize_and_save_report", return_value=(True, "/tmp/B.json")
    ):
        result = run_evaluation_step(config=pipeline_config,
            wrapper=wrapper,
            embedder=embedder,
            limiter=limiter,
            small_scale=False,
        )

    assert result["counts"]["skipped"] == 1
    assert result["counts"]["total"] == 2
    assert seen == ["B.txt"]


def test_run_evaluation_step_force_reruns_existing(pipeline_config, data_root):
    run_dir = data_root
    translation_dir = run_dir / "results" / "translation"
    evaluation_dir = run_dir / "results" / "evaluation"
    translation_dir.mkdir(parents=True)
    evaluation_dir.mkdir(parents=True)

    (translation_dir / "A.txt").write_text("policy A", encoding="utf-8")
    (evaluation_dir / "01012025120000-gpt-4o-A.json").write_text(
        json.dumps({"policy_file": "A.txt", "evaluation_results": {}}),
        encoding="utf-8",
    )

    outcome = (
        {
            "policy_file": "A.txt",
            "model": "gpt-4o",
            "evaluated_at": "2026-01-01T00:00:00+00:00",
            "prompt_version": "v1",
            "completed_dimensions": ["01.txt"],
            "failed_dimensions": [],
            "errors": [],
            "evaluation_results": {"1.1": {"id": "1.1", "included": "Yes"}},
        },
        {},
    )

    wrapper = MagicMock()
    wrapper.profile.deployment = "gpt-4o"
    wrapper.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    embedder = MagicMock()
    limiter = ConcurrencyLimiter(max_workers=2, enabled=True)

    seen = []
    with patch("automation.src.run_eval._evaluate_policies_flat", fake_flat(lambda p: outcome, seen)), patch(
        "automation.src.run_eval.finalize_and_save_report", return_value=(True, "/tmp/A.json")
    ):
        result = run_evaluation_step(config=pipeline_config,
            wrapper=wrapper,
            embedder=embedder,
            limiter=limiter,
            small_scale=False,
            force=True,
        )

    assert result["counts"]["skipped"] == 0
    assert result["counts"]["total"] == 1
    assert seen == ["A.txt"]


def test_run_evaluation_step_dimensions_splices_into_existing_report(pipeline_config, data_root, tmp_path):
    import dataclasses

    criteria_dir = tmp_path / "criteria"
    criteria_dir.mkdir()
    (criteria_dir / "01_a.txt").write_text("1.1 | A one | Question one?\n", encoding="utf-8")
    (criteria_dir / "02_b.txt").write_text("2.1 | B one | Question two?\n", encoding="utf-8")
    config = dataclasses.replace(pipeline_config, evaluation_criteria_dir=criteria_dir)

    translation_dir = data_root / "results" / "translation"
    evaluation_dir = data_root / "results" / "evaluation"
    candidates_dir = data_root / "mid_product" / "rag_candidates"
    for d in (translation_dir, evaluation_dir, candidates_dir):
        d.mkdir(parents=True)
    (translation_dir / "A.txt").write_text("policy A", encoding="utf-8")
    (translation_dir / "B.txt").write_text("policy B", encoding="utf-8")   # no report: skipped
    old = {
        "policy_file": "A.txt", "model": "old", "evaluated_at": "2025", "prompt_version": "criteria",
        "completed_dimensions": ["01_a.txt", "02_b.txt"], "failed_dimensions": [], "errors": [],
        "evaluation_results": {"1.1": {"id": "1.1", "included": "Yes"}, "2.1": {"id": "2.1", "included": "No"},
                               "2.2": {"id": "2.2", "included": "No"}},   # 2.2 was dropped from the prompt
    }
    (evaluation_dir / "A.json").write_text(json.dumps(old), encoding="utf-8")
    (candidates_dir / "A.json").write_text(json.dumps({"policy_file": "A.txt", "candidates": {
        "1.1": [{"chunk_id": 1, "text": "keep", "score": 0.5}], "2.1": [{"chunk_id": 2, "text": "old", "score": 0.1}],
    }}), encoding="utf-8")

    partial = {
        "policy_file": "A.txt", "model": "gpt-4o", "evaluated_at": "2026", "prompt_version": "criteria",
        "completed_dimensions": ["02_b.txt"], "failed_dimensions": [], "errors": [],
        "evaluation_results": {"2.1": {"id": "2.1", "included": "Yes"}},
    }
    seen_files = []

    def flat(policy_files, *args, criteria_files=None):
        seen_files.append((sorted(p.name for p in policy_files), criteria_files))
        for path in policy_files:
            args[-1](path, (dict(partial), {}))

    wrapper = MagicMock()
    wrapper.profile.deployment = "gpt-4o"
    wrapper.token_usage = {}
    with patch("automation.src.run_eval._evaluate_policies_flat", flat):
        result = run_evaluation_step(
            config=config, wrapper=wrapper, embedder=MagicMock(),
            limiter=ConcurrencyLimiter(max_workers=2, enabled=True), dimensions=["02"],
        )

    assert seen_files == [(["A.txt"], ["02_b.txt"])]
    assert result["counts"]["skipped"] == 1 and result["counts"]["saved_reports"] == 1
    report = json.loads((evaluation_dir / "A.json").read_text(encoding="utf-8"))
    assert report["evaluation_results"] == {"1.1": {"id": "1.1", "included": "Yes"},
                                            "2.1": {"id": "2.1", "included": "Yes"}}
    assert report["completed_dimensions"] == ["01_a.txt", "02_b.txt"]
    assert report["indicator_count"] == 2 and report["rerun_dimensions"] == {"02_b.txt": "2026"}
    candidates = json.loads((candidates_dir / "A.json").read_text(encoding="utf-8"))["candidates"]
    assert list(candidates) == ["1.1"]


def test_select_dimensions_rejects_unknown(tmp_path):
    from automation.src.run_eval import select_dimensions

    (tmp_path / "07_x.txt").write_text("7.1 | x | q?\n", encoding="utf-8")
    assert select_dimensions(tmp_path, ["07"]) == ["07_x.txt"]
    with pytest.raises(ValueError):
        select_dimensions(tmp_path, ["08"])
