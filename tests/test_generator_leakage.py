"""Tests for circuit generator determinism, non-degeneracy, and zero dataset leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from mini_scientist.core.generator import (
    TIER_CONFIGS,
    TierConfig,
    deterministic_seed,
    generate_circuit,
)
from mini_scientist.core.parser import parse_boolean_expr
from mini_scientist.core.truth_table import (
    active_variables,
    all_influences,
    bits_to_hex,
    eval_expr_bits,
    output_balance,
)
from mini_scientist.data.build_datasets import (
    PARQUET_SCHEMA,
    _easy_canonical_partitions,
    _in_partition,
    build_datasets,
    verify_zero_leakage,
)


def test_determinism(tmp_path: Path) -> None:
    """Building smoke datasets twice yields identical manifests, tables, and Parquet bytes."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = build_datasets(dir_a, preset="smoke", seed_offset=0)
    manifest_b = build_datasets(dir_b, preset="smoke", seed_offset=0)
    assert manifest_a == manifest_b
    assert (dir_a / "manifest.json").read_text(encoding="utf-8") == (
        dir_b / "manifest.json"
    ).read_text(encoding="utf-8")

    for split in ("train", "val", "test"):
        path_a = dir_a / f"{split}.parquet"
        path_b = dir_b / f"{split}.parquet"
        table_a = pq.read_table(path_a)
        table_b = pq.read_table(path_b)
        assert table_a.equals(table_b)
        assert table_a.to_pylist() == table_b.to_pylist()
        assert path_a.read_bytes() == path_b.read_bytes()

    # Verify stored seeds reproduce gt_expr and gt_bits_hex directly.
    train_rows = pq.read_table(dir_a / "train.parquet").to_pylist()
    for row in train_rows[:20]:
        cfg = TIER_CONFIGS[row["tier"]]
        rebuilt = generate_circuit(cfg, seed=row["seed"], instance_id=row["instance_id"])
        assert rebuilt.expr == row["gt_expr"]
        assert rebuilt.bits_hex == row["gt_bits_hex"]
        assert rebuilt.canonical_hash == row["canonical_hash"]


def test_zero_leakage(tmp_path: Path) -> None:
    """Assert 0% canonical and P-equivalence leakage across train/val/test splits."""
    out_dir = tmp_path / "smoke"
    manifest = build_datasets(out_dir, preset="smoke", seed_offset=0)
    assert all(manifest["leakage_checks"].values())

    tables = {split: pq.read_table(out_dir / f"{split}.parquet") for split in ("train", "val", "test")}
    for split, table in tables.items():
        assert table.schema.equals(PARQUET_SCHEMA), f"Schema mismatch in {split}"

    rows = {split: table.to_pylist() for split, table in tables.items()}
    train_hashes = {r["canonical_hash"] for r in rows["train"]}
    val_hashes = {r["canonical_hash"] for r in rows["val"]}
    test_hashes = {r["canonical_hash"] for r in rows["test"]}

    assert train_hashes.isdisjoint(val_hashes | test_hashes)
    assert val_hashes.isdisjoint(test_hashes)

    # Hard tier must have 0% P-equivalence overlap across train/val/test.
    hard_train_p = {r["p_equiv_hash"] for r in rows["train"] if r["tier"] == "hard"}
    hard_val_p = {r["p_equiv_hash"] for r in rows["val"] if r["tier"] == "hard"}
    hard_test_p = {r["p_equiv_hash"] for r in rows["test"] if r["tier"] == "hard"}
    assert hard_train_p and hard_val_p and hard_test_p
    assert hard_train_p.isdisjoint(hard_val_p | hard_test_p)
    assert hard_val_p.isdisjoint(hard_test_p)

    # ood_scale must have 0% P-equivalence overlap with hard train and across val/test.
    ood_scale_val_p = {r["p_equiv_hash"] for r in rows["val"] if r["tier"] == "ood_scale"}
    ood_scale_test_p = {r["p_equiv_hash"] for r in rows["test"] if r["tier"] == "ood_scale"}
    assert ood_scale_val_p and ood_scale_test_p
    assert hard_train_p.isdisjoint(ood_scale_val_p | ood_scale_test_p)
    assert ood_scale_val_p.isdisjoint(ood_scale_test_p)

    # ood_noisy must have 0% overlap with medium train.
    medium_train_h = {r["canonical_hash"] for r in rows["train"] if r["tier"] == "medium"}
    ood_noisy_h = {
        r["canonical_hash"]
        for split in ("val", "test")
        for r in rows[split]
        if r["tier"] == "ood_noisy"
    }
    assert medium_train_h and ood_noisy_h
    assert medium_train_h.isdisjoint(ood_noisy_h)

    # OOD tiers must never appear in train.
    assert {r["tier"] for r in rows["train"]}.isdisjoint({"ood_scale", "ood_noisy", "ood_mod_law"})

    # Partitioning invariants: Easy exact 42/9/9 split of 60 functions.
    easy_parts = _easy_canonical_partitions()
    assert len(easy_parts["train"]) == 42
    assert len(easy_parts["val"]) == 9
    assert len(easy_parts["test"]) == 9
    assert easy_parts["train"].isdisjoint(easy_parts["val"] | easy_parts["test"])
    assert easy_parts["val"].isdisjoint(easy_parts["test"])

    # Verify _in_partition assigns every hash to at most one split.
    for tier in ("medium", "hard", "ood_scale", "ood_noisy", "ood_mod_law"):
        for idx in range(50):
            h_can = f"can_{tier}_{idx}"
            h_peq = f"peq_{tier}_{idx}"
            assigned = [s for s in ("train", "val", "test") if _in_partition(tier, s, h_can, h_peq)]
            assert len(assigned) <= 1

    # Verify manifest.json is valid JSON matching returned manifest.
    disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest == manifest


def test_verify_zero_leakage_detects_overlap() -> None:
    """verify_zero_leakage must raise AssertionError on any canonical or P-equiv overlap."""
    bad_rows = {
        "train": [{"tier": "medium", "canonical_hash": "dup", "p_equiv_hash": "p1"}],
        "val": [{"tier": "medium", "canonical_hash": "dup", "p_equiv_hash": "p2"}],
        "test": [],
    }
    with pytest.raises(AssertionError):
        verify_zero_leakage(bad_rows)

    bad_hard_p = {
        "train": [{"tier": "hard", "canonical_hash": "c1", "p_equiv_hash": "same_p"}],
        "val": [],
        "test": [{"tier": "hard", "canonical_hash": "c2", "p_equiv_hash": "same_p"}],
    }
    with pytest.raises(AssertionError):
        verify_zero_leakage(bad_hard_p)

    bad_ood_scale_hard_p = {
        "train": [{"tier": "hard", "canonical_hash": "c1", "p_equiv_hash": "same_p"}],
        "val": [{"tier": "ood_scale", "canonical_hash": "c2", "p_equiv_hash": "same_p"}],
        "test": [],
    }
    with pytest.raises(AssertionError):
        verify_zero_leakage(bad_ood_scale_hard_p)

    bad_ood_scale_val_test_p = {
        "train": [],
        "val": [{"tier": "ood_scale", "canonical_hash": "c1", "p_equiv_hash": "same_p"}],
        "test": [{"tier": "ood_scale", "canonical_hash": "c2", "p_equiv_hash": "same_p"}],
    }
    with pytest.raises(AssertionError):
        verify_zero_leakage(bad_ood_scale_val_test_p)


@pytest.mark.parametrize("tier_name", ["easy", "medium", "hard", "ood_scale", "ood_noisy"])
def test_non_degeneracy(tier_name: str) -> None:
    """All generated circuits across all tiers must have exact support and valid balance."""
    cfg: TierConfig = TIER_CONFIGS[tier_name]
    for idx in range(30):
        seed = deterministic_seed("test", tier_name, idx)
        circuit = generate_circuit(cfg, seed=seed, instance_id=f"{tier_name}_{idx}")

        parse_boolean_expr(circuit.expr, cfg.n_vars)
        bits = eval_expr_bits(circuit.expr, cfg.n_vars)
        assert bits_to_hex(bits) == circuit.bits_hex

        bal = output_balance(bits, cfg.n_vars)
        assert bal == pytest.approx(circuit.balance)
        assert 0.0 < bal < 1.0
        assert cfg.balance_min <= bal <= cfg.balance_max

        infs = all_influences(bits, cfg.n_vars)
        act = active_variables(bits, cfg.n_vars)
        assert act == list(circuit.active_vars)
        assert len(act) == cfg.k_active
        for var_idx in range(cfg.n_vars):
            if var_idx in circuit.active_vars:
                assert infs[var_idx] > 0.0
            else:
                assert infs[var_idx] == 0.0


def test_fallback_synthesis_produces_valid_circuit() -> None:
    """When tree sampling budget is 0, subtable_to_expr fallback still produces valid circuits."""
    for tier_name in ("easy", "medium", "hard", "ood_scale"):
        cfg = TIER_CONFIGS[tier_name]
        circuit = generate_circuit(cfg, seed=12345, instance_id=f"fb_{tier_name}", max_attempts=0)
        parse_boolean_expr(circuit.expr, cfg.n_vars)
        bits = eval_expr_bits(circuit.expr, cfg.n_vars)
        assert active_variables(bits, cfg.n_vars) == list(circuit.active_vars)
        assert cfg.balance_min <= output_balance(bits, cfg.n_vars) <= cfg.balance_max
