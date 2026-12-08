"""Zero-leakage deterministic Parquet dataset builder for BoolLab and ModLaw."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mini_scientist.core.generator import (
    TIER_CONFIGS,
    deterministic_seed,
    generate_circuit,
)
from mini_scientist.core.mod_law import generate_mod_law
from mini_scientist.core.truth_table import (
    active_variables,
    canonical_hash,
    eval_expr_bits,
    output_balance,
    subtable_to_expr,
)

SPLITS: tuple[str, ...] = ("train", "val", "test")
TIERS: tuple[str, ...] = (
    "easy",
    "medium",
    "hard",
    "ood_scale",
    "ood_noisy",
    "ood_mod_law",
)

PRESET_COUNTS: dict[str, dict[str, dict[str, int]]] = {
    "full": {
        "easy": {"train": 4000, "val": 250, "test": 250},
        "medium": {"train": 6000, "val": 250, "test": 250},
        "hard": {"train": 6000, "val": 250, "test": 250},
        "ood_scale": {"train": 0, "val": 250, "test": 250},
        "ood_noisy": {"train": 0, "val": 250, "test": 250},
        "ood_mod_law": {"train": 0, "val": 250, "test": 250},
    },
    "unique_capped": {
        "easy": {"train": 4000, "val": 250, "test": 250},
        "medium": {"train": 6000, "val": 250, "test": 250},
        "hard": {"train": 6000, "val": 250, "test": 250},
        "ood_scale": {"train": 0, "val": 250, "test": 250},
        "ood_noisy": {"train": 0, "val": 250, "test": 250},
        "ood_mod_law": {"train": 0, "val": 250, "test": 250},
    },
    "smoke": {
        "easy": {"train": 40, "val": 9, "test": 9},
        "medium": {"train": 80, "val": 20, "test": 20},
        "hard": {"train": 80, "val": 20, "test": 20},
        "ood_scale": {"train": 0, "val": 20, "test": 20},
        "ood_noisy": {"train": 0, "val": 20, "test": 20},
        "ood_mod_law": {"train": 0, "val": 20, "test": 20},
    },
}

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("instance_id", pa.string()),
        pa.field("split", pa.string()),
        pa.field("tier", pa.string()),
        pa.field("domain", pa.string()),
        pa.field("n_vars", pa.int32()),
        pa.field("k_active", pa.int32()),
        pa.field("budget", pa.int32()),
        pa.field("noise_rate", pa.float64()),
        pa.field("modulus", pa.int32()),
        pa.field("gt_expr", pa.string()),
        pa.field("gt_bits_hex", pa.string()),
        pa.field("canonical_hash", pa.string()),
        pa.field("p_equiv_hash", pa.string()),
        pa.field("active_vars", pa.list_(pa.int32())),
        pa.field("balance", pa.float64()),
        pa.field("seed", pa.int64()),
    ]
)


def _hash_bucket(key: str, modulo: int) -> int:
    """Deterministically map a hash string into ``[0, modulo)``."""
    digest = hashlib.blake2b(key.encode()).digest()[:4]
    return int.from_bytes(digest, "little") % modulo


@lru_cache(maxsize=1)
def _easy_canonical_partitions() -> dict[str, frozenset[str]]:
    """Enumerate all 60 non-degenerate Easy (n=4, k=2) tables and partition 42/9/9."""
    cfg = TIER_CONFIGS["easy"]
    found: set[str] = set()
    n_sub = 1 << (1 << cfg.k_active)

    for vars_pair in combinations(range(cfg.n_vars), cfg.k_active):
        for sub_bits in range(n_sub):
            expr = subtable_to_expr(sub_bits, vars_pair)
            bits = eval_expr_bits(expr, cfg.n_vars)
            bal = output_balance(bits, cfg.n_vars)
            if not (0.0 < bal < 1.0) or not (cfg.balance_min <= bal <= cfg.balance_max):
                continue
            if active_variables(bits, cfg.n_vars) != list(vars_pair):
                continue
            found.add(canonical_hash(bits, cfg.n_vars))

    ordered = sorted(found)
    if len(ordered) != 60:
        raise RuntimeError(f"Expected 60 non-degenerate Easy tables, found {len(ordered)}")

    part_seed = int.from_bytes(hashlib.blake2b(b"partition:easy", digest_size=8).digest(), "little")
    rng = random.Random(part_seed)
    rng.shuffle(ordered)

    return {
        "train": frozenset(ordered[:42]),
        "val": frozenset(ordered[42:51]),
        "test": frozenset(ordered[51:60]),
    }


def _in_partition(tier: str, split: str, cand_canonical: str, cand_p_equiv: str) -> bool:
    """Return True iff the candidate belongs to the reserved zero-leakage partition."""
    if tier == "easy":
        return cand_canonical in _easy_canonical_partitions()[split]

    if tier == "medium":
        bucket = _hash_bucket(cand_canonical, 10)
        if split == "train":
            return bucket < 8
        if split == "val":
            return bucket == 8
        if split == "test":
            return bucket == 9
        return False

    if tier == "ood_noisy":
        bucket = _hash_bucket(cand_canonical, 10)
        if split == "val":
            return bucket == 8
        if split == "test":
            return bucket == 9
        return False

    if tier == "hard":
        bucket = _hash_bucket(cand_p_equiv, 10)
        if split == "train":
            return bucket < 8
        if split == "val":
            return bucket == 8
        if split == "test":
            return bucket == 9
        return False

    if tier == "ood_scale":
        bucket = _hash_bucket(cand_p_equiv, 10)
        if split == "val":
            return bucket == 8
        if split == "test":
            return bucket == 9
        return False

    if tier == "ood_mod_law":
        bucket = _hash_bucket(cand_canonical, 2)
        if split == "val":
            return bucket == 0
        if split == "test":
            return bucket == 1
        return False

    raise ValueError(f"Unknown tier: {tier!r}")


def _make_bool_row(split: str, tier: str, cand_idx: int, seed: int) -> dict[str, Any]:
    cfg = TIER_CONFIGS[tier]
    circuit = generate_circuit(cfg, seed=seed, instance_id=f"{split}_{tier}_cand{cand_idx}")
    return {
        "instance_id": circuit.instance_id,
        "split": split,
        "tier": tier,
        "domain": "bool_lab",
        "n_vars": circuit.n_vars,
        "k_active": circuit.k_active,
        "budget": circuit.budget,
        "noise_rate": circuit.noise_rate,
        "modulus": 0,
        "gt_expr": circuit.expr,
        "gt_bits_hex": circuit.bits_hex,
        "canonical_hash": circuit.canonical_hash,
        "p_equiv_hash": circuit.p_equiv_hash,
        "active_vars": list(circuit.active_vars),
        "balance": circuit.balance,
        "seed": seed,
    }


def _make_mod_law_row(split: str, tier: str, cand_idx: int, seed: int) -> dict[str, Any]:
    k_active = 2 + (cand_idx % 2)
    inst = generate_mod_law(
        n_vars=4,
        k_active=k_active,
        modulus=5,
        max_degree=2,
        budget=16,
        noise_rate=0.0,
        seed=seed,
        instance_id=f"{split}_{tier}_cand{cand_idx}",
    )
    return {
        "instance_id": inst.instance_id,
        "split": split,
        "tier": tier,
        "domain": "mod_law",
        "n_vars": inst.n_vars,
        "k_active": inst.k_active,
        "budget": inst.budget,
        "noise_rate": inst.noise_rate,
        "modulus": inst.modulus,
        "gt_expr": inst.expr,
        "gt_bits_hex": inst.table_hex,
        "canonical_hash": inst.canonical_hash,
        "p_equiv_hash": "",
        "active_vars": list(inst.active_vars),
        "balance": 0.0,
        "seed": seed,
    }


def _collect_tier_split(
    tier: str,
    split: str,
    target: int,
    preset: str,
    seed_offset: int,
) -> list[dict[str, Any]]:
    """Collect ``target`` (or unique-capped) rows for ``(tier, split)``."""
    if target <= 0:
        return []

    row_fn: Callable[[str, str, int, int], dict[str, Any]] = (
        _make_mod_law_row if tier == "ood_mod_law" else _make_bool_row
    )
    unique_only = preset in ("unique_capped", "smoke")

    easy_pool_size = len(_easy_canonical_partitions()[split]) if tier == "easy" else None
    unique_target = min(target, easy_pool_size) if easy_pool_size is not None else target

    max_consecutive_dups = 1500 if unique_only else 350
    max_attempts = max(target * 25, 30000)

    unique_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_expr_pairs: set[tuple[str, str]] = set()
    distinct_expr_overflow: list[dict[str, Any]] = []
    repeat_expr_overflow: list[dict[str, Any]] = []

    consecutive_dups = 0
    cand_idx = 0

    while len(unique_rows) < unique_target and cand_idx < max_attempts:
        seed = deterministic_seed(split, tier, cand_idx + seed_offset) & 0x7FFFFFFFFFFFFFFF
        row = row_fn(split, tier, cand_idx, seed)
        cand_idx += 1

        if not _in_partition(tier, split, row["canonical_hash"], row["p_equiv_hash"]):
            continue

        ch = row["canonical_hash"]
        if ch not in seen_hashes:
            seen_hashes.add(ch)
            seen_expr_pairs.add((ch, row["gt_expr"]))
            unique_rows.append(row)
            consecutive_dups = 0
        else:
            consecutive_dups += 1
            if not unique_only:
                pair = (ch, row["gt_expr"])
                if pair not in seen_expr_pairs:
                    seen_expr_pairs.add(pair)
                    distinct_expr_overflow.append(row)
                else:
                    repeat_expr_overflow.append(row)
            # Only exit early on duplicate saturation when we are NOT waiting for Easy's
            # small exact universe (42 / 9 / 9), which always terminates quickly.
            if easy_pool_size is None and consecutive_dups >= max_consecutive_dups:
                break

    if unique_only:
        selected = unique_rows[:target]
    else:
        selected = list(unique_rows)
        needed = target - len(selected)
        if needed > 0 and distinct_expr_overflow:
            take = distinct_expr_overflow[:needed]
            selected.extend(take)
            needed -= len(take)
        if needed > 0 and repeat_expr_overflow:
            take = repeat_expr_overflow[:needed]
            selected.extend(take)
            needed -= len(take)
        while len(selected) < target:
            seed = deterministic_seed(split, tier, cand_idx + seed_offset) & 0x7FFFFFFFFFFFFFFF
            row = row_fn(split, tier, cand_idx, seed)
            cand_idx += 1
            if _in_partition(tier, split, row["canonical_hash"], row["p_equiv_hash"]):
                selected.append(row)

    for idx, row in enumerate(selected):
        row["instance_id"] = f"{split}_{tier}_{idx:05d}"

    return selected


def verify_zero_leakage(split_rows: dict[str, list[dict[str, Any]]]) -> dict[str, bool]:
    """Assert zero canonical and P-equivalence leakage across splits."""
    train_hashes = {r["canonical_hash"] for r in split_rows["train"]}
    val_hashes = {r["canonical_hash"] for r in split_rows["val"]}
    test_hashes = {r["canonical_hash"] for r in split_rows["test"]}

    assert train_hashes.isdisjoint(val_hashes | test_hashes), (
        f"Canonical hash leakage from train into val/test: "
        f"{len(train_hashes & (val_hashes | test_hashes))} overlapping hashes"
    )
    assert val_hashes.isdisjoint(test_hashes), (
        f"Canonical hash leakage between val and test: "
        f"{len(val_hashes & test_hashes)} overlapping hashes"
    )

    hard_train_p = {r["p_equiv_hash"] for r in split_rows["train"] if r["tier"] == "hard"}
    hard_val_p = {r["p_equiv_hash"] for r in split_rows["val"] if r["tier"] == "hard"}
    hard_test_p = {r["p_equiv_hash"] for r in split_rows["test"] if r["tier"] == "hard"}
    assert hard_train_p.isdisjoint(hard_val_p | hard_test_p), (
        "Hard tier p_equiv_hash leakage from train into val/test"
    )
    assert hard_val_p.isdisjoint(hard_test_p), (
        "Hard tier p_equiv_hash leakage between val and test"
    )

    ood_scale_val_p = {r["p_equiv_hash"] for r in split_rows["val"] if r["tier"] == "ood_scale"}
    ood_scale_test_p = {r["p_equiv_hash"] for r in split_rows["test"] if r["tier"] == "ood_scale"}
    assert hard_train_p.isdisjoint(ood_scale_val_p | ood_scale_test_p), (
        "ood_scale p_equiv_hash leakage into hard train"
    )
    assert ood_scale_val_p.isdisjoint(ood_scale_test_p), (
        "ood_scale tier p_equiv_hash leakage between val and test"
    )

    med_train_h = {r["canonical_hash"] for r in split_rows["train"] if r["tier"] == "medium"}
    ood_noisy_h = {
        r["canonical_hash"]
        for split in ("val", "test")
        for r in split_rows[split]
        if r["tier"] == "ood_noisy"
    }
    assert med_train_h.isdisjoint(ood_noisy_h), (
        "ood_noisy canonical_hash leakage into medium train"
    )

    return {
        "train_vs_val_test_disjoint": True,
        "val_vs_test_disjoint": True,
        "hard_p_equiv_disjoint": True,
        "ood_scale_vs_hard_train_p_equiv_disjoint": True,
        "ood_noisy_vs_medium_train_disjoint": True,
    }


def _rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    if not rows:
        empty_cols: dict[str, list[Any]] = {name: [] for name in PARQUET_SCHEMA.names}
        return pa.Table.from_pydict(empty_cols, schema=PARQUET_SCHEMA)
    cols: dict[str, list[Any]] = {name: [r[name] for r in rows] for name in PARQUET_SCHEMA.names}
    return pa.Table.from_pydict(cols, schema=PARQUET_SCHEMA)


def build_datasets(
    output_dir: Path,
    preset: str = "unique_capped",
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Build deterministic zero-leakage Parquet splits and ``manifest.json``."""
    if preset not in PRESET_COUNTS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(PRESET_COUNTS)}")

    targets = PRESET_COUNTS[preset]
    split_rows: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    for split in SPLITS:
        for tier in TIERS:
            target = targets[tier][split]
            rows = _collect_tier_split(
                tier=tier,
                split=split,
                target=target,
                preset=preset,
                seed_offset=seed_offset,
            )
            split_rows[split].extend(rows)
            counts[split][tier] = len(rows)

    leakage_checks = verify_zero_leakage(split_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        table = _rows_to_table(split_rows[split])
        pq.write_table(table, output_dir / f"{split}.parquet")

    manifest: dict[str, Any] = {
        "preset": preset,
        "seed_offset": seed_offset,
        "counts": counts,
        "totals": {split: len(split_rows[split]) for split in SPLITS},
        "unique_canonical_hashes": {
            split: len({r["canonical_hash"] for r in split_rows[split]}) for split in SPLITS
        },
        "leakage_checks": leakage_checks,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for building BoolLab/ModLaw Parquet datasets."""
    parser = argparse.ArgumentParser(description="Build zero-leakage BoolLab & ModLaw datasets.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/default"),
        help="Directory where train/val/test.parquet and manifest.json will be written.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_COUNTS),
        default="unique_capped",
        help="Dataset size preset: full, unique_capped, or smoke.",
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Deterministic integer offset added to candidate indices.",
    )
    args = parser.parse_args(argv)
    manifest = build_datasets(
        output_dir=args.output_dir,
        preset=args.preset,
        seed_offset=args.seed_offset,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
