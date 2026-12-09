"""Verify archived T-STAR evidence without running a new experiment."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATURAL = ROOT / "evidence" / "natural_handoff"
SEEDS = (123, 456, 789)
BEFORE = b"reward_tstar = agent.predict_tstar_reward(ob, next_subtask)"
AFTER = b"reward_tstar = agent.predict_tstar_reward(ob_next, next_subtask)"
ADAPTED_SHA256 = "ea2726e89ea4ea7f44591578192919870f321f605cf253ded236ff8898234af4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(upstream):
    patch = (ROOT / "tsr_post_transition.patch").read_bytes().splitlines()
    assert [line[1:].strip() for line in patch if line.startswith(b"-")][1:] == [BEFORE] * 2
    assert [line[1:].strip() for line in patch if line.startswith(b"+")][1:] == [AFTER] * 2
    if upstream is not None:
        name = "policy_sequencing_rollout.py"
        source = (upstream / name).read_bytes()
        manifest = read_json(ROOT / "evidence" / "source_manifest.json")
        assert hashlib.sha256(source).hexdigest() == manifest["source_sha256"][name]
        assert source.count(BEFORE) == 2
        assert hashlib.sha256(source.replace(BEFORE, AFTER)).hexdigest() == ADAPTED_SHA256

    counts = Counter()
    scene_seeds = {}
    for seed in SEEDS:
        config = read_json(NATURAL / f"config_seed{seed}.json")
        assert config["ps_use_tstar"] is True
        assert config["ps_tstar_reward_type"] == "amp"
        assert config["gail_rl_algo"] == "ppo" and config["ps_rl_algo"] == "gail"
        scene_seeds[seed] = set()
    with (NATURAL / "main_results.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            seed = int(row["training_seed"])
            scene = int(row["scene_seed"])
            assert scene not in scene_seeds[seed]
            scene_seeds[seed].add(scene)
            assert row["Insert_success"] == "True"
            wins = int(row["Rotate_wins_30"])
            assert 0 <= wins <= 30 and abs(float(row["Rotate_q30"]) - wins / 30) < 1e-12
            counts[seed] += wins
    for seed in SEEDS:
        assert scene_seeds[seed] == set(range(700000, 700200))
        print(f"Seed {seed}: 200 scenes, {counts[seed]}/6000 successes ({counts[seed] / 6000:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Pinned official skill-chaining source directory")
    verify(parser.parse_args().upstream)
