"""Paired rotation exploration screen and PPO comparison on the wrench task."""
import json
import math
import os
import sys
import traceback
import time
from pathlib import Path

import numpy as np
import torch

from foresight.backends import WrenchDP
from foresight.core import Phase, atomic_bytes, load_weights, save_json, save_weights
from foresight.parallel import ActorPool, Collector, parallel_banks
from foresight.pipeline import agent, vision
from foresight.ppo import fit
from foresight.rotation_batches import RotationBatches
sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
from evaluate_saved_rotate import restored, serialized

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "runs/wrench_dp_parallel_launch"
OUT = ROOT / "runs/rotation_exploration"
STATUS_DIR = OUT
CFG = json.loads((ORIGINAL / "experiment.json").read_text())["config"]
PHASE = Phase.ROTATE
WORKERS = 4
BUDGET = 120
EVAL_SEED = 9_940_000
DEVICE = "cuda:0"


def read(path):
    return json.loads(path.read_text())


def status(stage, **details):
    save_json(STATUS_DIR / "status.json", dict(stage=stage, pid=os.getpid(), **details))
    print(stage, details, flush=True)


def screen(c):
    path = OUT / "screen.json"
    old = read(ORIGINAL / "rotate/regression_diagnosis_0120.json")
    seeds = old["seeds"]
    bank = dict(load_weights(ORIGINAL / "rotate/heldout_rotation_bank_100.pt"))
    rows = read(path) if path.exists() else {}
    # Same DP and per-step exploration RNG streams as the existing 0 and 1 controls.
    for divisor in (8, 4, 2, 16, 20):
        key = str(divisor)
        if divisor >= 16 and sum(v["success"] >= 8 for v in rows.values()) >= 2:
            break
        if key in rows:
            continue
        status("screen", divisor=divisor)
        cases = []
        for j in range(0, len(seeds), WORKERS):
            chunk = seeds[j:j + WORKERS]
            ids = list(range(len(chunk)))
            noise = [np.random.default_rng(s + 15_000_000) for s in chunk]
            rngs = [np.random.default_rng(s) for s in chunk]

            def explore(live, base, policy):
                eps = np.stack([noise[i].normal(size=7) for i in live]).astype(np.float32)
                return np.clip(base + CFG["alpha"] * np.tanh(eps * (math.exp(-2) / divisor)), -1, 1)

            c.cmd("restore", ids, [(restored(bank[s]), s) for s in chunk])
            diag = {}
            c.wave(PHASE, ids, rngs, CFG["alpha"], action_hook=explore, diagnostic=diag)
            cases.extend(dict(seed=s, **diag[i]) for i, s in enumerate(chunk))
        rows[key] = dict(std=math.exp(-2) / divisor, cases=cases,
                         success=sum(r["status"] == "success" for r in cases))
        save_json(path, rows)
    ordered = sorted((int(k) for k in rows if rows[k]["success"] >= 8),
                     key=lambda k: (-rows[str(k)]["success"], k))
    selected = ordered[:2]
    save_json(OUT / "selection.json", dict(selected_divisors=selected, seeds=seeds,
              minimum_success=8, original_success=old["modes"]["initial_noise_only"]["success"],
              dp_success=old["modes"]["base"]["success"], per_arm_iterations=BUDGET))
    return selected


def train_segment(c, enc, training_bank, divisor=None):
    warm = divisor is None
    label = "shared_warmup" if warm else f"one_over_{divisor}"
    folder = OUT / label
    start = 0 if warm else CFG["critic_warmup"]
    end = CFG["critic_warmup"] if warm else BUDGET
    checkpoint = folder / "latest.pt"
    torch.manual_seed(CFG["seed"])
    model = agent(CFG, enc, DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["ppo_lr"])
    if checkpoint.exists() or not warm:
        payload = load_weights(checkpoint if checkpoint.exists() else OUT / "shared_warmup/latest.pt")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = payload["iteration"]
        if checkpoint.exists() and payload.get("divisor") != divisor:
            raise ValueError(f"Checkpoint belongs to a different arm: {checkpoint}")
        if not checkpoint.exists() and (start != CFG["critic_warmup"] or payload.get("divisor") is not None):
            raise ValueError("Expected the completed shared warmup checkpoint")
        if not checkpoint.exists():
            with torch.no_grad():
                model.log_std.fill_(-2 - math.log(divisor))
            expected = math.exp(-2) / divisor
            value = model.distribution(torch.zeros_like(model.log_std)).scale.detach()
            if not torch.allclose(value, torch.full_like(value, expected)):
                raise ValueError(f"Exploration would be clipped for divisor {divisor}")
        del payload
    count = CFG["train_episodes_per_update"]
    for iteration in range(start + 1, end + 1):
        status("training", arm=label, iteration=iteration, end=end)
        # Reset and rollout seeds are matched across arms even if trajectories
        # have different lengths or PPO shuffles different numbers of examples.
        rng = np.random.default_rng([CFG["seed"], int(PHASE), iteration])
        specs = []
        for _ in range(count):
            _, snap = training_bank[int(rng.integers(len(training_bank)))]
            restore_seed, rollout_seed = rng.integers(1, 2**31 - 1, size=2)
            specs.append(("restore", (snap, int(restore_seed)), np.random.default_rng(rollout_seed)))
        model.eval()
        proof = OUT / "pipeline_speed.json"
        comparison = read(proof) if proof.exists() else {}
        stage = "warmup" if warm else "joint"
        mode = comparison.get("selected", {}).get(stage, "standard")
        local = getattr(c, "validated_local", None)
        if local:
            variant = local["selected"][stage]
            c.active_lanes = 2 if variant == "two_lanes" and c.second is not None else 1
            lanes = [c] + ([c.second] if c.second is not None else [])
            for lane in lanes:
                lane.base.graph_sizes = frozenset(local["dp_sizes"] if variant != "reference" else [])
                lane.encoder_graph_sizes = frozenset(local["encoder_sizes"] if variant != "reference" else [])
        collection_start = time.monotonic()
        last_reported = 0
        def report(done):
            nonlocal last_reported
            if done // 32 != last_reported // 32 or done == count:
                save_json(folder / "progress.json", dict(iteration=iteration, episodes=done, total=count,
                          collector=mode, workers=c.workers, lanes=getattr(c,"active_lanes",1)))
                last_reported = done

        episodes = c.collect(PHASE, specs, CFG["alpha"], agent=model, encoder=enc,
                             warmup=warm, stochastic=not warm, collect=True, progress=report,
                             overlap=mode in ("overlap", "refill"), refill=mode=="refill")
        collection_seconds = time.monotonic() - collection_start
        model.train()
        update_rng = np.random.default_rng([CFG["seed"], 401, iteration])
        update_start = time.monotonic()
        loss = fit(model, optimizer, episodes, CFG, update_rng, warmup=warm)
        metrics = dict(iteration=iteration, collection_seconds=collection_seconds,
                       update_seconds=time.monotonic()-update_start, transitions=sum(len(t.features) for t in episodes),
                       collector=mode, workers=c.workers, lanes=getattr(c,"active_lanes",1),
                       success=sum(t.success for t in episodes),
                       episodes=len(episodes), loss=loss, log_std=model.log_std.detach().cpu().tolist())
        del episodes
        if iteration % CFG["checkpoint_every"] == 0 or iteration == end:
            save_weights(checkpoint, dict(iteration=iteration, model=model.state_dict(),
                                          optimizer=optimizer.state_dict(), divisor=divisor))
            if not warm and iteration % 10 == 0:
                milestone = folder / "milestones" / f"{iteration:04d}" / "checkpoint.pt"
                if not milestone.exists():
                    atomic_bytes(milestone, checkpoint.read_bytes())
        save_json(folder / "updates" / f"{iteration:04}.json", metrics)
    return model.eval()


def evaluate(c, bank, label, model=None, enc=None):
    out = OUT / f"evaluation_{label}.json"
    rows = read(out)["rows"] if out.exists() else []
    assert [r["seed"] for r in rows] == [s for s, _ in bank[:len(rows)]]
    for offset in range(len(rows), len(bank), c.workers):
        part = bank[offset:offset + c.workers]
        specs = [("restore", (snap, seed), np.random.default_rng(seed)) for seed, snap in part]
        results = c.collect(PHASE, specs, CFG["alpha"], agent=model, encoder=enc, stochastic=False)
        rows.extend(dict(seed=s, success=t.success) for (s, _), t in zip(part, results))
        save_json(out, dict(rows=rows, success=sum(r["success"] for r in rows), scenes=len(rows)))
    return rows


def run(only=None):
    selected = read(OUT / "selection.json")["selected_divisors"]
    if len(selected) != 2:
        status("screen_finished", reason="fewer_than_two_scales_retained_8_of_10", selected=selected)
        return
    if only is not None:
        if only not in selected:raise ValueError(f"Unknown arm {only}")
        selected = [only]
        for name in ("shared_warmup/latest.pt", "evaluation_starts.pt", "evaluation_dp.json"):
            if not (OUT / name).is_file():raise FileNotFoundError(OUT / name)
    train_raw = load_weights(ORIGINAL / "start_banks.pt")[str(int(PHASE))]
    training_bank = [(s, restored(raw)) for s, raw in train_raw]
    assert len(training_bank) == CFG["start_bank"]
    screened = set(read(OUT / "selection.json")["seeds"])
    torch.set_num_threads(1)
    settings = OUT / "worker_settings.json"
    workers = int(read(settings)["workers"]) if settings.exists() else WORKERS
    proof = OUT / "ppo_cache_speed.json"
    if proof.exists():
        speed = read(proof)
        CFG["cache_ppo_sequences"] = bool(speed["same_joint_update"] and speed["same_warmup_update"] and speed["use_cache"])
    final_path = OUT / "local_final_speed.json"
    local = read(final_path) if final_path.exists() else {}
    local = local if local.get("selected") and workers == 10 else {}
    lanes = 2 if "two_lanes" in local.get("selected", {}).values() else 1
    if only is not None:
        lanes = 1
        if local:
            local = {**local, "selected": {stage: ("one_lane" if mode == "two_lanes" else mode)
                    for stage, mode in local["selected"].items()}}
    if local:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:10])
    pool = ActorPool(CFG, workers*lanes)
    c = None
    try:
        c = RotationBatches(pool, WrenchDP(CFG).to(DEVICE), workers, lanes)
        enc = vision(CFG).to(DEVICE).eval().requires_grad_(False)
        if local:
            c.validated_local = local
            if any(k != "reference" for k in local["selected"].values()):
                c.prime(training_bank, enc, local["dp_sizes"], local["encoder_sizes"])
        save_json(STATUS_DIR / "active_workers.json", dict(workers=workers, environments=workers*lanes,
                  pid=os.getpid(), stage_settings=local.get("selected", {}),
                  dp_graph_widths=sorted(k for k,g in c.base.action_graphs.items() if g is not None),
                  encoder_graph_widths=sorted(k[1] for k,g in c.encoder_graphs.items() if g is not None),
                  cpu_affinity=sorted(os.sched_getaffinity(0)),
                  cache_ppo_sequences=CFG.get("cache_ppo_sequences", False)))
        if only is None:train_segment(c, enc, training_bank)
        bank_file = OUT / "evaluation_starts.pt"
        if not bank_file.exists():
            status("preparing_independent_evaluation", scenes=100)
            bank = parallel_banks(c, CFG, np.random.default_rng(EVAL_SEED),
                                  base_seed=EVAL_SEED, goal=100)[PHASE]
            save_weights(bank_file, [(s, serialized(snap)) for s, snap in bank])
        bank = [(s, restored(raw)) for s, raw in load_weights(bank_file)]
        seeds = {s for s, _ in bank}
        assert len(seeds) == len(bank) == 100 and seeds.isdisjoint(screened)
        assert seeds.isdisjoint(s for s, _ in training_bank)
        if only is None:
            status("evaluating_dp", total=100)
            base = evaluate(c, bank, "dp")
        else:
            base = read(OUT / "evaluation_dp.json")["rows"]
            if [r["seed"] for r in base] != [seed for seed,_ in bank]:
                raise ValueError("Incomplete or mismatched frozen-DP reference")
        results = {}
        for divisor in selected:
            model = train_segment(c, enc, training_bank, divisor)
            label = f"one_over_{divisor}"
            status("evaluating", arm=label, iteration=BUDGET, scenes=100)
            scores = evaluate(c, bank, label, model, enc)
            assert len(scores) == 100 and [r["seed"] for r in scores] == [r["seed"] for r in base]
            results[label] = dict(success=sum(r["success"] for r in scores),
                rescued=sum(r["success"] and not b["success"] for r, b in zip(scores, base)),
                lost=sum(not r["success"] and b["success"] for r, b in zip(scores, base)))
            save_json(STATUS_DIR / "comparison.json", dict(dp=sum(r["success"] for r in base),
                                                    scenes=100, iterations=BUDGET, arms=results))
        status("complete", results=results)
    finally:
        if c is not None:c.close()
        pool.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=int, choices=(4,8))
    args = parser.parse_args()
    if args.arm is not None:
        STATUS_DIR = OUT / f"one_over_{args.arm}"
        STATUS_DIR.mkdir(exist_ok=True)
        import fcntl
        lock = (Path("/tmp") / f"wrench_rotation_exploration_arm_{args.arm}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        run(args.arm)
    except BaseException:
        status("failed", error=traceback.format_exc())
        raise
