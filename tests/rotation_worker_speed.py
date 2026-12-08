"""Compare rollout throughput on identical short prefixes of saved MuJoCo rotations."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rotation_exploration as e


def main():
    e.torch.set_num_threads(1)
    pool = e.ActorPool({**e.CFG, "horizons": [160, 200, 24]}, 10)
    try:
        c = e.Collector(pool, e.WrenchDP(e.CFG).to(e.DEVICE), 10, 10)
        enc = e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        e.torch.manual_seed(e.CFG["seed"])
        model = e.agent(e.CFG, enc, e.DEVICE).eval()
        raw = e.load_weights(e.ORIGINAL / "start_banks.pt")[str(int(e.PHASE))]
        bank = [(s, e.restored(v)) for s, v in raw[:40]]
        assert all(v.ticks == 0 for _, v in bank)

        def run(width):
            c.workers = c.max_batch = width
            specs = [("restore", (snap, s), e.np.random.default_rng(s)) for s, snap in bank]
            e.torch.cuda.synchronize()
            start = time.monotonic()
            counts = []
            for j in range(0, len(specs), width):
                batch = c.collect(e.PHASE, specs[j:j+width], e.CFG["alpha"], agent=model, encoder=enc,
                                  warmup=True, collect=True)
                counts.extend(len(ep.features) for ep in batch)
            e.torch.cuda.synchronize()
            seconds = time.monotonic() - start
            return dict(seconds=seconds, control_steps=sum(counts), steps_per_second=sum(counts)/seconds,
                        per_scene_steps=counts)

        # Precreate each camera/size combination used by the timed replays.
        for size in sorted({snap.size for _, snap in bank}):
            s, snap = next(pair for pair in bank if pair[1].size == size)
            ids = list(range(10))
            c.cmd("restore", ids, [(snap, s)] * 10)
            c.cmd("observe", ids)
        # Prime GPU dispatch and kernels at each batch width; exclude setup from timing.
        for width in (4, 8, 10):
            ids = list(range(width))
            c.cmd("restore", ids, [(v, s) for s, v in bank[:width]])
            obs = c.cmd("observe", ids)
            c.base.chunks(e.PHASE, obs, [e.np.random.default_rng(s) for s, _ in bank[:width]])
            with e.torch.inference_mode():
                _, feat = enc(e.torch.from_numpy(e.np.stack([o.rgb[-1] for o in obs])).to(e.DEVICE))
                model(feat.float()[:, None])
        pid = e.read(e.OUT / "status.json")["pid"]
        assert b"rotation_exploration.py" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        # Workers remain responsive. An independent failsafe resumes the learner if the probe exits abruptly.
        watchdog = subprocess.Popen([sys.executable, "-c",
            "import time,os,signal,sys,pathlib;time.sleep(120);p=int(sys.argv[1]);"
            "f=pathlib.Path(f'/proc/{p}/cmdline');"
            "os.kill(p,signal.SIGCONT) if f.exists() and b'rotation_exploration.py' in f.read_bytes().split(bytes(1)) else None",
            str(pid)], start_new_session=True)
        results = {}
        try:
            os.kill(pid, signal.SIGSTOP)
            for width in (4, 8, 10):
                result = run(width)
                results[str(width)] = result
                print(width, result["steps_per_second"], flush=True)
                e.save_json(e.OUT / "worker_speed.json", dict(seeds=[s for s,_ in bank], results=results))
        finally:
            os.kill(pid, signal.SIGCONT)
            watchdog.terminate()
            watchdog.wait()
        assert all(r["per_scene_steps"] == results["4"]["per_scene_steps"] for r in results.values())
    finally:
        pool.close()


if __name__ == "__main__":
    main()
