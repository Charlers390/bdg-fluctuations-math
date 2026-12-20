"""One-command verification runner for Paper A (CQG Mathematical Physics)."""
import argparse, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Note: cert_thm1_flat_uniform.py invokes _certify_timelike.certify() dynamically,
# and cert_thm5_small_eps_uniqueness.py --mode uniqueness invokes cert_thm3_plancherel_helper.certify() dynamically.
FAST = [
    [sys.executable, "certificates/verify_identities.py", "--fast"],
    [sys.executable, "certificates/cert_thm1_flat_uniform.py"],
    [sys.executable, "certificates/cert_thm4_crossing_negative.py"],
    [sys.executable, "certificates/cert_thm4_crossing_combine.py", "--from-logs"],
    [sys.executable, "certificates/cert_thm5_small_eps_uniqueness.py", "--mode", "uniqueness"],
    [sys.executable, "certificates/cert_thm7_curved_clt.py"],
    [sys.executable, "certificates/cert_thm8_ds4_and_gh_bounds.py"],
]
FULL_EXTRA = [
    [sys.executable, "certificates/verify_identities.py", "--full"],
    [sys.executable, "certificates/_certify_timelike.py"],
    [sys.executable, "certificates/cert_thm3_plancherel_helper.py"],
    [sys.executable, "certificates/cert_thm2_kappa1_tail.py"],
    [sys.executable, "certificates/cert_thm2_kappa1_bridge.py"],
    [sys.executable, "certificates/cert_thm2_kappa1_origin.py"],
    [sys.executable, "certificates/cert_thm3_spacelike_c2.py"],
    [sys.executable, "certificates/cert_thm4_crossing_combine.py", "--L", "95"],
    [sys.executable, "certificates/cert_thm4_crossing_combine.py", "--L", "100"],
]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fast", "full"], default="fast")
    args = ap.parse_args()
    cmds = list(FAST) + (FULL_EXTRA if args.mode == "full" else [])
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    t0 = time.perf_counter()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    # Run independent expensive finite-point certificates concurrently.
    from concurrent.futures import ThreadPoolExecutor
    def run_one(item):
        i,c=item
        print(f"[{i}/{len(cmds)}] {' '.join(c)}", flush=True)
        r = subprocess.run(c, cwd=ROOT, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-1200:], r.stderr[-1200:], flush=True)
            return r.returncode
        print(r.stdout,flush=True)
        return 0
    jobs=list(enumerate(cmds,1))
    if args.mode=="full":
        jobs=jobs[-2:]+jobs[:-2]
    with ThreadPoolExecutor(max_workers=3 if args.mode=="full" else 1) as pool:
        codes=list(pool.map(run_one,jobs))
    if any(codes):
        return 1
    dt = time.perf_counter() - t0
    print(f"ALL {len(cmds)} PAPER A CERTIFICATES PASSED ({args.mode} mode, {dt:.2f}s).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
