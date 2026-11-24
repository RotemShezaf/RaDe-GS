#!/usr/bin/env python3
"""Watchdog for the shared 1-GPU "host" allocations of the sphere ICML experiments.

plan_sphere_icml_experiments_2026-11-16.md. Our jobs run in the `all` partition and
can be PREEMPTED by the node owners' partitions (gipdeep10 was, 2026-11-16 20:35).
An interactive `srun --pty` host cannot be requeued, so this loop (login node, tmux
`icml_watchdog`) does it by hand. Every `--interval_minutes`:

  * a host whose SLURM job is gone is replaced: a new 1-GPU allocation on the node
    with the most free CPUs (repo-mounted nodes of the `all` partition only), in a
    new tmux session `icml_host_r<k>`;
  * its Huberman chain is restarted there unless its log says CHAIN DONE
    (`--skip_train` if training had already finished; otherwise FROM SCRATCH — the
    dead run's checkpoint dir is moved aside to `<dir>.preempted_<stamp>`; no
    resume, so every baseline run follows one uninterrupted recipe);
  * a sweep retry runner (run_missing_trials.py) is started there for trials that
    died with a host (`--all` once no original wandb-agent host is alive).
The loop exits when the 4 chains and the 14 sweep trials are all done.

State: geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/watchdog_state.json
(edit it to change what the watchdog believes; delete it to re-bootstrap).
The account QOS allows 4 GPUs, so there are never more than 4 hosts.
"""
from __future__ import annotations

import argparse
import getpass
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HL = ROOT / "geodesic_propagation/eval_propagation_debug/_logs_icml_hosts"
STATE = HL / "watchdog_state.json"
CKPT = ROOT / "checkpoints/sphere/mesh_multilevel_iso_log"
SWEEP_DIR = CKPT / "sweep_datasize"
# gipdeep6 is deliberately absent: its 2012 Xeons gave 24 min/epoch (2026-11-17).
ALLOWED_NODES = ["gipdeep12", "gipdeep11", "gipdeep9", "gipdeep13", "gipdeep7", "gipdeep10"]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\(B|\x0f")
CHAIN_WORKERS = 44
BOOTSTRAP = {"gen": 0, "hosts": [
    {"session": "icml_host_gipdeep9", "jobid": 120188, "node": "gipdeep9", "has_agent": True,
     "chain": ["uniform", "deep_ring4_f32c"], "chain_log": "chain_uniform_deep_ring4_f32c.log"},
    {"session": "icml_host_gipdeep10", "jobid": 120189, "node": "gipdeep10", "has_agent": False,
     "chain": ["uniform", "deep_ring3_f32c"], "chain_log": "chain_uniform_deep_ring3_f32c.log"},
    {"session": "icml_host_gipdeep11", "jobid": 120191, "node": "gipdeep11", "has_agent": True,
     "chain": ["k4", "deep_ring3_f32c"], "chain_log": "chain_k4_deep_ring3_f32c.log"},
    {"session": "icml_host_gipdeep12", "jobid": 120190, "node": "gipdeep12", "has_agent": True,
     "chain": ["k4", "deep_ring4_f32c"], "chain_log": "chain_k4_deep_ring4_f32c.log"},
]}


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def log(msg: str) -> None:
    print(f"[watchdog {time.strftime('%F %T')}] {msg}", flush=True)


def my_jobs() -> dict:
    out = {}
    for line in sh(f'squeue -u {getpass.getuser()} -h -o "%i %j %T %N"').splitlines():
        p = line.split()
        if len(p) >= 3 and p[0].isdigit():
            out[int(p[0])] = {"name": p[1], "state": p[2], "node": p[3] if len(p) > 3 else ""}
    return out


def free_nodes(avoid=()) -> list:
    """[(node, free_cpu, free_gpu)] from `snode`: nodes in `avoid` (where a host of ours was
    preempted) last, then most free CPUs first.

    `snode` colours its output whenever TERM names a real terminal — as it does inside the
    tmux session this loop runs in — and the colour codes sit between the fields. Parsed
    raw, that output matched nothing, so on 2026-11-17 the watchdog reported "no node
    available" for an hour while three nodes had free GPUs. Hence TERM=dumb + stripping."""
    rows = []
    for line in ANSI.sub("", sh("TERM=dumb snode 2>/dev/null")).splitlines():
        m = re.match(r"(\S+)\s+Used:\s*\d+\s+Free:\s*(\d+)\s+Total:\s*\d+\s+Used:\s*\d+\s+Free:\s*(\d+)", line)
        if m and m.group(1) in ALLOWED_NODES:
            rows.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return sorted(rows, key=lambda r: (r[0] in avoid, -r[1]))


def chain_text(h: dict) -> str:
    p = HL / h["chain_log"]
    return p.read_text(errors="replace") if p.exists() else ""


def sweep_done() -> int:
    return len(list(SWEEP_DIR.glob("*/TRIAL_DONE"))) if SWEEP_DIR.is_dir() else 0


def tmux_send(session: str, line: str) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, line, "Enter"])


def open_host(gen: int, live_nodes: set, min_cpus: int, max_cpus: int, avoid=()):
    """Open a new host allocation; returns (session, jobid, node, cpus) or None."""
    session = f"icml_host_r{gen}"
    for node, free_cpu, free_gpu in free_nodes(avoid):
        if free_gpu < 1 or free_cpu - 2 < min_cpus:
            continue
        cpus = min(free_cpu - 2, max_cpus)
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-x", "200", "-y", "50"])
        tmux_send(session, f"srun --nodelist={node} --gres=gpu:1 --cpus-per-task={cpus} "
                           f"--time=5-00:00:00 --job-name={session} --pty bash -l")
        jobid = None
        for _ in range(18):
            time.sleep(5)
            for jid, j in my_jobs().items():
                if j["name"] == session:
                    jobid = jid if j["state"] == "RUNNING" else None
            if jobid:
                break
        if jobid:
            tmux_send(session, f"cd {ROOT} && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat")
            time.sleep(8)
            log(f"opened {session}: job {jobid} on {node}, {cpus} CPUs"
                + (" (shares a node with another of our hosts)" if node in live_nodes else ""))
            return session, jobid, node, cpus
        for jid, j in my_jobs().items():          # did not start — clean up and try the next node
            if j["name"] == session:
                subprocess.run(["scancel", str(jid)])
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
        log(f"{node}: allocation did not start within 90 s — trying another node")
    return None


def replace_host(st: dict, h: dict, live_nodes: set, any_agent_alive: bool) -> None:
    text = chain_text(h)
    chain_done = "CHAIN DONE" in text
    train_done = "training finished" in text
    need_chain = not chain_done
    if not need_chain and sweep_done() >= 14:
        h["retired"] = True
        return
    lost = st.setdefault("preempted_nodes", [])
    if h["node"] not in lost:
        lost.append(h["node"])                      # a later replacement tries other nodes first
    got = open_host(st["gen"] + 1, live_nodes, min_cpus=16, max_cpus=64, avoid=lost)
    if got is None:
        log(f"no node available to replace {h['session']} — will retry next cycle "
            f"(free now: {free_nodes(lost)})")
        return
    st["gen"] += 1
    session, jobid, node, cpus = got
    variant, model = h["chain"]
    workers_left = cpus - 6
    if need_chain:
        name = f"sphere_iso_log_mm_80_{variant}_{model}"
        new_log = f"chain_{variant}_{model}.r{st['gen']}.log"
        extra = ""
        if train_done:
            flag = " --skip_train"
            chain_workers = 0
        else:
            flag = ""
            old = CKPT / name
            if old.is_dir():
                dst = CKPT / f"{name}.preempted_{time.strftime('%Y%m%d_%H%M%S')}"
                old.rename(dst)
                log(f"moved the dead run's checkpoints to {dst.name}")
            chain_workers = min(CHAIN_WORKERS, max(8, cpus - 4))
            if chain_workers != CHAIN_WORKERS:
                extra = f" --extra '--num_workers {chain_workers}'"
        tmux_send(session, f"nohup bash scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh "
                           f"--variant {variant} --model {model} --no_floor_too{flag}{extra} "
                           f"> {HL.relative_to(ROOT)}/{new_log} 2>&1 &")
        log(f"restarted chain {variant}/{model} on {node}"
            + (" (evals only)" if train_done else f" FROM SCRATCH ({chain_workers} workers)")
            + f" -> {new_log}")
        h["chain_log"] = new_log
        workers_left = cpus - chain_workers - 6
    if sweep_done() < 14 and workers_left >= 8:
        time.sleep(2)
        allflag = "" if any_agent_alive else " --all"
        tmux_send(session, f"nohup python scripts/sphere_mesh/iso_log/sweep/run_missing_trials.py "
                           f"--workers {min(workers_left, 40)}{allflag} "
                           f"> {HL.relative_to(ROOT)}/retry_r{st['gen']}.log 2>&1 &")
        log(f"started sweep retry runner on {node} ({min(workers_left, 40)} workers{allflag})")
    h.update(session=session, jobid=jobid, node=node, has_agent=False)


def cycle(st: dict) -> bool:
    """One pass; returns True when everything is finished."""
    jobs = my_jobs()
    alive = {h["session"]: (h["jobid"] in jobs) for h in st["hosts"]}
    live_nodes = {h["node"] for h in st["hosts"] if alive[h["session"]]}
    any_agent = any(alive[h["session"]] and h.get("has_agent") for h in st["hosts"])
    # several entries may share one host (several chains queued in one allocation) and one
    # finished chain may be listed for several hosts — count unique hosts / unique chains
    logs = {h["chain_log"]: ("CHAIN DONE" in chain_text(h)) for h in st["hosts"]}
    log(f"hosts alive {sum(alive.values())}/{len(alive)}; chains done {sum(logs.values())}/{len(logs)}; "
        f"sweep trials done {sweep_done()}/14")
    if all(logs.values()) and sweep_done() >= 14:
        return True
    for h in st["hosts"]:
        if not alive[h["session"]] and not h.get("retired"):
            log(f"host {h['session']} (job {h['jobid']}, {h['node']}) is gone")
            replace_host(st, h, live_nodes, any_agent)
            STATE.write_text(json.dumps(st, indent=1))
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interval_minutes", type=float, default=10.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    HL.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else json.loads(json.dumps(BOOTSTRAP))
    while True:
        done = cycle(st)
        STATE.write_text(json.dumps(st, indent=1))
        if done:
            log("all chains and sweep trials are done — exiting")
            return 0
        if a.once:
            return 0
        time.sleep(a.interval_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())
