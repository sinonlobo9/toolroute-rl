"""Reproducible experiments.

Usage::

    python -m toolroute.experiments main --seeds 0 1 2 3 4 --episodes 3000
    python -m toolroute.experiments cost-sweep --seeds 0 1 2 --scales 0.5 1 2 4
    python -m toolroute.experiments report

Each (policy, seed) run is written to ``results/raw/`` so runs can be resumed or
parallelised; ``report`` aggregates everything into ``results/RESULTS.md`` and
``results/figures/``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .agents import DEFAULT_SPECS, SourceSpec
from .corpus import TASK_TYPES, make_tasks, train_test_topics
from .env import OrchestrationEnv
from .policies import POLICIES
from .policies.base import run_episode

RESULTS = Path("results")
RAW = RESULTS / "raw"
FIGS = RESULTS / "figures"


def scaled_specs(scale: float) -> dict[str, SourceSpec]:
    return {k: SourceSpec(v.name, v.noise, v.cost * scale) for k, v in DEFAULT_SPECS.items()}


def evaluate(policy, tasks, seed: int, repeats: int = 5, specs=None, keep_traces: int = 0) -> dict:
    env = OrchestrationEnv(tasks, seed=10_000 + seed, specs=specs)
    results = [run_episode(policy, env, t, greedy=True) for t in tasks for _ in range(repeats)]
    by_type = {tt: float(np.mean([r.episode_return for r in results if r.task_type == tt])) for tt in TASK_TYPES}
    calls_by_type = {tt: float(np.mean([r.n_calls for r in results if r.task_type == tt])) for tt in TASK_TYPES}
    out = {
        "return": float(np.mean([r.episode_return for r in results])),
        "similarity": float(np.mean([r.final_similarity for r in results])),
        "calls": float(np.mean([r.n_calls for r in results])),
        "cost": float(np.mean([r.total_cost for r in results])),
        "return_by_type": by_type,
        "calls_by_type": calls_by_type,
    }
    if keep_traces:
        out["traces"] = [
            {
                "task_id": r.task_id,
                "answer": r.answer,
                "return": r.episode_return,
                "steps": [asdict(s) for s in r.trace],
            }
            for r in results[: keep_traces * repeats : repeats]
        ]
    return out


def run_one(name: str, seed: int, episodes: int, cost_scale: float = 1.0, tag: str = "main") -> dict:
    train_topics, test_topics = train_test_topics()
    specs = scaled_specs(cost_scale)
    train_env = OrchestrationEnv(make_tasks(train_topics), seed=seed, specs=specs)
    policy = POLICIES[name](obs_dim=OrchestrationEnv.obs_dim, n_actions=OrchestrationEnv.n_actions, seed=seed)
    t0 = time.time()
    history = policy.train(train_env, episodes) if policy.learnable else []
    record = {
        "policy": name,
        "seed": seed,
        "episodes": episodes,
        "cost_scale": cost_scale,
        "train_seconds": round(time.time() - t0, 2),
        "train_returns": [round(x, 4) for x in history],
        "test": evaluate(policy, make_tasks(test_topics), seed, specs=specs, keep_traces=5 if seed == 0 else 0),
        "test_topics": test_topics,
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{tag}_{name}_c{cost_scale}_s{seed}.json").write_text(json.dumps(record))
    return record


# --------------------------------------------------------------------------- report
def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and half-width of a 95% t-interval."""
    from scipy import stats

    a = np.asarray(values, dtype=float)
    if len(a) < 2:
        return float(a.mean()), float("nan")
    return float(a.mean()), float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))


def _load(tag: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RAW.glob(f"{tag}_*.json"))]


def report() -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    runs = _load("main")
    order = ["random", "single_tool", "ucb_q", "reinforce", "ppo", "dqn", "privileged_router"]
    names = [n for n in order if any(r["policy"] == n for r in runs)]
    rows, summary = [], {}
    for n in names:
        rs = [r for r in runs if r["policy"] == n]
        stats_ = {k: mean_ci([r["test"][k] for r in rs]) for k in ("return", "similarity", "calls")}
        summary[n] = {k: {"mean": m, "ci95": c} for k, (m, c) in stats_.items()} | {"n_seeds": len(rs)}
        rows.append(
            f"| {n} | {len(rs)} | {stats_['return'][0]:.3f} ± {stats_['return'][1]:.3f} "
            f"| {stats_['similarity'][0]:.3f} ± {stats_['similarity'][1]:.3f} "
            f"| {stats_['calls'][0]:.2f} ± {stats_['calls'][1]:.2f} |"
        )
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))

    # learning curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in names:
        rs = [r for r in runs if r["policy"] == n and r["train_returns"]]
        if not rs:
            continue
        curves = np.array([np.convolve(r["train_returns"], np.ones(100) / 100, mode="valid") for r in rs])
        m, s = curves.mean(0), curves.std(0)
        ax.plot(m, label=n)
        ax.fill_between(np.arange(len(m)), m - s, m + s, alpha=0.2)
    for n, ls in (("single_tool", "--"), ("privileged_router", ":"), ("random", "-.")):
        if n in summary:
            ax.axhline(summary[n]["return"]["mean"], ls=ls, c="gray", lw=1, label=f"{n} (test)")
    ax.set(
        xlabel="training episode", ylabel="return (100-ep moving avg)", title="Learning curves (mean ± 1 sd over seeds)"
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "learning_curves.png", dpi=150)
    plt.close(fig)

    # per task type
    types = list(TASK_TYPES)
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        rs = [r for r in runs if r["policy"] == n]
        vals = [np.mean([r["test"]["calls_by_type"][t] for r in rs]) for t in types]
        ax.bar(np.arange(len(types)) + i * w, vals, w, label=n)
    ax.set_xticks(np.arange(len(types)) + w * (len(names) - 1) / 2, types)
    ax.set(ylabel="tool calls per task", title="Learned tool use by task type (held-out topics)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "calls_by_task_type.png", dpi=150)
    plt.close(fig)

    sweep_md = ""
    sweep = _load("sweep")
    if sweep:
        fig, ax = plt.subplots(figsize=(6, 4))
        lines = ["| cost scale | seeds | tool calls | answer similarity | return |", "|---|---|---|---|---|"]
        for pol in sorted({r["policy"] for r in sweep}):
            pts = []
            for sc in sorted({r["cost_scale"] for r in sweep if r["policy"] == pol}):
                rs = [r for r in sweep if r["policy"] == pol and r["cost_scale"] == sc]
                c, s, ret = (mean_ci([r["test"][k] for r in rs]) for k in ("calls", "similarity", "return"))
                pts.append((c[0], s[0], sc))
                lines.append(f"| {sc} | {len(rs)} | {c[0]:.2f} ± {c[1]:.2f} | {s[0]:.3f} ± {s[1]:.3f} | {ret[0]:.3f} |")
            xs, ys, scs = zip(*pts)
            ax.plot(xs, ys, "o-", label=pol)
            groups: list[list[tuple[float, float, float]]] = []
            for p in pts:  # merge labels of points that sit on top of each other
                if groups and abs(groups[-1][0][0] - p[0]) < 0.05 and abs(groups[-1][0][1] - p[1]) < 0.01:
                    groups[-1].append(p)
                else:
                    groups.append([p])
            for g in groups:
                label = "/".join(f"×{q[2]:g}" for q in g)
                ax.annotate(label, (g[0][0], g[0][1]), textcoords="offset points", xytext=(-10, -14), fontsize=8)
        ax.set(xlabel="tool calls per task", ylabel="answer similarity", title="Cost sensitivity: quality vs. tool use")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "cost_tradeoff.png", dpi=150)
        plt.close(fig)
        sweep_md = "\n## Cost sweep (tool costs multiplied by a scale factor)\n\n" + "\n".join(lines) + "\n"

    md = (
        "# Results\n\n"
        "Auto-generated by `python -m toolroute.experiments report`. "
        "Evaluation is greedy, on 60 tasks about 6 topics never seen during training, "
        "5 noisy repeats per task. ± is the half-width of a 95% t-interval across seeds.\n\n"
        "| policy | seeds | return | answer similarity | tool calls |\n|---|---|---|---|---|\n"
        + "\n".join(rows)
        + "\n"
        + sweep_md
    )
    (RESULTS / "RESULTS.md").write_text(md)
    return md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="toolroute.experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("main")
    m.add_argument("--policies", nargs="+", default=list(POLICIES))
    m.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    m.add_argument("--episodes", type=int, default=3000)
    s = sub.add_parser("cost-sweep")
    s.add_argument("--policy", default="dqn")
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--scales", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0])
    s.add_argument("--episodes", type=int, default=3000)
    sub.add_parser("report")
    args = ap.parse_args(argv)

    if args.cmd == "main":
        for seed in args.seeds:
            for name in args.policies:
                r = run_one(name, seed, args.episodes)
                print(f"{name:12s} seed={seed} test_return={r['test']['return']:.3f} ({r['train_seconds']}s)")
    elif args.cmd == "cost-sweep":
        for sc in args.scales:
            for seed in args.seeds:
                r = run_one(args.policy, seed, args.episodes, cost_scale=sc, tag="sweep")
                print(f"scale={sc} seed={seed} calls={r['test']['calls']:.2f} sim={r['test']['similarity']:.3f}")
    else:
        print(report())


if __name__ == "__main__":
    main()
