"""Streamlit dashboard: results, learning curves and a live episode inspector.

streamlit run dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from toolroute.corpus import make_tasks, train_test_topics
from toolroute.env import OrchestrationEnv
from toolroute.policies import POLICIES
from toolroute.policies.base import run_episode

RESULTS = Path("results")
st.set_page_config(page_title="ToolRoute", layout="wide")
st.title("ToolRoute")
st.caption("An RL controller learns which retrieval agent to call, how often, and when to stop.")

tab_results, tab_live = st.tabs(["Experiment results", "Live episode"])

with tab_results:
    metrics_path = RESULTS / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        df = pd.DataFrame(
            {
                name: {
                    "return": f"{v['return']['mean']:.3f} ± {v['return']['ci95']:.3f}",
                    "answer similarity": f"{v['similarity']['mean']:.3f}",
                    "tool calls": f"{v['calls']['mean']:.2f}",
                    "seeds": v["n_seeds"],
                }
                for name, v in m.items()
            }
        ).T
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Run `python -m toolroute.experiments main` then `report` to populate results.")
    for fig in ("learning_curves.png", "calls_by_task_type.png", "cost_tradeoff.png"):
        p = RESULTS / "figures" / fig
        if p.exists():
            st.image(str(p))

with tab_live:
    _, test_topics = train_test_topics()
    tasks = make_tasks(test_topics)
    col1, col2 = st.columns([1, 2])
    with col1:
        task = st.selectbox("Task (held-out topic)", tasks, format_func=lambda t: t.query)
        policy_name = st.selectbox("Policy", list(POLICIES), index=list(POLICIES).index("dqn"))
        episodes = st.slider("Training episodes (learned policies)", 200, 3000, 1500, step=100)
        seed = st.number_input("Seed", 0, 1000, 0)
        go = st.button("Run episode", type="primary")
    with col2:
        if go:
            policy = POLICIES[policy_name](
                obs_dim=OrchestrationEnv.obs_dim, n_actions=OrchestrationEnv.n_actions, seed=seed
            )
            if policy.learnable:
                train_topics, _ = train_test_topics()
                with st.spinner(f"Training {policy_name} for {episodes} episodes..."):
                    policy.train(OrchestrationEnv(make_tasks(train_topics), seed=seed), episodes)
            env = OrchestrationEnv(tasks, seed=seed + 99)
            res = run_episode(policy, env, task)
            st.metric("Episode return", f"{res.episode_return:.3f}", help="final similarity - total tool cost")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "step": i + 1,
                            "action": s.action,
                            "document topic": s.doc_topic or "-",
                            "relevant": s.relevant,
                            "answer similarity": round(s.similarity, 3),
                            "cost": s.cost,
                        }
                        for i, s in enumerate(res.trace)
                    ]
                ),
                use_container_width=True,
            )
            st.markdown("**Synthesized answer**")
            st.write(res.answer or "_(empty)_")
