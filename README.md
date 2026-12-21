# ToolRoute

### Reinforcement learning that decides which agent to call, how often, and when to stop

**ToolRoute is an RL controller that learns which specialist agent to call, how many times, and when to stop, and generalizes to topics it never saw in training. Four RL algorithms (tabular UCB Q-learning, REINFORCE, PPO, Double DQN), 5 seeds each, with optional LLM synthesis and an LLM-as-judge reward.**

[![CI](https://github.com/sinonlobo9/toolroute-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/sinonlobo9/toolroute-rl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Agentic systems spend money and latency on every tool call. A hard-coded router either under-gathers (wrong or incomplete answers) or over-gathers (wasted calls). This project frames orchestration as a Markov decision process and compares three RL algorithms against hand-written routers.

![Learning curves](results/figures/learning_curves.png)

## Results

Greedy evaluation on **60 tasks about 6 held-out topics**, 5 noisy repeats per task, 5 training seeds. ± is a 95% confidence interval across seeds. Full table: [`results/RESULTS.md`](results/RESULTS.md).

| Policy | Return ↑ | Answer similarity ↑ | Tool calls |
|---|---|---|---|
| Random | 0.306 ± 0.019 | 0.386 | 2.40 |
| Single-tool keyword router | 0.640 ± 0.025 | 0.674 | 1.00 |
| Privileged router (knows required sources) | 0.809 ± 0.010 | 0.875 | 1.88 |
| UCB Q-learning (tabular) | 0.823 ± 0.003 | 0.892 | 1.97 |
| REINFORCE + value baseline | 0.817 ± 0.011 | 0.888 | 1.97 |
| PPO (clipped, GAE) | 0.831 ± 0.006 | 0.905 | 2.16 |
| Double DQN | 0.827 ± 0.003 | 0.896 | 2.00 |

**What the numbers say**

- All four learned policies beat the single-tool router by 28–30% in return, on topics excluded from training.
- PPO has the highest mean, but its interval overlaps Double DQN's, so the two are statistically tied here. REINFORCE is the least stable across seeds, which is the variance problem PPO's clipping and GAE are designed to reduce.
- They also slightly beat a router that is *given* the right sources, because they learn when a retry is worth its cost; the hand-written retry rule is not return-optimal.
- The policies learn task-type-specific behavior without being told the rules: about 1 call for factual and technical questions, about 2.5 for "how and why", and 3–3.7 for full overviews ([figure](results/figures/calls_by_task_type.png)).
- **Cost sensitivity:** when tool costs are multiplied by 8, DQN cuts calls from 2.0 to 1.2 per task and accepts a lower-quality answer. The agent trades quality for cost the way the reward tells it to.

![Cost trade-off](results/figures/cost_tradeoff.png)

## How it works

```mermaid
flowchart LR
    Q[User query] --> C{RL controller}
    C -->|search| S[SearchAgent<br/>cheap, noisy]
    C -->|paper| P[PaperAgent<br/>precise, slower]
    C -->|db| D[DBAgent<br/>reliable, narrow]
    S & P & D --> E[(Evidence)]
    E --> Y[SynthesisAgent<br/>re-ranks, drops off-topic docs]
    Y --> A[Answer]
    Y -->|observation| C
    C -->|stop| A
```

| | Design |
|---|---|
| **State** (11-d) | query-intent cues (who/when, how, use, overview), calls per agent, whether each agent has returned a relevant document, step fraction. The hidden reference answer is never observed. |
| **Actions** | `search`, `paper`, `db`, `stop` |
| **Reward** | Δ(answer similarity to hidden reference) − tool cost, per step. It telescopes to *final quality − total cost*, so shaping does not change the optimal policy. |
| **Agents** | Each source has its own noise rate (search 30%, paper 15%, db 5%) and cost. Repeat calls return the next-best unseen document, so retrying after a bad result can pay off. |
| **Generalization test** | Train/test split by *topic*, so the policy must use query structure, not memorized topics. |

### Algorithms

- **UCB Q-learning** — tabular Q-learning with UCB1 exploration bonuses instead of ε-greedy. Learns fastest, plateaus slightly lower.
- **REINFORCE with a learned value baseline** — shared actor-critic MLP, advantage normalization, entropy bonus, gradient clipping.
- **PPO** — clipped surrogate objective, generalized advantage estimation (λ = 0.95), 4 epochs of minibatch updates per batch of 32 episodes.
- **Double DQN** — experience replay, Polyak-averaged target network, online-select / target-evaluate targets, Huber loss.

### Swapping in an LLM

The default synthesis agent and reward are fast and deterministic, which is what lets 30 training runs finish in minutes. `toolroute/llm.py` provides drop-in replacements: an `LLMSynthesisAgent` that writes the answer from the evidence, and an `LLMJudgeScorer` that grades it against the reference from 0 to 10. Both cache every call on disk by its exact input. The environment produces only a limited number of distinct evidence sets per task, so after the first few hundred episodes nearly every call is a cache hit, which keeps LLM-in-the-loop RL affordable.

```python
from toolroute.llm import LLMJudgeScorer, LLMSynthesisAgent, OpenAIChat

chat = OpenAIChat("gpt-4o-mini")  # or base_url="http://localhost:11434/v1" for Ollama
env = OrchestrationEnv(tasks, synthesizer=LLMSynthesisAgent(chat), scorer=LLMJudgeScorer(chat))
```

## Quickstart

```bash
git clone https://github.com/sinonlobo9/toolroute-rl.git
cd toolroute-rl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                      # 31 tests, ~15 s
make experiments               # all policies × 5 seeds + cost sweep (~10 min on a laptop CPU)
make report                    # regenerates results/RESULTS.md and figures
make dashboard                 # Streamlit: results + step-by-step episode inspector
```

No GPU or API keys are needed.

## Project structure

```
src/toolroute/
  corpus.py        18 ML topics × 3 sources, 5 task types, topic-level train/test split
  agents.py        TF-IDF index, noisy source agents, synthesis agent
  env.py           the MDP (reset/step, reward, observation)
  policies/        random, single_tool, privileged_router, ucb_q, reinforce, ppo, dqn
  llm.py           cached LLM synthesis agent and LLM-as-judge reward (optional)
  experiments.py   train → evaluate → aggregate with confidence intervals → plots
dashboard.py       Streamlit app
results/           metrics.json, RESULTS.md, figures/, raw per-seed runs
tests/             environment invariants, agents, policies, dashboard smoke test
```

## Limitations

- **Small synthetic corpus.** 54 short documents about ML topics, written for this project. It isolates the orchestration decision, but real tools return longer, messier content.
- **Reward is a proxy.** The reported results use TF-IDF cosine similarity to a reference answer, which rewards lexical overlap rather than correctness. The LLM judge is implemented and tested but the published numbers do not use it.
- **Extractive synthesis by default.** The LLM synthesis agent is optional and has not been used for the reported runs.
- **Simple task structure.** Five templated task types; real queries are more ambiguous.

## Roadmap

- Re-run the experiments with the LLM synthesis agent and judge, and measure how often the judge agrees with TF-IDF rankings.
- Contextual bandit over query embeddings instead of keyword cues.
- Wrap real tools (web search, arXiv, a SQL database) behind the same agent interface.

## License

MIT — see [LICENSE](LICENSE).
