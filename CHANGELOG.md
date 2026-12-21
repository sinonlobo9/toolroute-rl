# Changelog

All notable changes to ToolRoute are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First public release. Rebuilt from a course project repository that contained only a README.

### Added

- Orchestration MDP with noisy, costed source agents and a topic-level train/test split
- UCB Q-learning, REINFORCE, PPO and Double DQN, 5 seeds each, with 95% confidence intervals
- Cost-sensitivity sweep, Streamlit dashboard
- Optional cached LLM synthesis agent and LLM-as-judge reward; 31 tests
