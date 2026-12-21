from .base import Policy
from .baselines import PrivilegedRouter, RandomPolicy, SingleToolRouter
from .dqn import DQNPolicy
from .ppo import PPOPolicy
from .reinforce import ReinforcePolicy
from .ucb_q import UCBQPolicy

POLICIES = {
    "random": RandomPolicy,
    "single_tool": SingleToolRouter,
    "privileged_router": PrivilegedRouter,
    "ucb_q": UCBQPolicy,
    "reinforce": ReinforcePolicy,
    "dqn": DQNPolicy,
    "ppo": PPOPolicy,
}

__all__ = [
    "POLICIES",
    "DQNPolicy",
    "PrivilegedRouter",
    "Policy",
    "RandomPolicy",
    "ReinforcePolicy",
    "SingleToolRouter",
    "UCBQPolicy",
]
