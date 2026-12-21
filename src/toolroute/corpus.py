"""Knowledge corpus and task generator for the orchestration environment.

Each topic has three documents, one per knowledge source:

* ``db``     - structured facts (who / when / where it was published)
* ``paper``  - technical mechanism (how it works)
* ``search`` - practical overview (what it is used for, trade-offs)

Tasks are generated from templates. The *task type* decides which sources hold
the reference answer, so a good orchestrator must learn which agents to call,
in what order, and when to stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SOURCES: tuple[str, ...] = ("search", "paper", "db")

TOPICS: dict[str, dict[str, str]] = {
    "dropout": {
        "db": "Dropout was introduced by Srivastava, Hinton and colleagues. "
        "The definitive paper appeared in the Journal of Machine Learning Research in 2014.",
        "paper": "Dropout randomly zeroes each hidden unit with probability p during training. "
        "Inverted dropout rescales the surviving activations by 1/(1-p) so no change is needed at test time. "
        "Training with dropout approximates averaging an exponential ensemble of thinned networks.",
        "search": "Dropout is a regularization technique used to reduce overfitting in neural networks. "
        "It is commonly applied to fully connected layers with rates between 0.1 and 0.5. "
        "Dropout must be disabled at inference time.",
    },
    "batch normalization": {
        "db": "Batch normalization was proposed by Sergey Ioffe and Christian Szegedy. "
        "It was published at ICML in 2015.",
        "paper": "Batch normalization standardizes each activation using the mean and variance of the current mini-batch. "
        "Learnable scale and shift parameters gamma and beta restore representational power. "
        "Running averages of the statistics are used at inference.",
        "search": "Batch normalization speeds up training and allows higher learning rates. "
        "It works poorly with very small batches, where layer normalization or group normalization are preferred.",
    },
    "transformer attention": {
        "db": "The transformer architecture was introduced by Vaswani and colleagues in the paper Attention Is All You Need. "
        "It was published at NeurIPS in 2017.",
        "paper": "Scaled dot-product attention computes softmax of query-key dot products divided by the square root of the key dimension, "
        "then weights the values. Multi-head attention runs several attention heads in parallel on learned projections.",
        "search": "Transformer attention is the foundation of modern large language models. "
        "Its compute and memory cost grow quadratically with sequence length, which motivates efficient attention variants.",
    },
    "lora": {
        "db": "LoRA, low-rank adaptation, was introduced by Edward Hu and colleagues at Microsoft. "
        "The paper was released in 2021 and published at ICLR in 2022.",
        "paper": "LoRA freezes the pretrained weight matrix and learns a low-rank update as the product of two small matrices B and A. "
        "The update is scaled by alpha divided by the rank and can be merged into the weights, adding no inference latency.",
        "search": "LoRA is a parameter-efficient fine-tuning method used to adapt large language models on modest GPUs. "
        "QLoRA combines LoRA with 4-bit quantization of the frozen base model to save memory further.",
    },
    "deep q-network": {
        "db": "The deep Q-network, DQN, was developed by Mnih and colleagues at DeepMind. "
        "The landmark paper was published in Nature in 2015.",
        "paper": "A deep Q-network approximates the action-value function with a convolutional network trained on Bellman targets. "
        "Experience replay breaks correlations between samples and a separate target network stabilizes the bootstrapped targets.",
        "search": "A deep Q-network learned to play dozens of Atari games from raw pixels. "
        "Double DQN, dueling networks and prioritized replay are common improvements that reduce overestimation and speed learning.",
    },
    "proximal policy optimization": {
        "db": "Proximal policy optimization, PPO, was introduced by John Schulman and colleagues at OpenAI in 2017.",
        "paper": "Proximal policy optimization maximizes a clipped surrogate objective that limits how far the probability ratio between new and old policies can move. "
        "Advantages are usually estimated with generalized advantage estimation and optimized over several minibatch epochs.",
        "search": "Proximal policy optimization is a popular default policy-gradient algorithm because it is simple and stable. "
        "It was used for reinforcement learning from human feedback when training InstructGPT.",
    },
    "retrieval-augmented generation": {
        "db": "Retrieval-augmented generation, RAG, was introduced by Patrick Lewis and colleagues at Facebook AI Research. "
        "It was published at NeurIPS in 2020.",
        "paper": "Retrieval-augmented generation combines a dense passage retriever with a sequence-to-sequence generator. "
        "The generator conditions on retrieved passages and the model marginalizes over the retrieved documents.",
        "search": "Retrieval-augmented generation grounds language model answers in external documents, which reduces hallucination and enables citations. "
        "Production systems combine chunking, embeddings, a vector database and often a reranker.",
    },
    "word2vec": {
        "db": "Word2vec was introduced by Tomas Mikolov and colleagues at Google in 2013.",
        "paper": "Word2vec trains shallow networks with the skip-gram or continuous bag-of-words objective. "
        "Negative sampling replaces the full softmax with a small number of contrastive noise words.",
        "search": "Word2vec embeddings capture semantic similarity and analogies such as king minus man plus woman being close to queen. "
        "Contextual embeddings from transformers have largely replaced them.",
    },
    "resnet": {
        "db": "ResNet was introduced by Kaiming He and colleagues at Microsoft Research. "
        "It won the ImageNet challenge in 2015 and was published at CVPR in 2016.",
        "paper": "ResNet residual networks add identity shortcut connections so each block learns a residual function added to its input. "
        "The shortcuts let gradients flow through very deep networks of more than one hundred layers.",
        "search": "ResNet is a standard backbone for image classification, detection and segmentation. "
        "Pretrained ResNet-50 is a common starting point for transfer learning in computer vision.",
    },
    "adam optimizer": {
        "db": "The Adam optimizer was introduced by Diederik Kingma and Jimmy Ba. It was published at ICLR in 2015.",
        "paper": "The Adam optimizer keeps exponential moving averages of the gradient and the squared gradient, called the first and second moments. "
        "Bias correction compensates for zero initialization, and the update divides the first moment by the root of the second.",
        "search": "Adam is the default optimizer for most deep learning projects because it needs little tuning. "
        "AdamW decouples weight decay from the gradient update and is preferred for transformers.",
    },
    "bert": {
        "db": "BERT was introduced by Jacob Devlin and colleagues at Google. It was published at NAACL in 2019.",
        "paper": "BERT is a bidirectional transformer encoder pretrained with masked language modeling and next sentence prediction. "
        "BERT masked language modeling hides a fraction of input tokens and trains the model to recover them from both directions.",
        "search": "BERT is fine-tuned for text classification, named entity recognition and extractive question answering. "
        "DistilBERT and other compressed variants make it cheaper to deploy.",
    },
    "generative adversarial networks": {
        "db": "Generative adversarial networks were introduced by Ian Goodfellow and colleagues. They were published at NeurIPS in 2014.",
        "paper": "A generative adversarial network trains a generator and a discriminator in a two-player minimax game. "
        "The discriminator learns to separate real from generated samples while the generator learns to fool it.",
        "search": "Generative adversarial networks produce sharp synthetic images and power style transfer and super-resolution. "
        "Training can be unstable and suffer from mode collapse.",
    },
    "diffusion models": {
        "db": "Denoising diffusion probabilistic models were introduced by Jonathan Ho and colleagues and published at NeurIPS in 2020.",
        "paper": "Diffusion models gradually add Gaussian noise to data in a forward process. "
        "A neural network learns to reverse the process by predicting the added noise at each step.",
        "search": "Diffusion models power image generators such as Stable Diffusion. "
        "Sampling is slow because it needs many denoising steps, which faster samplers such as DDIM reduce.",
    },
    "knowledge distillation": {
        "db": "Knowledge distillation was popularized by Geoffrey Hinton, Oriol Vinyals and Jeff Dean in 2015.",
        "paper": "In knowledge distillation a small student model is trained to match the softened output distribution of a large teacher. "
        "A temperature parameter softens the softmax so the student learns from relative class probabilities.",
        "search": "Knowledge distillation compresses large models for cheaper deployment. "
        "DistilBERT is about forty percent smaller than BERT while retaining most of its accuracy.",
    },
    "layer normalization": {
        "db": "Layer normalization was introduced by Jimmy Ba, Jamie Kiros and Geoffrey Hinton in 2016.",
        "paper": "Layer normalization normalizes activations across the features of each individual example rather than across the batch. "
        "It therefore behaves identically during training and inference.",
        "search": "Layer normalization is used in transformers and recurrent networks. "
        "It works with any batch size, including batch size one.",
    },
    "simclr": {
        "db": "SimCLR was introduced by Ting Chen and colleagues at Google and published at ICML in 2020.",
        "paper": "SimCLR creates two augmented views of each image and trains an encoder with the NT-Xent contrastive loss. "
        "A projection head maps representations to the space where the contrastive loss is applied.",
        "search": "SimCLR learns visual representations without labels. "
        "It benefits from strong data augmentation and very large batch sizes.",
    },
    "gradient clipping": {
        "db": "Gradient clipping was analyzed by Razvan Pascanu, Tomas Mikolov and Yoshua Bengio in a 2013 ICML paper on training recurrent networks.",
        "paper": "Gradient norm clipping rescales the gradient vector whenever its norm exceeds a chosen threshold. "
        "This bounds the size of each update and prevents exploding gradients from destabilizing training.",
        "search": "Gradient clipping is routinely used when training recurrent networks, transformers and reinforcement learning agents. "
        "A max norm around one is a common default.",
    },
    "mixture of experts": {
        "db": "The sparsely-gated mixture of experts layer was introduced by Noam Shazeer and colleagues at Google and published at ICLR in 2017.",
        "paper": "In a mixture of experts layer a gating network routes each token to a small number of expert subnetworks, often the top two. "
        "An auxiliary load-balancing loss encourages tokens to be spread evenly across experts.",
        "search": "Mixture of experts lets models grow their parameter count without a proportional increase in compute per token. "
        "Switch Transformer and Mixtral are well-known examples.",
    },
}

# task type -> (sources holding the reference answer, query templates)
TASK_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "factual": (
        ("db",),
        ("Who introduced {t} and when was it published?", "When was {t} first proposed and by whom?"),
    ),
    "technical": (
        ("paper",),
        ("How does {t} work internally?", "Explain the mechanism behind {t}."),
    ),
    "practical": (
        ("search",),
        ("What is {t} used for in practice?", "What are the practical uses and drawbacks of {t}?"),
    ),
    "how_and_why": (
        ("paper", "search"),
        (
            "Explain how {t} works and what it is used for in practice.",
            "Describe the mechanism of {t} and its practical trade-offs.",
        ),
    ),
    "overview": (
        ("db", "paper", "search"),
        (
            "Give a complete overview of {t}: who introduced it, how it works and how it is used.",
            "Summarize the origin, mechanism and practical use of {t}.",
        ),
    ),
}


@dataclass(frozen=True)
class Task:
    task_id: str
    topic: str
    task_type: str
    query: str
    required_sources: tuple[str, ...]
    reference: str = field(repr=False)


def make_tasks(topics: list[str] | None = None) -> list[Task]:
    """Build every (topic x task type x template) task for the given topics."""
    topics = topics if topics is not None else sorted(TOPICS)
    tasks: list[Task] = []
    for topic in topics:
        docs = TOPICS[topic]
        for ttype, (sources, templates) in TASK_TYPES.items():
            reference = " ".join(docs[s] for s in sources)
            for i, tpl in enumerate(templates):
                tasks.append(
                    Task(
                        task_id=f"{topic}:{ttype}:{i}",
                        topic=topic,
                        task_type=ttype,
                        query=tpl.format(t=topic),
                        required_sources=sources,
                        reference=reference,
                    )
                )
    return tasks


def train_test_topics(n_test: int = 6, seed: int = 0) -> tuple[list[str], list[str]]:
    """Split by *topic* so test tasks are about topics never seen in training."""
    import random

    topics = sorted(TOPICS)
    rng = random.Random(seed)
    rng.shuffle(topics)
    return sorted(topics[n_test:]), sorted(topics[:n_test])
