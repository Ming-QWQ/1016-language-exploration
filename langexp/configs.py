"""The 7 agents and the 10 experiment configurations."""

# intrinsic: none | lang (CLIP event embeddings) | eventid (one-hot events) | state (symbolic state)
# state:     none | clip (frozen CLIP scene embedding) | random (fixed random vector per phrase)
AGENTS = {
    "A":  dict(intrinsic="none",    state="none",   uses_vocab=False, desc="baseline DQN"),
    "B":  dict(intrinsic="lang",    state="none",   uses_vocab=True,  desc="language NovelD"),
    "C":  dict(intrinsic="none",    state="clip",   uses_vocab=True,  desc="language state branch"),
    "Cp": dict(intrinsic="none",    state="random", uses_vocab=False, desc="C' random-embedding control"),
    "D":  dict(intrinsic="lang",    state="clip",   uses_vocab=True,  desc="B + C"),
    "E":  dict(intrinsic="state",   state="none",   uses_vocab=False, desc="non-language state NovelD"),
    "E2": dict(intrinsic="eventid", state="none",   uses_vocab=False, desc="event-id NovelD, no language"),
}


def run_name(agent: str, vocab: str, seed: int) -> str:
    return f"{agent}_{vocab}_seed{seed}"


def main_configs(vocabs=("easy", "hard")):
    """(agent, vocab) pairs: language agents in each vocab, the others once."""
    out = []
    for ag, spec in AGENTS.items():
        if spec["uses_vocab"]:
            out += [(ag, v) for v in vocabs]
        else:
            out.append((ag, "none"))
    return out
