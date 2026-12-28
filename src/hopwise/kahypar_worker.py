"""Runs Mt-KaHyPar in its own process. Started by partition.hypergraph, not by hand.

Reads one .npz from standard input and writes one .npy (the block of every neuron) to standard output.
The settings are those of notebook 15, cell 3, mode "hyper".
"""
import io
import os
import sys

import numpy as np

SCALE = 10000       # Mt-KaHyPar needs whole numbers, so rates are scaled up and rounded
LARGEST = 2**30     # it adds them up in 32 bits


def whole_numbers(rates, sizes, k):
    """Rates x 10,000, as in the study.

    The study's largest rates lie between 0.1 and 1. For other units, such as spike counts, the largest
    rate becomes 10,000 instead. Otherwise large numbers would overflow, small ones would all become 1,
    and Mt-KaHyPar would look worse than it is.
    """
    if not rates:
        return []
    scale = SCALE if 0.1 <= max(rates) <= 1 else SCALE / max(rates)
    scale = min(scale, LARGEST / sum(r * min(size, k) for r, size in zip(rates, sizes)))
    return [max(1, int(round(r * scale))) for r in rates]


def main():
    # Mt-KaHyPar may print. Keep standard output clean for the answer.
    answer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    import mtkahypar as mt

    q = np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False)
    n, k, cap, seed = (int(q[name]) for name in ("n", "k", "cap", "seed"))
    src, w, ptr, pins = q["src"], q["w"], q["ptr"], q["pins"]

    edges, rates = [], []
    for e in range(len(w)):
        sender = [int(src[e])] if src[e] >= 0 else []
        members = sender + [int(v) for v in pins[ptr[e]:ptr[e + 1]] if int(v) not in sender]
        if len(members) > 1:
            edges.append(members)
            rates.append(float(w[e]))
    weights = whole_numbers(rates, [len(members) for members in edges], k)

    tool = mt.initialize(1)
    mt.set_seed(seed)
    context = tool.context_from_preset(mt.PresetType.DETERMINISTIC_QUALITY)
    context.logging = False
    context.set_partitioning_parameters(k, 0.0, mt.Objective.KM1)
    context.set_individual_target_block_weights([cap] * k)
    result = tool.create_hypergraph(context, n, len(edges), edges, [1] * n, weights).partition(context)
    reply = io.BytesIO()            # numpy cannot write straight into a pipe
    np.save(reply, np.array([result.block_id(i) for i in range(n)], np.int64))
    answer.write(reply.getvalue())
    answer.flush()
    os._exit(0)     # skip the clean-up of the C++ library, the answer is already out


if __name__ == "__main__":
    main()
