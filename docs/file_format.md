# Network files

Hopwise reads `.npz` and `.json`. Both hold plain numbers, so opening them cannot run code. Files such as `.pt` and
`.pkl` can, so Hopwise refuses them.

The cost of a mapping depends on two things only: who sends to whom, and how often. Weights matter only as "zero" or
"not zero".

## `.npz`, for networks with layers

| Key | Shape | Needed | Meaning |
|---|---|---|---|
| `W0`, `W1`, ... | (outputs, inputs) | yes | One matrix per layer. Zero means no connection. |
| `rates` | one value per neuron | no | Spikes per time step, inputs first, then layer by layer. |
| `change_first` | (channels, levels) | no | Needed only for "send on change", see below. |
| `change_jumps` | (channels, levels, levels) | no | The same. |

```python
import numpy as np
np.savez_compressed("network.npz", W0=w0, W1=w1, rates=rates)
```

Without `rates`, every neuron counts equally, and Hopwise says so.

**From PyTorch.** PyTorch keeps the weights of a linear layer as (outputs, inputs), so they fit as they are:

```python
import numpy as np, torch
weights = torch.load("model.pt", map_location="cpu", weights_only=True)  # a saved state_dict
layers = [w.numpy() for w in weights.values() if w.ndim == 2]            # one matrix per layer
np.savez_compressed("network.npz", **{f"W{i}": w for i, w in enumerate(layers)})
# better still, add rates=... with the spikes per step of every neuron, inputs first
```

If you pruned with `torch.nn.utils.prune`, call `prune.remove(layer, "weight")` for every layer before you save the model.
Otherwise PyTorch stores the weights and the pruning mask as two matrices.

**Send on change.** The inputs are `channels` groups of `levels` neurons, and exactly one level per channel is active
at every step. `change_first[c, b]` is how often channel `c` starts a recording window at level `b`, and
`change_jumps[c, a, b]` how often it goes from level `a` to level `b`, both per time step. `scripts/build_examples.py`
shows how to count them.

## `.json`, for any other pattern

```json
{
  "neurons": 5,
  "inputs": 2,
  "connections": [
    {"source": 0, "targets": [2, 3], "rate": 0.4},
    {"source": 1, "targets": [3], "rate": 0.2},
    {"source": 2, "targets": [4, 2], "rate": 0.1}
  ]
}
```

- Neurons are numbered from 0. Loops and connections backwards are fine.
- `inputs` (optional) says that the first neurons are inputs. They can then stay outside the chip.
- `layers` (optional) lists the size of every layer. The simple rule and the colours in the app use it.
- `rate` is the number of spikes per time step. Give it for every source or for none.
- Each source appears once, with all its targets.

## Limits

The online app takes networks of up to 4,000 neurons. On your own computer there is no limit:

```bash
hopwise map network.npz
```
