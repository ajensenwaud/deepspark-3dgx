# Garbled replies to very short prompts

The 1214 weights send later words of a short prompt to experts meant for the first token only (TensorFold #10967).
`NON_BOS_GUARD=1` (default) masks them, with TensorFold's own fix (patch 0015).

| File | Setting | Garbled |
|---|---|---|
| `short-off.json` | `NON_BOS_GUARD=0`, the weights as released | 40 of 174 |
| `short-on.json` | `NON_BOS_GUARD=1` | 0 of 174, every reply read |
| `parity-off.json` | `NON_BOS_GUARD=0` | same hashes as `results/r/parity.json`: the build itself changes nothing |

13 prompts with 12 seeds, thinking off, and 6 prompts with 3 seeds, thinking on; temperature 1.
`short-on.json` ran with the prompt cache off. Not rerun with the fix on: quality, speed, saved conversations, images,
tool calls and the 1M needle.
