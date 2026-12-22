# Agent gate: tool calls and prompt cache on three Sparks

Build: tree ffa68111, pack 49b809e0, `SESSION_SLOTS=1` unless noted, 4 slots, 1M context.

| File | What | Verdict |
|---|---|---|
| `template-lint.json` | The pack's chat template (the server uses its own DeepSeek encoder) | PASS, 1 warning: changing the reasoning effort mid-conversation misses the cache |
| `tools-on-cache.json`, `tools-off-cache.json` | Argument types, parallel calls, retry after an error, whole and streamed; thinking on and off, T=1 | PASS 73/73 each |
| `cache-published.json` | Prompt cache with the first release's settings (`SESSION_SLOTS` unset) | BUSTED: 0 % reuse, 5.3 s a follow-up turn at 9.7K tokens |
| `cache-slots.json`, `cache-200k.json` | The same with `SESSION_SLOTS=1`, at 9.7K and 232K tokens | HEALTHY: 232K tokens read once in 117 s, follow-ups 1.1 s |
| `sessions-ref.json`, `sessions.json` | 16 three-turn conversations without and with the cache | PASS 16/16, byte-identical |
| `parity.json` | Drafted == plain == four at once | PASS 6/6, same hashes as `results/r` |
| `needle-sessions.json` | A 447K then a 997K prompt with earlier conversations still saved | PASS 6/6 |
| `c1-drafted-t0.json` | One stream, greedy, drafted | 42.4 tok/s, as `results/r` |

Not covered: reasoning budgets, and a session through a real coding agent. Turns after a picture reuse only the text
before it.
