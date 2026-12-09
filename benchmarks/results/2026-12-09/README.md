# Development results, December 9, 2026

A separate Claude Code trial measured accuracy, tokens, estimated cost and elapsed time with fixed turn limits. [Efficiency results](efficiency/README.md)

Field verification changed no pass/fail outcomes across 27 matched model and task combinations. Both the full wrapper and the verification variant passed 23/27. The minimal wrapper passed 24/27. These local runs used public development examples and independently authored quantitative tasks. LatchBio’s ranked TxBench-PP evaluation has 100 tasks. [Results by model and dataset](model-comparisons.csv) · [Official leaderboard](https://benchmarks.bio/txbench)

| Tasks | Model | Minimal | Full | Full with verification |
|---|---|---:|---:|---:|
| Four public TxBench-PP tasks | GPT-6.2 Astra | 4/4 | 4/4 | 4/4 |
| Four public TxBench-PP tasks | GPT-6.2 Sol | 4/4 | 3/4 | 3/4 |
| Eight new quantitative tasks | GPT-6.2 Astra | 8/8 | 8/8 | 8/8 |
| Eight new quantitative tasks | GPT-6.2 Sol | 8/8 | 8/8 | 8/8 |
| Three unranked ProteomicsBench examples | GPT-6.2 Astra | 0/3 | 0/3 | 0/3 |

Each attempt used one model session and a 300-second limit. Full added a file inventory, analytical checklist and toolkit to the minimal answer pipeline. The verification variant also asked the primary solver to recompute one answer field. Repair, critic and cross-model fallback were disabled. The 27 full and verified pairs ran in interleaved order. The minimal control ran later. On the one TxBench-PP task where Sol differed, three additional attempts per setup gave 1/3 for minimal and 1/3 for full.

Costs reported by the model runner totaled $3.940594 for minimal, $4.042324 for full and $4.275654 for verification. Eight initial receipts failed to record and were retained separately before rerunning the same inputs. Counting those initial failures in their original slots gives 19/27 for full and 19/27 for verification. The figures above measure local performance. A same-model comparison on LatchBio’s held-out tasks remains open.
