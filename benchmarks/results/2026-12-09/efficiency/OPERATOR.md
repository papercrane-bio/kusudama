# Run Orizuru with Latch’s EvalRunner

Use the same Claude Code binary, model, effort, data and time limit for both configurations. The example uses Python with the `txbench` package installed from the [tested Orizuru revision](https://github.com/papercrane-bio/txbench/commit/01373cbde0e3450a16bf5885aff6ae33a3b00913) and `latch-eval-tools==0.4.54`. The measured CLI was 2.1.341.

From the repository root, point the comparison launcher at the real Claude binary before changing `PATH`. The launcher selects high effort for both runs, ignores local settings and disables session persistence.

```bash
export PAPERCRANE_TRIAL_CLAUDE="$(command -v claude)"
export PATH="$PWD/benchmarks/results/2026-12-09/efficiency/bin:$PATH"
```

The example below runs one evaluation with the 24-turn configuration. For the matched control, set `budget = None`. Use a fresh workspace for each attempt. Run the image check once per configuration on the evaluation machine.

```python
from functools import partial
import sys

from latch_eval_tools.harness.runner import EvalRunner
from txbench import HarnessConfig, run_task
from txbench.backends import make_backend, verify_backend_vision

model = "claude:claude-opus-5-5"
budget = 24
probe = verify_backend_vision(make_backend(model, max_turns=budget))
config = HarnessConfig(
    primary_backend=model,
    max_turns=budget,
    enable_recon=True,
    enable_toolkit=True,
    enable_checklists=True,
    enable_contract_repair=False,
    enable_critic=False,
    strict_vision_gate=True,
    vision_verified_backends=(model,) if probe["vision_verified"] else (),
    total_timeout_s=300,
    contract_reserve_s=0,
    python_bin=sys.executable,
)
result = EvalRunner("eval.json").run(partial(run_task, config=config))
```

For an official run, let Latch assign the held-back tasks, run order and grader. Record the requested and observed models, pass flag, elapsed time, gross tokens including cache reads and writes, estimated cost, and raw turn count for every scheduled attempt. Include unsuccessful attempts in resource totals. Record missing terminal usage as unknown. The benchmark operator determines publication. [TxBench-PP leaderboard](https://benchmarks.bio/txbench)
