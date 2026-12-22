<div align="center">
  <img src="assets/kusudama.webp" alt="A sphere of folded indigo and ivory paper flowers" width="172">
  <h1>Kusudama</h1>
</div>

Kusudama is Papercrane’s agent harness for therapeutics research. Give it a research question and a directory of assay data. It stages a copy for the model, checks that the data stay intact, and validates the answer against the fields your task requires. The run report includes the answer, elapsed time, and token use when the provider reports it.

## Install

Use Python 3.10 or later and uv.

```sh
git clone https://github.com/papercrane-bio/kusudama.git
cd kusudama
uv venv
source .venv/bin/activate
uv pip install -e '.[tui,bio]'
```

## Run a task

With Claude Code installed and signed in, run a task from a text file. List the expected JSON fields between `<EVAL_ANSWER>` and `</EVAL_ANSWER>` in the task file.

```sh
kusudama run --prompt-file task.txt --data-dir ./data --backend claude --out run.json
```

Run `kusudama tui` to inspect a dataset or open a saved run in the terminal. The [architecture guide](kusudama/ARCHITECTURE.md) describes the Python interface, supported model backends, and how Kusudama checks a run.

## License

Kusudama is available under the [MIT License](LICENSE).

<p align="center">
  <a href="https://papercrane.bio"><img src="assets/papercrane.svg" width="172" alt="Papercrane"></a>
</p>
