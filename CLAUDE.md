# tercel: instructions for agents

tercel distills Qwen2.5-Coder-0.5B into a ternary fill-in-the-middle (FIM) model that runs on a laptop CPU. Everything done here goes into a paper, so **recording is part of the job, not an afterthought**. Start at [docs/index.md](docs/index.md).

## Every session

1. Append to today's journal entry, `docs/journal/YYYY-MM-DD.md` (create it if needed). Record what you did, the exact commands, the commits, what you saw, and what failed. Dead ends belong here too.
2. Making a choice the plan didn't fix, or changing something the plan did fix? Add a numbered entry to [docs/decisions.md](docs/decisions.md). Never edit [docs/plan.md](docs/plan.md); it is the frozen pre-registration.
3. Experiments: copy [docs/experiments/_template.md](docs/experiments/_template.md), fill in **Protocol** *before* running, then **Environment**, **Results**, **Deviations** and **Takeaways**. Update the status in the [experiments index](docs/experiments/experiments-index.md) and add one line to [docs/results-log.md](docs/results-log.md).
4. A result that supports or refutes something in [paper/claims.md](paper/claims.md): update that claim's status and link the evidence.
5. A milestone changes the project's status: update the "Where things stand" section of `docs/index.md` and the status in `site/index.html`.

## Rules

- Never report a number you didn't measure. Label estimates as estimates. Every measured number carries its date, git commit, machine and config.
- Configs that produce results are committed files, not command-line edits that live only in shell history.
- Figures come from committed scripts.
- Use relative Markdown links, not `[[wiki links]]` ([D006](docs/decisions.md#d006-plain-markdown-links-not-wiki-links)).
- Keep these out of git: data shards, checkpoints, run directories (`data/`, `runs/`, `checkpoints/`), and **the own-repo eval set** (it comes from private code). Numbers that matter get copied into the experiment pages.
- Exclude Codeforces-derived code from all training data (SAFIM is built from it).

## Names

- **tercel**: the project, the site and the released student model.
- **creance**: the open BitDistill trainer, a separate repo created when Phase 3 starts ([D002](docs/decisions.md#d002-trainer-name-creance)).
- Brand assets are in `brand/`. Regenerate the PNGs with `uv run --with cairosvg --with pillow python brand/render.py`.

## Machines

- **Training:** the workstation with an RTX 3090 (24 GB). Nothing is rented.
- **Target:** laptop XPS 13 9310 (i7-1185G7), CPU only, running llama-server + llama.vscode; `ssh nick@100.100.56.103`, work dir `~/tercel/`, lock `~/tercel/laptop.lock` ([D007](docs/decisions.md#d007-hardware-correction-the-laptop-is-an-xps-13-9310)).
- **Workstation RAM is faulty** until [after-ram-fix.md](docs/after-ram-fix.md) step 0 is done. Don't trust or produce results there before that.
- **GPU:** every CUDA process holds `/tmp/tercel-gpu.lock` for its whole lifetime. `tercel.eval.client` takes it automatically.
