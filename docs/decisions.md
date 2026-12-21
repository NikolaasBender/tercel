# Decisions

Each decision gets an entry here when it is made. Entries are never rewritten: to reverse one, add a new entry that names the old one as superseded. Changes to [plan.md](plan.md) (the frozen plan) also go here, naming the plan section they override. The paper's method section and its "deviations from plan" paragraph come from this file.

Each entry has: **date**, **context**, **decision**, **alternatives considered**, **evidence**, **consequences**.

---

## D001 Project name: tercel

- **Date:** 2026-12-20
- **Context:** the project, the model and the website need a name. The brief rules out anything close to BitDistiller ([DD-DuDa/BitDistiller](https://github.com/DD-DuDa/BitDistiller), an unrelated sub-4-bit project).
- **Decision:** `tercel`. A tercel is a male falcon. The word comes from Latin *tertius*, "third", because the male is about a third smaller than the female. The name covers ternary weights, a smaller model, and a fast bird (the latency target).
- **Alternatives:** `trefoil` (a three-leaf plant, in the same plant-name style as quillwort), `tritfill` (descriptive). Earlier candidates dropped on collisions or fit: trillium, spackle, shim, trit, tern, inlay, grout, trowel, trine, wedge, caulk, tribit.
- **Evidence:** collision check run on 2026-12-20 against PyPI (`/pypi/<name>/json`), Hugging Face model search (first 50 results) and GitHub repository search (`in:name`, sorted by stars):

  | Name | PyPI | HF models | GitHub repos | Most-starred match |
  | --- | --- | --- | --- | --- |
  | tercel | free | 0 | 108 | tercel/spec-forge (12★) |
  | trefoil | taken | 0 | 112 | morales-gregorio/neural_trefoil_animation (21★) |
  | tritfill | free | 0 | 0 | – |
  | trillium | free | 7 | 496 | trillium-rs/trillium (391★) |
  | tern | taken | 50+ | 10,696 | ternjs/tern (4,247★) |
  | trine | taken | 19 | 2,606 | jussi-kalliokoski/trine (1,408★) |

- **Consequences:** repo `NikolaasBender/tercel`, site `nikolaasbender.github.io/tercel`. The released student will be named `tercel-0.5b` (or with a quant suffix). Nick chose this from three shortlisted options.

## D002 Trainer name: creance

- **Date:** 2026-12-20
- **Context:** the open BitDistill trainer (Phases 3–4) is a separate new repo and needs its own name.
- **Decision:** `creance`, the long line a falconer ties to a hawk during training before it flies free. It keeps the falconry theme and describes what the tool does: it trains a model that then runs on its own.
- **Alternatives:** `tercel-distill` (plain). Others checked and dropped: `falconer` (taken on PyPI, 206 GitHub repos), `mews` (taken on PyPI), `jesses`, `eyass`.
- **Evidence:** collision check on 2026-12-20: PyPI taken (small package), 0 HF models, 69 GitHub repos, most-starred amitshrivastavaa/creance (2★).
- **Consequences:** the PyPI distribution name will need a suffix (for example `creance-distill`); the import name can stay `creance`. Don't create the repo until Phase 3 work starts.

## D003 Glyph: falcon from below, read as an insertion caret

- **Date:** 2026-12-20
- **Context:** the project needs a mark for the site, the README, model cards and the paper's title page.
- **Decision:** three separate pieces. Two swept, sickle-shaped wings in ink and a diamond body in amber. Seen from below it is a falcon gliding; read as type it is the proofreader's insertion caret ‸ ("insert text here", which is what FIM does). The three pieces map to the three trits and the three FIM parts: left wing = prefix (−1), body = the filled middle (0), right wing = suffix (+1). Palette: ink `#16181d` (dark mode `#eceae4`), amber `#e3a03c` (the yellow cere and feet of a peregrine), paper `#f6f4ef`.
- **Alternatives:** six drafts are kept in [brand/explorations](../brand/explorations/) along with a contact sheet. A–C pointed down: A was a V chevron around a diamond, too much like a letter V. B and C read as a sprouting plant or a carrot. E's straight bars read as the letter M. F was close to D but its body read as a leaf. D was refined into the final mark.
- **Evidence:** rendered at 512, 64, 32 and 16 px on light and dark backgrounds; the caret still reads at 16 px, though the wings get thin.
- **Consequences:** `brand/glyph.svg` (adapts to dark mode), `brand/glyph-mono.svg` (`currentColor`), PNGs from `brand/render.py`.

## D004 Public repo, Apache-2.0, site deployed from `site/` by GitHub Actions

- **Date:** 2026-12-20
- **Context:** the project needs a GitHub page. The brief says to check the employer's policy on outside open-source work before publishing.
- **Decision:** a public repo from day one, licensed Apache-2.0 (the same as Qwen2.5-Coder, so code, teacher and student share one license). GitHub Pages is deployed by `.github/workflows/pages.yml` from `site/`, with the brand assets copied in at build time. `docs/` stays Markdown that renders on GitHub.
- **Alternatives:** private until the policy check (GitHub Pages on a private repo needs a paid plan), or Pages served from `/docs` with Jekyll (it would mix the lab notebook with the landing page).
- **Consequences:** the employer-policy check is **still open**; do it before the first upstream PR or model release. The own-repo eval set stays out of this repo (see [CLAUDE.md](../CLAUDE.md)).

## D005 Record-keeping protocol

- **Date:** 2026-12-20
- **Context:** everything done in this project goes into a paper, including the dead ends.
- **Decision:**
  1. [plan.md](plan.md) is frozen as the pre-registration. Deviations are logged here.
  2. [journal/](journal/) gets one file per working day (`YYYY-MM-DD.md`), append-only: what was done, the commands, the commits, what was seen, what went wrong.
  3. Each experiment gets a page from [experiments/_template.md](experiments/_template.md), with its protocol fixed before the run and results filled in after. Every finished run adds one line to [results-log.md](results-log.md).
  4. [paper/claims.md](../paper/claims.md) tracks each claim the paper might make, its status (hypothesis, supported, refuted, untested) and links to the evidence.
  5. Numbers carry their provenance: date, git commit, hardware, config. Estimates are labelled as estimates. A number nobody measured is never reported as measured.
- **Alternatives:** a single running notes file, as in quillwort's early days. It was rejected because it can't tell planned work from deviations, and the paper needs that distinction.
- **Consequences:** a few minutes of overhead per session. The paper's method, deviations and negative-results sections can be written straight from these files.

## D006 Plain Markdown links, not wiki links

- **Date:** 2026-12-20
- **Context:** quillwort's docs use Obsidian `[[wiki links]]`. This repo is public, and GitHub doesn't render wiki links.
- **Decision:** use relative Markdown links everywhere in this repo.
- **Consequences:** the docs still open fine in Obsidian, since it follows relative links too.

## D007 Hardware correction: the laptop is an XPS 13 9310

- **Date:** 2026-12-20
- **Context:** the plan says "XPS 13 7390". Reading the laptop's DMI data over SSH shows otherwise.
- **Decision:** record the real hardware and use it everywhere from now on. Laptop: Dell XPS 13 **9310**, Intel Core i7-1185G7 (Tiger Lake, 4 cores / 8 threads, up to 4.8 GHz, AVX2 + AVX-512), 15 GB RAM, Ubuntu 24.04.5, kernel 7.0.0-44. Workstation: AMD Ryzen 9 3950X (16 cores / 32 threads), 76 GB RAM, RTX 3090 24 GB, driver 570.195.03 (CUDA 12.8).
- **Consequences:** the target device keeps the plan's role; only its name changes. The laptop has AVX-512, which llama.cpp's CPU kernels can use. It also had only ~2 GB of RAM free when checked, so latency runs must note what else is running.

## D008 Surgery code is written in Phase 0, inside this repo

- **Date:** 2026-12-20
- **Context:** the Phase 0 parity test (E04) and throughput benchmark (E03) both need the ternary student in PyTorch: BitLinear, SubLN, export. The plan puts student surgery in Phase 3 and the trainer in the separate `creance` repo ([D002](#d002-trainer-name-creance)).
- **Decision:** write the surgery, fake-quant forward pass and direct ternary export now, under `src/tercel/student/`. They move to `creance` when that repo is created, at the latest by Phase 3. The `/infill` eval harness likewise lives under `src/tercel/eval/` until the SAFIM PR is sent, and is spun out as its own repo then.
- **Alternatives:** create both repos now. Rejected: their interfaces will change during Phase 0, and one repo keeps the record in one place.
- **Consequences:** Phase 3 shrinks to wiring a trained teacher into code that is already tested.

## D009 Quality evals run on the workstation; the laptop measures latency and spot-checks numerics

- **Date:** 2026-12-20
- **Context:** the plan says all success criteria are measured on the laptop. SAFIM has 8,781 block, 8,629 control, 310 api and 4,571 block\_v2 items, about 22k in total (datasets-server, 2026-12-20). A full run of a 0.5B model on the i7-1185G7 would take about a day per model (estimate), and Phase 0 alone has four baselines.
- **Decision:** quality metrics (SAFIM, Real-FIM-Eval, own-repo, abstain) are measured on the workstation, running the **same GGUF files** through llama-server with greedy decoding. The laptop measures latency. It also runs the fast-eval subset for each model, to confirm its CPU numerics match the workstation's within noise. Any gap larger than noise is reported.
- **Alternatives:** run everything on the laptop (too slow), or report workstation numbers without a cross-check (hides backend numerics differences, which matter for ternary kernels).
- **Consequences:** overrides "all measured on the XPS" in the plan's *Success criteria* for the three quality metrics. The latency criterion is unchanged.

## D010 Corpus: The Stack dedup v1.2, weighted toward Nick's and SAFIM's languages

- **Date:** 2026-12-20
- **Context:** Phase 1 needs a permissively licensed code corpus, weighted toward the languages Nick writes. Language counts across his repos in `~/projects`: mostly Python, then TS/TSX, Java and C++. SAFIM covers Python, Java, C++ and C#.
- **Decision:** `bigcode/the-stack-dedup` (permissive licenses only, near-deduplicated, opt-outs honored; Nick accepted the terms on 2026-12-20). Target token shares: Python 40%, TypeScript 12%, C++ 12%, Java 10%, JavaScript 8%, C# 5%, C 4%, Go 3%, Rust 3%, Shell 3%.
- **Alternatives:** `codeparrot/github-code-clean` (no gate, but older and filtered less), The Stack v2 (needs bulk download from Software Heritage).
- **Consequences:** the shares are a starting guess and are not tuned.

## D011 Shared conventions for Phase 0 and 1 work

- **Date:** 2026-12-20
- **Decision:**
  - **Python env:** `uv` with Python 3.12; dependencies live in `pyproject.toml`. To add one, run `flock /tmp/tercel-uv.lock uv add <pkg>`.
  - **Layout:** `src/tercel/{student,data,eval}`, `tests/`, `configs/` and `scripts/`. Run outputs go in `runs/` and data in `data/`, both gitignored. Local llama.cpp checkouts go in `third_party/` (gitignored); patches are exported to `patches/`.
  - **GPU:** any GPU job longer than about 2 minutes or using more than 4 GB holds `flock /tmp/tercel-gpu.lock`. Throughput measurements need exclusive use of the GPU.
  - **llama.cpp:** pinned to one upstream commit, and every number records the build. Baselines and students run on the same build ([D009](#d009-quality-evals-run-on-the-workstation-the-laptop-measures-latency-and-spot-checks-numerics)).
  - **Decoding:** greedy (temperature 0) for every quality metric.
