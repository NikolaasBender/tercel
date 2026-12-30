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

## D012 Artifact integrity checks after silent bit flips on the workstation

- **Date:** 2026-12-20 (about 23:00 EST)
- **Context:** silent single-bit corruption on the workstation, found by SafimBaselines (items 1–3) and Student (item 4):
  1. A bf16 GGUF conversion of Qwen2.5-Coder-0.5B had two values in `blk.0.ffn_up` that differed from the HF safetensors by one bit each (0x7CE0 vs 0x3CE0, 0xFA9B vs 0xBA9B; bit 14 in both cases). `llama-quantize` then aborted on an inf.
  2. Repeating the same conversion gave a different sha256 each time, and one run died silently in the middle of a write.
  3. A freshly downloaded `Qwen2.5-Coder-1.5B/model.safetensors` hashed to `550bec2f…`, against its LFS sha256 `535485b2…` from the HF API. The mismatch was stable across re-reads, so the file was corrupted when it was written. The parent re-hashed the cached file independently and got the same result. Pitfall for anyone checking: huggingface\_hub 2.8 names shared cache blobs by their **xetHash**, not their sha256, so the filename can't be used as the expected hash. Doing that caused a brief false alarm about the 0.5B file, which matches its LFS sha256 `aff8914e…`.
  4. Student saw the same thing in CPU arithmetic under load (load average about 64 on 32 threads). A bool-mask `.sum()` over 358M codes came out at about 7.04e13, the true count plus 2^46. In a 200-trial repro of `(a != b).sum()` on a 4864×896 mask, one trial returned `0xa000000001f4` instead of 500 (`0x1f4`); bits 45 and 47 were set. `count_nonzero` on the same mask gave the correct count.

  Bit 14 of a bf16 that sits at byte offset 4 of a 64-bit word is bit 46 of that word, so all four observations cluster around bits 45–47. That pattern fits one marginal memory data line, or an unstable memory or CPU overclock, better than a software bug. The workstation's RAM is non-ECC, and the kernel has no EDAC memory controller registered, so `dmesg` cannot report memory errors. The total of 82 GB suggests mixed DIMMs; that is unconfirmed, since `dmidecode` needs root.
- **Decision:** until the hardware is cleared:
  - Every downloaded file is checked against its published sha256.
  - Every artifact made by a deterministic transform (GGUF conversion, quantization, ternary export, tokenized shards) is hashed. Anything used downstream is either produced twice with matching hashes, or verified against its stored checksum when reloaded.
  - Corrupted files are moved to `data/quarantine/`, not deleted, and the details go in the work logs.
  - A userspace RAM pattern test (`scripts/ramtest.py`) runs on the workstation, and Nick is asked to run memtest86+ and check the memory overclock (XMP/EXPO, mixed DIMMs).
- **Consequences:** threats to validity in the paper, and a hardware gate before any training run. No training starts until the RAM tests clean, or the memory is underclocked or replaced and then tests clean. Training runs keep periodic checksums of their checkpoints.
- **Confirmation, 2026-12-20 23:15:** the userspace test failed, with 6 bad words in 6 passes over 16 GiB (log `runs/ramtest/2026-12-20-16g.log`). The flipped bits were 41, 44, 45 and 46 in single-bit words, and one word had 8 bits flipped (bits 42–61). The failures cluster: 3 failing words lie within 1 KiB of each other (words 310528091–310528211), and 2 more within 2 KiB of each other (words 1821261417–1821261537). That points to weak physical regions. More evidence from the agents' work logs:
  - the same file on disk hashed three different ways in about 15 minutes through the page cache (Inference);
  - F32 conversions of bf16 data had nonzero low mantissa bits (Inference);
  - host gcc crashed with internal compiler errors in 5 different files (Inference);
  - 6 flipped bits sat in a cached Q8_0 GGUF (Data);
  - Stack parquet files that match their sha256 on disk decoded to 23–25 rows with wrong hashes on each read (Data).

  Nick reports the RAM is an old mixed set, probably 2×16 + 2×32 GB. **Every number produced on the workstation on 2026-12-20 is marked pre-fix and untrusted.** All work products must be regenerated after the fix. Code and tests carry over; they were run twice each.

## D013 Ternary storage in GGUF, and SubLN as optional tensors on `qwen2`

- **Date:** 2026-12-20
- **Context:** the plan assumed TQ2\_0/TQ1\_0 for every ternary linear. Their 256-value blocks only fit rows that are a multiple of 256. Qwen2.5-0.5B's hidden size is 896 = 3.5 × 256, so only `ffn_down` (input width 4864 = 19 × 256) fits. Stock `llama-quantize` silently falls back to Q4\_0 for the other matrices, and Q4\_0 cannot store {−s, 0, +s} exactly: one sign comes back as −0.875·s. A Q6\_K embedding is impossible for the same reason (it also uses 256-value blocks).
- **Decision:**
  - Use TQ2\_0 where rows are multiples of 256 and Q2\_0 elsewhere. TQ1\_0 + PTQ1\_0 is the smaller option.
  - Keep the per-tensor fp32 scale as a separate `<tensor>.scale` tensor, use a Q8\_0 tied embedding, and keep q/k/v biases and SubLN weights in F32.
  - The architecture stays `qwen2`, with optional `attn_sub_norm`/`ffn_sub_norm` tensors and a `qwen2.activation_int8_per_token` flag. This keeps `/infill`, the FIM presets and the tokenizer working; an old build refuses the file rather than producing silent garbage.
  - The upstream choice between this and a new arch stays open in [llama-cpp-design.md](llama-cpp-design.md). The patch series is in `patches/llama.cpp/0001–0004` (pinned to `6a72ead8`).
- **Alternatives:** pad rows to 1024, Q4\_0 with d = s/7, a new quantization type.
- **Evidence:** Inference's work log. The dummy student's GGUF is 249.6 MB, against 397.8 MB for the 0.5B Q4\_K\_M baseline. File sizes are deterministic, so they are unaffected by the RAM fault.
- **Consequences:** the plan's "~200 MB" becomes ~250 MB with a Q8\_0 embedding. Laptop speed of Q2\_0 and of the per-token activation quantizer is unmeasured. A first workstation run decoded at 1.47 s/token under heavy load; this needs a laptop llama-bench before E02 or E12 use it.

## D014 Gate 0 parity is judged on a briefly trained student, not the untrained dummy

- **Date:** 2026-12-20
- **Context:** the plan's Gate 0 asks the untrained dummy student to pass parity (top-1 ≥ 99%, mean KL < 0.01). After surgery, the untrained model is numerically chaotic under per-token int8 activations: two PyTorch evaluations that differ only in fp32 vs fp64 already give top-1 0.441 and mean KL 0.526. No runtime can meet the thresholds on it. With the activation quantizer off, llama.cpp F32 (exact attention, F32 KV) matches PyTorch at top-1 0.99988 and KL 6.3e-9 over 8,587 positions, which is the fp32/fp64 floor. The stock model at default settings gives 0.9993 / 2.1e-6. These runs are pre-fix (D012), so they count only as debugging evidence.
- **Decision:** parity for Gate 0 is measured on the student exported from E03's 30-minute run. Report it at llama-server's default settings (flash attention auto, F16 KV), with an exact-attention diagnostic run alongside. The "serves `/infill` on the laptop" half of Gate 0 still uses the dummy.
- **Alternatives:** loosen the thresholds for the dummy. Rejected, because thresholds calibrated on a chaotic model mean nothing.
- **Consequences:** overrides the plan's Gate 0 wording ("the dummy student … passes parity"). Gate 0 now depends on E03's 30-minute run, which in turn waits for the RAM fix.

## D015 Evaluation protocol details

- **Date:** 2026-12-20
- **Decision** (evidence in the SafimBaselines and EvalSets work logs):
  - **SAFIM primary mode `infill`.** The request is what llama.vscode 0.0.82 sends, built by `infill_format.vscode_request`, on a server started with the extension's preset (`-b 1024 -ub 1024`, which gives 768 prefix and 254 suffix tokens). Settings: greedy, no `t_max_*` limits, `cache_prompt` off, one completion.
  - **SAFIM post-processing.** Only llama.vscode's leading-space removal runs before SAFIM's own post-processing and execution. The extension's full display filtering is scored separately as `passed_vscode`. A `standard` mode (SAFIM's own prompt) is kept for comparison with published numbers.
  - **Parallel slots.** Greedy outputs differed between runs with 8 server slots but were repeatable with 1 slot (pre-fix smoke test). After the fix, measure 1-slot vs 8-slot agreement on the fast subset; if it is below ~99%, evaluate with 1 slot.
  - **Fast subset.** 1,060 SAFIM ids (block 300, control 300, api 310, block\_v2 150; seed 20261220, chosen without looking at any model output), plus EvalSets' own-repo and abstain ids.
  - **Own-repo and abstain scoring.** Score what the editor would display. "Editor" decoding keeps llama.vscode's sampler chain but takes the top token, so the extension's built-in "stop if unsure" behaviour is kept; plain argmax is reported as secondary. Exact match is reported strict and normalized.
  - **Real-FIM-Eval scoring.** Character-level perplexity of the true middle via forced decoding on llama-server (a grammar forces the exact middle tokens), with editor-style context truncation. Absolute values are not comparable with the AST-FIM paper's.
  - **Single GGUF source.** Baseline GGUFs are built on the laptop: every download hash-checked, every output built twice and byte-identical. These files serve both quality and latency. The bf16 file's tensor data matches the workstation conversion byte for byte.
- **Deviation:** SAFIM's published protocol samples at temperature 0.2; we use greedy ([D011](#d011-shared-conventions-for-phase-0-and-1-work)).

## D016 E02 measures the editor as shipped

- **Date:** 2026-12-21
- **Context:** llama.vscode 0.0.82's defaults are expensive on a CPU:
  - it requests 3 completions per suggestion, which `--cache-reuse` can't share, so each prompt is processed three times;
  - after each suggestion it sends a speculative "future" request on the same server slot;
  - each keystroke recomputes the suffix (170–260 tokens), because the typed text sits before it in the prompt.
- **Decision:** E02's metric is the round-trip time of the main `/infill` requests in a replay of the extension's request logic as shipped: cancellation, client cache, future requests, ring buffer and warm-up. The replay covers 9 sessions and 3,436 keystrokes on Nick's files. Two changes to the extension's recommended server flags: `-dt 0.1` is dropped because this llama.cpp build rejects it, and an idle-load check runs before each model. One completion per request (`--n-cmpl 1`) is a secondary, labelled measurement.
- **Consequences:** the student is judged against the editor as people actually run it. The replay still has to be checked against a real capture from Nick (E02 page); the open question is whether cursor moves also trigger requests.

## D017 Phase 1 data settings

- **Date:** 2026-12-20
- **Decision** (evidence and pilot counts in [data.md](data.md)):
  - **Competitive programming.** Remove competitive-programming code broadly, not only Codeforces, using path signals (judge names, problem ids such as `1669F/`) and content signals (judge URLs, stdin-solution templates). A date cutoff is not enough: The Stack contains `codeforces.com/1669F/solution.py` (contest 1669, April 2022) even though its window ends 2022-03-31.
  - **Decontamination.** Drop files whose 13-gram containment is ≥ 0.5 in either direction against SAFIM, Real-FIM-Eval or the own-repo files; ignore n-grams that appear in more than 10 eval documents. Also exclude the Real-FIM-Eval repos and any repo named like one of Nick's.
  - **FIM settings:**
    - FIM rate 0.9 for teacher, distill and val, 0.5 for warm-up;
    - 5% SPM, since llama-server sends PSM unless started with `--spm-infill`;
    - 30% random spans (log-uniform lengths);
    - 7% abstain examples whose target is only `<|endoftext|>`;
    - middle capped at 256 tokens;
    - sequence length 4096.
  - **Extra context.** Ring chunks come from other files of the same repo, with synthetic absolute paths. The splits are repo-disjoint.
  - **Integrity check.** Every Stack row's git blob sha1 is checked. After the fix, rows that decode identically on two reads are accepted even if their sha1 doesn't match, because about 1% of C# files never match (The Stack re-encoded them).
- **Deviation from the plan:** `gonglinyuan/ast_fim` returns 404, so AST-FIM was re-implemented from the paper. The planned upstream PR to ast\_fim (Phase 1 open-source output) can't happen as written; the `/infill` formatter and abstain sampler will be offered another way, to be decided.
- **Open:** 54% of pilot FIM examples had no extra-context chunks because the pilot saw only one shard per language. Re-measure on the full scan.

## D018 Privacy of the own-repo eval data

- **Date:** 2026-12-21
- **Decision:** own-repo items, abstain items from Nick's code and latency session text stay in `evals/own-repo/` (gitignored). The per-file manifest (`evals/manifests/ownrepo-files.json`: paths, sha256 and git blob ids, no code) is also kept out of the public repo until Nick decides; decontamination reads it locally. Committed configs carry only repo names, commits, file hashes and line numbers. The parity prompts are excerpts of llama.cpp source (MIT) at the pinned commit.

## D019 Employer-policy check closed

- **Date:** 2026-12-21
- **Context:** the plan's "Before publishing" note, and D004, left the employer-policy check open.
- **Decision:** Nick confirmed that his employer has no say over this project. Upstream PRs, Hugging Face releases and the paper can go ahead on the project's own gates.
- **Consequences:** publishing now depends only on technical gates, on [D018](#d018-privacy-of-the-own-repo-eval-data) for private data, and on re-authoring the patch commits.

## D020 XMP off didn't fix the RAM; one chip on one DIMM is bad

- **Date:** 2026-12-21
- **Context:** Nick turned XMP off and kept all four DIMMs. Boot started 20:13 EST; MemTotal is still 80,202,648 kB.
- **Evidence:** `scripts/ramtest.py` ran as 6 parallel processes of 9 GiB × 6 passes, alongside 20 `yes` CPU burners (logs `runs/ramtest/2026-12-21-postxmp-p{1..6}.log`). Five processes were clean. Process 2 found **15 bad words**, all within one ~30 KiB region (virtual offsets 0x1522d0a08–0x1522d7f18). The same words failed again on later passes: word 709209579, for example, failed in passes 0, 2 and 4. The flipped bits were only 44, 46 and 47, and the "zeros" pattern never failed. Bits 41–47 make up byte lane 5 of the 64-bit word, which on a standard non-ECC DIMM comes from a single chip. Together with the 2026-12-20 flips (bits 41–47), this points to one defective chip, not timing. Also, the 82 GB total doesn't fit Nick's guess of 2×16 + 2×32 GB.
- **Decision:** Nick runs memtest86+ (`sudo apt install memtest86+`, then boot its GRUB entry) to get physical addresses and confirm, then removes or replaces the bad stick. Until a post-remedy ramtest is clean, D012's restrictions stay in force.
- **Alternatives:** the kernel's `memtest=4` boot option, which reserves the bad pages it finds; pair-by-pair DIMM removal.
- **Own-repo manifest:** Nick chose to keep it fully private, so [D018](#d018-privacy-of-the-own-repo-eval-data) stands with no public commitment hash.

## D021 tercel editor preset: 8 ring chunks, 4,096-token training sequences

- **Date:** 2026-12-22
- **Context:** the real llama.vscode capture (journal 2026-12-22) showed the ring buffer filling to its default 16 chunks within minutes. Real prompts reached 7,198 tokens, 6,412 of them extra context (about 400 tokens per chunk). D017's 4,096-token training sequences can't hold that. E02 also showed that time to suggestion is dominated by prompt processing (C15).
- **Decision** (Nick, from three options):
  - **Preset:** the comparison runs llama.vscode with `ring_n_chunks = 8` for both the baseline and the student. The extension's default is 16.
  - **Training data:** stays at 4,096-token sequences, with ring sizes drawn up to 8 (`configs/data.toml [vscode]`). 8 chunks (~3.2k tokens) plus the server's 768-token prefix and 256-token suffix budgets and up to 256 middle tokens can still exceed 4,096. When it does, the formatter drops the oldest chunks whole. The data report gives the share of examples where that happened (`chunks_dropped_to_fit`), and the share of examples with the full ring.
  - **Eval sets:** the own-repo and abstain sets switch to 8 chunks (`ownrepo-v2`, `abstain-v2`).
  - **E02:** the latency reference is re-measured at 8 chunks.
  - **New experiment E15:** latency and quality at 4, 8 and 16 chunks.
- **Alternatives:** 8,192-token sequences that match the default editor (about half as many FIM examples per token, and lower throughput, which wasn't measured); keeping 4,096 and dropping chunks in training only (a mismatch between training and deployment).
- **Consequences:** overrides [D016](#d016-e02-measures-the-editor-as-shipped) ("the editor as shipped") for the ring size only. Every other extension default stays. The ring setting becomes part of the tercel preset that ships to llama.vscode (plan output "Preset for the student"). The paper has to report it, with E15 showing what it costs in quality and gains in latency. E02 run 2 (16 chunks) is kept as the as-shipped reference.

## D022 The bad DIMM: one TEAMGROUP-UD4-3200 32 GB stick (pending a swap check)

- **Date:** 2026-12-22
- **Context:** Nick ran `sudo scripts/dimm_check.sh` (2 rounds × 6 passes, 8 testers covering about 85% of available RAM, with CPU burners) on three DIMM layouts. History is in `runs/ramtest/dimm-hunt.tsv`.
- **Inventory** (`dmidecode -t 17`): 2 × 8 GB Corsair `CMK16GX4M2B3000C15` in DIMM 0 of channels A and B, and 2 × 32 GB `TEAMGROUP-UD4-3200` in DIMM 1 of channels A and B. That's 80 GB in total, which explains the 82 GB `lsmem` figure; Nick had remembered 2×16 + 2×32. With XMP off, the speed is 2133 MT/s with all four installed and 2400 MT/s with only the 32 GB sticks.
- **Evidence:**

  | Layout | MemTotal | Verdict | Bad words | Byte lanes (bit counts) |
  | --- | --- | --- | --- | --- |
  | all 4 (2133 MT/s) | 80.2 GB | FAIL | 959 | 5: 1,336 · 6: 338 · 7: 394 |
  | 2 × 32 GB only, DIMM 1 of A and B (2400 MT/s) | 63.7 GB | FAIL | 868 | 5: 1,168 · 6: 198 · 7: 253 |
  | one 32 GB, channel A DIMM 1 ("close red slot") | 31.8 GB | FAIL | 947 | 5: 1,286 · 6: 324 · 7: 408 |

  - In every layout the flips fall only in bits 40–63, most of them in byte lane 5. They concentrate in a few physical 1 MiB regions: about 740 of the bad words in one region per run, and 3–5 distinct regions in all.
  - Failures appear in round 1 of every run. Under sudo there are far more of them than in the 2026-12-21 non-root test (15). This is a larger test (85% of memory), and it re-tests the same weak rows across 6 patterns.
- **Decision:** the single TEAMGROUP 32 GB stick tested in channel A DIMM 1 fails on its own, so it is the prime suspect. One check is still missing to rule out the slot or channel A of the memory controller: the *other* 32 GB stick alone in the same slot should PASS. After that, run without the bad stick (2 × 8 + 1 × 32 = 48 GB, or replace it; TEAMGROUP desktop memory normally carries a lifetime warranty), then do the final 3-round check (`after-ram-fix.md` step 0).
- **Consequences:** D012's restrictions stay until the final check passes.

## D023 Hardware cleared: 48 GB without the bad stick; D012 restrictions lifted

- **Date:** 2026-12-22
- **Evidence** (`runs/ramtest/dimm-hunt.tsv`):
  - **Swap check:** the other TEAMGROUP 32 GB stick alone in the same slot (channel A DIMM 1, 13:30 EST, sudo, 2 rounds) gives **PASS, 0 bad words**. This confirms the removed stick, not the slot, was bad.
  - **Final layout:** 2 × 8 GB Corsair `CMK16GX4M2B3000C15` (DIMM 1 of A and B) plus 1 × 32 GB TEAMGROUP (channel B DIMM 0), 48,221,092 kB, 2133 MT/s. It passed Nick's 2-round sudo run (14:17 EST) and the parent's 3-round non-root run (14:18–14:29 EST, 0 bad words, `runs/ramtest/dimm-20261222-141805`).
  - **Test suite:** passed twice after the fix (56 passed, 1 skipped each time).
- **Decision:** D012's stop on results and artifacts is lifted. Its integrity practices stay as good practice: published hashes, double-produce-and-compare for artifacts used downstream, tests run twice. Everything marked pre-fix is regenerated per [after-ram-fix.md](after-ram-fix.md).
- **Consequences:**
  - The workstation now has 48 GB (was 80), so data-build and eval parallelism shrink.
  - The bad stick is out. Replace it under warranty to get back to 80 GB, then re-run `dimm_check` (`ROUNDS=3`) after installing the replacement.
  - The laptop is offline, so the baseline GGUFs are rebuilt on the workstation (double conversion) and become the E01 source. The tensor data is compared with the laptop files when the laptop returns. This partly overrides [D015](#d015-evaluation-protocol-details) ("laptop GGUFs as single source").

## D024 Tokenization follows llama.cpp: no Unicode normalization

- **Date:** 2026-12-22
- **Context:** Data2 found that the HF Qwen2.5 tokenizer applies NFC normalization to its input, while llama.cpp `6a72ead8` does not (checked against the server's `/tokenize`). For example, U+2000 becomes U+2002, and `e`+U+0301 becomes `é`. `InfillTokenizer`, which uses the HF tokenizer, therefore produced token ids the server never sees for any non-NFC text. It turned up when the pilot's validate step found one left-to-right window that wasn't a substring of its source file. The 678/678 token-exact `verify_infill` result from 2026-12-20 didn't catch it, because none of its requests contained non-NFC text.
- **Decision:** contract C4's tokenization is llama.cpp's. `src/tercel/infill_format.py` sets `normalizer=None` on both of its tokenizer copies, and a regression test covers non-NFC input. Everything rendered through `InfillTokenizer` is regenerated with the fix: training shards (Data2), eval items whose token-count filters could change (Evals2), and `configs/parity_prompts.jsonl` (Inference2). Each reports whether its hashes changed.
- **Evidence:** in the pilot scan (shard 0 of each language, 25% of repos), 33 of 228,259 kept files (0.0145%) contain non-NFC text: Python 7, Rust 5, Shell 5, Java 4, JavaScript 4, TypeScript 4, C++ 2, C 1, Go 1, C# 0. It was found through 1 of 1,200 validate samples (`kiwi0fruit/open-fonts`, `sourcing_code_pro.py`, U+2000→U+2002). The count for the full corpus is in Data2's report.
- **Downstream checks:** `configs/parity_prompts.jsonl` re-rendered with the fix keeps sha `10d1bcb6…` (no non-NFC prompts; Inference2). The eval sets, rebuilt twice more with the fix, keep every hash and change 0 items; none of the 356 own-repo files has non-NFC text (Evals2). Only the training shards change.
- **Consequences:** the student trains on exactly the token ids the server will feed it. The throughput benchmark tokenizes with the raw HF tokenizer (`scripts/bench_throughput.py`), which is harmless for a throughput measurement. Any future trainer must read its token ids from the shards, not re-tokenize.

## D025 Training budgets from post-fix E03; deterministic exports

- **Date:** 2026-12-22
- **Evidence:** E03 was re-run on the repaired workstation (Student2):
  - distillation 5,366 tok/s at 2048 × 8 in the sweep, and 5,490 tok/s (474M tokens/day) over the 30-minute run;
  - fine-tuning 10,246 tok/s (885M/day) at 2048 × 2 without checkpointing.

  That's 2–12% below the pre-fix figures, with identical memory and identical GPU clocks, temperature and utilisation. Power was about 6 W lower. The likely cause is host-side, either the 3-DIMM 2133 MT/s layout or co-running agents (host load 13–35), and it wasn't separated. The first two exports of the same model differed only in the order of keys in the safetensors header metadata.
- **Decision:**
  - **Planning budgets:** 474M tokens/day for distillation and 885M/day for fine-tuning, ±10% for host load. A 0.5B-token distillation run takes about 1.05 days, 1B about 2.1 days. The plan's estimates (430M and 580M) are superseded.
  - **Exports are deterministic:** `export.py` canonicalizes the header (sorted metadata keys). Every export is checked by double export or by a reload-and-rewrite round trip before anything consumes it.
  - **Training runs** save their summary before the export step, so a failed export check no longer loses the run summary.
- **Open:** a re-time of 2048 × 8 on an idle host would separate the DIMM layout from host load. It's optional; do it only if throughput becomes the bottleneck.

## D026 Build acceptance, thread-count invariance, and how Gate 0 parity is judged

- **Date:** 2026-12-22
- **Context:** Inference2's post-fix work.
  - All four llama.cpp builds were rebuilt from clean directories, with no compiler crashes (pre-fix: 4 in 5 attempts).
  - Fork and upstream give bit-identical logits on all 155,134 positions of the 200 parity prompts (regression check passes).
  - llama.cpp logits are bit-identical at 16, 8 and 3 threads, and the PyTorch reference at 16, 8 and 4.
  - A 3-prompt smoke test of the briefly trained student (608 steps; 1,695 positions; not a result) gave top-1 0.868 and mean KL 0.0237 for the Gate 0 configuration, against thresholds of ≥ 0.99 and < 0.01. Turning the llama.cpp-side activation quantizer off gave 0.881 / 0.0158. The reference's mean entropy is 5.17 nats.
- **Decision:**
  - **Builds:** a build counts only after `scripts/llama.sh --verify cpu|cuda` (two O_DIRECT reads of every binary agree with its `SHA256SUMS`). Bytecode caches (`.pyc`) count as derived artifacts and are purged after any memory fault.
  - **Threads:** changing the llama.cpp or PyTorch thread count is not a protocol deviation for E04, since both are measured bit-invariant.
  - **Gate 0 thresholds stay fixed.** If the full runs confirm the smoke signal, the thresholds are not loosened before the fp32-vs-fp64 noise floor of this student is measured.
    - If PyTorch disagrees with itself at a comparable level, the student is still too undertrained or uncertain for a logit-parity gate (C14), and the next step is a longer-trained student.
    - If the llama.cpp gap is clearly above the noise floor, the diagnostic groups (activation quantizer on/off, exact attention, KV type, embedding type) locate it and the fix goes into the fork.
- **Consequences:** Gate 0's parity half stays open until the grouped runs and the noise floor are in (`runs/inference2/chain-e04b.log`).

## D027 Quality evals run on single-slot servers: multi-slot batching breaks greedy determinism

- **Date:** 2026-12-22
- **Evidence:** the GPU slot check, measured by Evals2's queue (`runs/safim/slotcheck-20261222/`, `runs/e01-20261222/slot-decision.json`, finished 22:22 UTC). Setup: 0.5B Q4\_K\_M, the 1,060-item SAFIM fast subset, greedy decoding, CUDA upstream `6a72ead8`, two repeats per arm.

  | Comparison | infill: same raw output | infill: same pass/fail | standard: same raw output | standard: same pass/fail |
  | --- | --- | --- | --- | --- |
  | 1 slot vs 1 slot (repeat) | 1,060/1,060 | 100% | 1,060/1,060 | 100% |
  | 1 slot vs 8 servers × 1 slot | 1,060/1,060 | 100% | 1,060/1,060 | 100% |
  | 1 slot vs 8 slots | 77.8% / 76.0% | 97.4% / 97.2% | 70.2% / 70.8% | 97.5% / 97.4% |
  | 8 slots vs 8 slots (repeat) | 77.5% | 97.9% | 72.4% | 97.5% |

  Pooled agreement between 1 and 8 slots is 73.7%, far below the ~99% bar from D015. Pass counts with 1 slot: 416 (infill) and 381 (standard), the same on every 1-slot run. With 8 slots they drift to 416–418 and 375–377.
- **Decision:** every quality metric (SAFIM, Real-FIM-Eval, own-repo, abstain) runs on servers with **one slot each**. Throughput comes from running 8 one-slot servers in parallel, which is measured bit-identical to a single server. Latency measurements (E02, E15) keep the editor's shipped multi-slot server, because they measure the deployed behaviour rather than a deterministic score.
- **Consequences:**
  - Results are reproducible bit for bit.
  - About 2.5% of items flip pass/fail just from batching, which sets the noise floor for comparing models under multi-slot serving. Any comparison between tercel and a baseline at the 1–2 point level must use single-slot runs.
  - This is a methods finding for the paper (C16).

## D028 Phase 1 post-fix data: drop integrity mismatches, deterministic build artifacts

- **Date:** 2026-12-22
- **Evidence** (Data2; [data.md](data.md)):
  - **Corpus:** the first verification pass found 15 corrupt Stack parquets out of 1,164, with 21 flipped bits. 17 sit in byte 5 of an 8-byte word and 16 are bit 46, the same lane as the bad DIMM (D020). After re-download, all **1,164 match their published sha256**.
  - **Reproducibility:** the eval index rebuilt twice to `48374e06…`, identical to pre-fix (its inputs didn't change). `verify_infill` is 688/688 token-exact, including the 8-chunk ring and non-NFC text. The pilot was built twice byte-identically (manifest `96064427…`), and validation passed 1,200/1,200.
  - **Full scan:**
    - 99.06M files → 15.73M candidates (81.6 GB) → **14.43M kept (91.7%, 56.8 GB)**.
    - Decontamination removed 9,020 files for Real-FIM-Eval, 253 for SAFIM and 27 for own-repo.
    - The integrity check removed 35,315 (0.22%; 21,656 of them C#, about 1.1% of C# candidates).
    - 2,067 kept files (0.0143%) contain non-NFC text (D024).
    - Single-file repos hold only 2.2% of kept files, and 84% of kept files are in repos with at least 9 kept files.
- **Decision:**
  - **Integrity check:** files whose decoded content fails the git-blob sha1 check are dropped. The mismatches are the same in every build and none is explained by re-encoding the content, so D017's "accept if two reads agree" exception isn't used. The data card reports the bias against C#.
  - **Deterministic build artifacts:** the manifest has no timestamp, stats and report are written with sorted keys, and validation streams row groups (at full scale the old validator would have needed more than 12 GB).
  - **Multi-file repos:** they get no preference unless the full build's report still shows a high no-chunk share.
- **Consequences:** the D021 effects on the pilot: 4.0–4.9% of FIM examples have a full 8-chunk ring (pre-fix with 16 chunks: 0.3%), and 0.6–1.5% had chunks dropped to fit 4,096 tokens. Mean example length is about 950 tokens. The full shard build runs under the 12 GB cap once E04 finishes.

## D029 Quality-eval servers: no host prompt cache, 16k context, memory-capped queue

- **Date:** 2026-12-22
- **Context:** the 17:26–17:38 OOM storm (journal). Each one-slot CUDA llama-server held about 3 GB of anon RSS. Evals2 traced this to llama-server's host-RAM prompt cache (`--cache-ram`, 8 GiB per server by default), which keeps filling even with `cache_prompt: false`. In a one-server test over 80 requests, RSS reached 1,003 MiB and was still growing with the default; with `--cache-ram 0` it held at 240 MiB.
- **Decision:**
  - **Server flags:** every quality-eval server runs `--cache-ram 0 -c 16384`. The longest prompt in any eval set is 15,866 tokens (SAFIM `standard`) plus 128 generated, so nothing is truncated.
  - **Queue:** at most 4 one-slot servers, run inside `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 --unit tercel-e01`.
  - **Determinism check:** outputs are identical to the earlier settings. SAFIM fast subset 1,060/1,060 in both modes; own-repo ring 16 800/800; Real-FIM fast 200/200 log-probs bit-identical.
  - **Latency is different:** latency measurements (E02, E15 latency) keep the editor's shipped server flags, because they measure the deployed behaviour.
- **Consequences:** the Q4\_K\_M Real-FIM run and the ring-4 and ring-16 runs made with the old flags stand, since the outputs are identical. The scope's peak memory was 1.6 GB at the restart.

## D030 Gate 0 status: serving passed, parity waits for E16; prompt-processing speed is now the main risk

- **Date:** 2026-12-23
- **Evidence:**
  - **Noise floor:** PyTorch fp32 vs fp64 on the 608-step student gives top-1 0.884 and mean KL 0.0148 (50 prompts).
  - **Kernel's per-row int8 activation path** (fork patches 0005–0006, gated on `qwen2.activation_int8_per_token`):
    - Bit-identical to upstream on stock Qwen: 155,134/155,134 positions (`runs/parity/regression-rowq/summary.json`).
    - With an F32 embedding and exact attention, it tracks the noise floor: 0.883 / 0.0149 after 80 of 200 prompts.
    - With the Q8\_0 embedding: 0.857 / 0.0238.
    - The 200-prompt run was killed by its own 8 GB cgroup cap at 80 prompts (03:06 EST). The cap did its job: nothing else was hit.
  - **Laptop `llama-bench`** (i7-1185G7, 4 threads, pp512 / tg128, old fork path):
    - the student processes prompts at 278.5 tok/s against 364.8 for Q4\_K\_M (−24%);
    - it generates at 94.7 tok/s against 77.3 (+22%).
  - **Workstation benches** ran under load averages of 40–45 and are too noisy to compare paths.
- **Decision:**
  1. Gate 0's serving half is **passed**. Its parity half stays open until E16 provides a student whose fp32-vs-fp64 noise floor is itself within the D014 thresholds. That parity run uses the per-row path, now the default in the shared fork branch.
  2. **Prompt-processing speed is the main technical risk for C04.** Editor latency is mostly prompt processing (C15), and the ternary student is currently 24% slower at it than Q4\_K\_M.
     - **Next kernel task:** an int8 × ternary GEMM for prompt batches on x86. The laptop has AVX512-VNNI (`avx512_vnni`, `avx512_vbmi`, `avx512bw`). The per-row int8 activations make this exact.
     - **Measure:** laptop pp512, against Q4\_K\_M under identical conditions.
     - **Target:** pp at least equal to Q4\_K\_M while keeping parity.
  3. The Q8\_0 embedding costs measurable parity (0.857 against 0.883 with F32). Whether to ship F16/Q8\_0 or a better embedding format is decided by quality and size in Phase 6, not by parity alone.
- **Consequences:** Phase 2 (teacher) can start in parallel. It needs no ternary inference and has the data it needs (teacher shards). The plan's "nothing trains until Gate 0" was meant to protect against an un-servable student, and the student is servable; parity is now gated only by student maturity, so the teacher fine-tune isn't blocked by it. This is a deviation from the plan's ordering and Nick has to confirm it.

## D031 E01 bars for the student, and how the fast subset is used

- **Date:** 2026-12-23
- **Decision** (Evals2's E01 analysis):
  - **Student bars** (0.5B Q4\_K\_M):
    - SAFIM `infill` average of block, control and api ≥ **39.00**;
    - own-repo-v2 EM (`editor`) ≥ **24.00**;
    - unwanted-suggestion rate (`editor`) ≤ **29.62%**;
    - median time to suggestion (8 chunks) ≤ **2,050 ms**.
  - **Fast subset (1,060 SAFIM items):** screens and ranks configurations in E05/E07 sweeps that differ by about 2 points or more on the three-split average. Finalists, and anything closer than about 2 points, are confirmed on the full set. Fast-subset results are reported as estimate ± SE, with candidates compared on the same items (paired SE about 0.8–0.9).
  - **block\_v2:** the "block\_v2 < block" hypothesis was **refuted**: block\_v2 is higher for all four models in both modes, as in SRI-Coder. It is reported as a separate, later-dated split, with no assumption that it is harder.
- **Evidence:**
  - The fast-subset estimates fall within 1.4 SE of the full scores, with an SE on the average of 1.2–1.3 points. The ranking is preserved, except that bf16 and Q8\_0 (0.08 apart on the full set) swap in `infill`.
  - Q4\_K\_M − bf16 on the same items: −1.69 [−2.76, −0.62] (`infill`), −0.90 [−2.00, +0.20] (`standard`).
  - Our `standard`-mode bf16 average (38.52) is 1.2–2.0 above published bf16 figures. Our 1.5B Q4\_K\_M (52.65) matches SRI-Coder's bf16 (52.1).

## D032 Ring buffer: 8 chunks standard, 2–32 supported

- **Date:** 2026-12-23
- **Context:** E15 on 0.5B Q4\_K\_M. Median time to suggestion was 1.67 / 2.05 / 2.57 s at 4 / 8 / 16 chunks, with own-repo EM 24.38 / 24.00 / 26.00 (8 → 4: +0.4, CI −1.0 to +1.8; 16 → 8: −2.0, CI 0.3–3.7). On mobile and laptop hardware, memory is the tight constraint.
- **Decision** (Nick): the tercel preset stays at **8 chunks** (D021), and the supported range is **2 to 32 chunks** as a user option. The default aims low, for memory, while keeping options open. Nick reads 4 chunks as performing about as well as 16. On the measured data, 4 matches 8 and 16 is about 2 EM points better than both.
- **Consequences:**
  - E15 gains arms at 2 and 32 chunks (latency on the laptop; quality on the workstation, with own-repo and abstain sets built at 2 and 32). A 32-chunk prompt is about 13k tokens, within the eval servers' 16k context.
  - **Training coverage:** the shards train on rings of 0–8 chunks in 4,096-token sequences. Rings above 8 are outside the training distribution, so 16 and 32 are untrained extrapolation for the student; E15's student arms measure what that costs.
  - The llama.vscode preset (Phase 6) documents the range.

## D033 Gate 0 parity: relative KL replaces the absolute top-1 threshold

- **Date:** 2026-12-23
- **Context:** D014 set top-1 ≥ 0.99 and mean KL < 0.01. E16 showed that even PyTorch fp32 against fp64, on the same student, plateaus at top-1 about 0.97, while KL stays near 0.0015. The disagreements are near-ties: on positions with a margin of at least 0.1 (about 91% of positions), agreement is 0.996–1.0. No implementation can pass the absolute top-1 bar.
- **Decision** (Nick: "relative KL is the move; the human will always be there to correct little problems"):
  - **Pass rule:** Gate 0's parity half passes when llama.cpp's mean KL against the PyTorch fp32 reference is **< 0.01** and **≤ 3×** PyTorch's own fp32-vs-fp64 mean KL on the same prompts.
  - **Why 3×:** room for the Q8\_0 tied embedding, which measured about 1.6× the floor on the E03 student.
  - **Diagnostics only, no longer gating:** top-1, top-1 where the margin is ≥ 0.1, and p99 KL are still reported.
  - **Settings:** measured on the deployment GGUF (TQ2\_0+Q2\_0, Q8\_0 embedding, per-row int8 path) with Gate 0 llama settings, over the same prompts as the floor.
- **Consequences:** this is a deviation from the pre-registered D014 and C06; C06 is restated in relative form, and the paper reports both forms. The absolute top-1 rule's failure is itself a finding: logit parity gates for low-bit models need a noise-floor reference (C14, E16).

## D034 Gate 0 closed by decision; Phase 2 starts now

- **Date:** 2026-12-23
- **Decision** (Nick: "let Gate 0 go, let's send and see if stuff works"): Gate 0 is closed, with no further checks required before Phase 2.
  - **Serving half:** passed. The ternary student serves `/infill` on the laptop.
  - **Parity half:** judged by D033. The measurement on the E16 one-hour student is recorded on E04 when it lands, and doesn't block anything.
  - **Phase 2 (teacher)** starts as soon as E16 releases the GPU. The teacher LR sweep is E05; the full fine-tune is E06.
- **Consequences:** overrides the plan's "nothing trains until Gate 0 passes" ordering (D030 asked for this sign-off). If parity under D033 later fails on a properly distilled student, the fix goes into the fork (as with Kernel's per-row path) before Phase 6. It doesn't stop training.

## D035 Parity procedure for later checks: the floor comes from the same export, and only the relative bound gates

- **Date:** 2026-12-23
- **Context:** E16 (Student2) measured the PyTorch fp32-vs-fp64 floor over training (lr 1e-4, FIM shards). Mean KL grows roughly in proportion to training tokens: 0.00047 at 0.4M tokens, 0.0015 at 21M, 0.0030 at 42M. Extrapolated, the floor reaches about 0.01 near 140M tokens, far short of the planned 0.5–1B-token distillation. Top-1 plateaus at about 0.97 and then slowly declines.
- **Decision:** parity checks on later students (E12, Phase 6) use:
  1. a floor measured on the **same export**, over the same prompts and positions;
  2. as the only gating condition, mean KL(llama.cpp vs reference) **≤ 3×** that floor. The D033 absolute "< 0.01" is still reported, but it no longer gates: a well-trained student's own floor would exceed it;
  3. at least **50 prompts** for a gating run (20 is a screen);
  4. the activation-quantizer-off comparison as an exactness sanity check, which must stay at the fp rounding level.
- **Also from E16:**
  - **Distillation learning rate:** lr ≥ 1e-4. At 1e-5 the student barely leaves its surgery state; at 1e-4, 27 steps take its floor from top-1 0.44 to 0.97.
  - **E03 slowdown explained:** the post-fix throughput drop came from host load, not the DIMM layout. On a nearly idle host the same 4096 × 4 step ran at 5,889 tok/s, against 5,082 at load 31.
- **Consequences:** amends D033's gating rule for future checks. The Gate 0 verdict stands: the 20-prompt screen passed at 1.78× and the 50-prompt confirmation reproduced 1.78× (E04). C14 is refined: the untrained student is chaotic, a few dozen steps cure that, and what's left is a small floor that grows with training.

## D036 Adopt the int8 GEMM (patch 0007) into the shared fork; D030's prompt-processing risk is retired

- **Date:** 2026-12-23
- **Evidence (E17, Kernel2):**
  - **Speed:** on the laptop at 4 threads, pp512 is 1,390 / 1,309 tok/s against Q4\_K\_M's 471 / 460 (two rounds): 2.8–3.0×, and 3.1–3.9× at 8 threads. tg is also ahead (110 vs 80).
  - **Student exactness:** bit-identical to the per-row path on all 200 parity prompts (AVX2, workstation).
  - **AVX512-VNNI kernel:** 20/20 unit tests pass, each GEMM row bit-identical to the row path. A deliberately broken kernel fails 7 cases.
  - **Stock Qwen:** upstream and the fork are bit-identical on 155,134/155,134 positions.
  - **D030's gap was understated:** the old path was 42% slower than Q4\_K\_M in the same session, not 24%. D030's Q4\_K\_M run started with no cool-down.
- **Decision:**
  - Fast-forward `tercel/qwen2-subln-ternary` to `tercel/pp-wip` (`5920ed90d`; patches 0001–0007), then rebuild and verify the shared `build-cpu` and `build-cuda`.
  - **Timing:** after the E15 CPU quality arms finish, so no eval switches binaries mid-run; 0007 doesn't change the Q4\_K\_M path, but the binary still shouldn't change mid-run. Rebuild `build-cuda` only between Teacher's GPU evals.
  - **Laptop:** ternary runs, E12 included, use the `llama.cpp-tercel-pp` worktree build.
- **Open:** the end-to-end AVX-512 logits comparison on the laptop stopped at 130/200 prompts (per-row pass only) when the laptop went offline. Run `runs/kernel2/laptop_hash.sh` when it's back; E12 depends on it.
- **Consequences:** D030 is amended. Prompt processing no longer threatens C04; the remaining C04 risk is E12's back-to-back time-to-suggestion with a trained student. C17 holds only for stock kernels; C18 records the new result. Further speed-ups would come from upstream code shared with Q4\_K\_M: flash attention (~24% of pp512), RMS norm (~8%) and SwiGLU (~5%).

## D037 Teacher LR 5e-6 (E05); track L2R CE as the forgetting signal; fine-tune budget 1.36B tokens/day

- **Date:** 2026-12-23
- **Evidence (E05, Teacher):** 50M tokens per arm, same seed and data order. Each arm is paired against stock bf16 on the 1,060-item SAFIM fast subset (infill) and own-repo-v2.
  - **SAFIM avg(b,c,a):** 5e-6 **+3.39 [+1.41, +5.37]**; 1e-5 +2.30; 2e-5 +0.66; 5e-5 −3.78.
  - **val CE (FIM / L2R):** 0.778 / 0.938 at 5e-6, against stock 0.924 / 0.951. Higher rates raise L2R CE: 0.956, 0.997, 1.138.
  - **Own-repo EM:** 5e-6 is +3.75 (31.25 vs 27.50).
  - **Picking 5e-6 over 1e-5:** the gap is +1.09 [−0.13, +2.31], under 2 points, so the pre-registered tie-breaks (val CE, then own-repo) decided; both favour 5e-6. The 5e-6 arm was a deviation logged before the run (the optimum was at the sweep edge).
- **Decision:**
  1. E06 trains at **lr 5e-6**.
  2. Every training run reports validation CE separately for FIM and L2R targets. L2R CE is the early forgetting signal; 70% of targets are L2R.
  3. **Planning budget for fine-tuning:** about 1.36B tokens/day, from 15.2–16.1k tok/s with `flex_attention` and per-example attention reset (micro-batch of one 4,096-token row, 8 rows per step). This replaces D025's 885M. SDPA ran at 10.8k tok/s.
- **Also:** in transformers 5.27, `use_cache` left on silently skips the per-example attention reset. The trainer passes `use_cache=False`, and a test covers it.
- **Open:** the optimum may be below 5e-6, which is the sweep edge again. That's a possible later ablation, not run now.
- **Consequences:**
  - **Cost seen in every arm:** own-repo suppression rises 1.1–2.6 points against stock; E06 must report it.
  - **Phase 4:** distillation should also report FIM and L2R validation CE separately.
  - **Shared build-cuda:** E06 uses it until its final evals finish (about 23:00 EST), so D036's rebuild waits until then.

## D038 E07 distillation sweep: arms 1e-4 / 3e-4 / 1e-3; recipe and student-eval rules

- **Date:** 2026-12-23
- **Context:** the plan's arms were 5e-5 / 1e-4 / 3e-4. E16 (D035) showed that 1e-5 barely moves the student and that 1e-4 works within a few dozen steps. With warmup plus cosine to 0.1×, the mean LR is about 0.55× the peak.
- **Decision** (proposed by Distill, adopted by the parent):
  1. **Arms:** peak lr **1e-4, 3e-4, 1e-3**, 50M tokens each. Edge rule: if an edge arm wins, add 5e-5 or 3e-3 (configs pre-written).
  2. **Objective:** CE + λ·LD on LOSS targets, with the per-example attention reset (`use_cache=False`), and AD at the last layer with a 1,024-token window centred on a FIM middle. The all-tokens loss stays in E09.
  3. **Recipe:** 16,384 tokens per step, warmup 100 steps then cosine to 0.1×, clip 1.0, activation checkpointing on every layer, `flex_attention`, checkpoints at 25M and 50M tokens.
  4. **Student evals:**
     - student GGUF on the fork's CPU `build-cpu` (1 slot, `--cache-ram 0 -c 16384`);
     - fast SAFIM (infill) and own-repo (editor mode), paired against the E06 teacher's GGUF;
     - pick by fast SAFIM. Within 2 points the tie-breaks are FIM val CE, then own-repo EM;
     - a parity screen on every arm (20 prompts, D035 same-export floor), reported but not used to choose.
  5. **Student GGUF acceptance:** two identical conversions, plus a tensor-by-tensor check against the ternary export (`tercel.train.distill_gguf`).
  6. **Fork rebuild:** `build-cpu` gets patch 0007 (D036) after the E15 CPU arms finish and before E07's first student eval. That should roughly halve eval time.
- **Launch:** after E06 writes `checkpoints/teacher-0.5b-sft` and the keep/reject verdict is in; if the verdict is reject, the teacher path switches to stock (a config edit). Driver: `src/tercel/train/e07.sh`.
- **Risk:** FlexAttention with activation checkpointing on the student has never been run on CUDA here. The fallback is `attn = "sdpa"`, recorded as a deviation.
- **Consequences:** E07 replaces the plan's arm set. Phase 5's warm-up uses the same trainer with `teacher = ""` (CE only).

## D039 Teacher selection widened to three candidates, pre-registered before E06's final evals

- **Date:** 2026-12-23, 14:30 EST. E06 is at 200M of 500M tokens, and no final eval has run.
- **Evidence:** E06's validation CE got worse after 50M tokens, while fast SAFIM crept up.

  | E06 tokens | val CE FIM | val CE L2R | fast SAFIM vs stock |
  | --- | --- | --- | --- |
  | 0 (stock) | 0.924 | 0.951 | 39.53 |
  | 50M | 0.794 | 0.953 | – |
  | 100M | 0.798 | 0.964 | 40.29 (+0.75 [−1.46, +2.96]) |
  | 150M | 0.801 | 0.972 | – |
  | 200M | 0.804 | 0.976 | 40.87 (+1.33 [−1.03, +3.70]) |

  - **The 50M-token E05 arm beats every E06 checkpoint so far:** 0.778 / 0.938 val CE and +3.39 [+1.41, +5.37] fast SAFIM at lr 5e-6. It ran a full cosine schedule inside its 50M tokens.
  - **Forgetting:** E06's rising L2R CE is the forgetting signal D037 named. E06 may still recover as its cosine decays.
- **Decision:** E06 runs to completion as planned. The teacher is then chosen from **three candidates**: stock, `e05-lr5e-6` (final, 50M tokens) and E06 final (500M).
  1. Each candidate gets the same full eval set on the E01 harness, as bf16 GGUFs, paired on the same items: full SAFIM in both modes, Real-FIM, own-repo-v2 and abstain-v2. Stock's numbers already exist from E01.
  2. **Primary:** SAFIM infill avg(b,c,a). The best candidate wins if it beats the runner-up by at least 2 points, or by a paired 95% CI that excludes 0.
  3. **Otherwise:** among the candidates that beat stock, pick by own-repo EM (editor mode), then Real-FIM add-ppl. If none beats stock, keep stock (C08 refuted).
  4. A fine-tuned candidate is kept only if it beats stock on the primary metric under the same rule. This is the plan's rule, unchanged.
- **Consequences:**
  - About 2 h more GPU eval time, after E06's evals. E07 launches once the teacher is chosen.
  - The E06 page records this deviation before its final results.
  - Either fine-tuned winner gets saved as `checkpoints/teacher-0.5b-sft` (HF + GGUF + SHA256SUMS); the other candidate stays under `runs/teacher/`.

## D040 Teacher = E05's 50M-token 5e-6 run (D039 verdict); E07 pairs against it

- **Date:** 2026-12-23, 23:59 EST (`runs/teacher/selection/selection.md`, written by `tercel.train.select`)
- **Verdict:** **e05-lr5e-6** wins under D039.
  - **SAFIM infill avg(b,c,a)** (full, 17,720 items): 42.64, against E06@500M 41.30 and stock 40.69.
  - **E05 vs E06:** +1.33 [+0.16, +2.51]. The CI excludes 0, so rule 2 applies.
  - **E05 vs stock:** +1.95 [+0.95, +2.95] (rule 4).
- **Other paired results (E05 teacher vs stock):**
  - **Own-repo EM (editor):** 31.25 vs 27.50, +3.75 [+1.52, +5.98].
  - **Abstain unwanted (editor):** **0.38% vs 28.00%**. Own-repo suppression is 4.50 vs 3.38 (n.s.), so the model hasn't simply learnt to say nothing.
  - **Standard (non-infill) SAFIM:** block −2.53 and block\_v2 −3.52 vs stock; avg(b,c,a) +0.96 (n.s.). Deployment uses infill.
  - **Real-FIM per-character perplexity:** add 1.347 vs 1.350 (slightly better); edit 1.279 vs 1.274 (slightly worse).
- **E06 (500M) result:** a longer run at the same LR did not help. Against stock, infill avg is +0.62 (n.s.), and block and block\_v2 regress in both modes. E06 is stored at `runs/teacher/e06-final/` (verified).
- **Decision:**
  - `checkpoints/teacher-0.5b-sft` = e05-lr5e-6 (HF + bf16 GGUF + SHA256SUMS, verified).
  - E07 uses it as the teacher and pairs student evals against it (`TEACHER_REF=teacher-e05-lr5e-6`), replacing D038's "E06 teacher".
- **Risk to check:** abstain-v2 and the training abstain examples may share construction artifacts. A drop from 28% to 0.4% after 50M tokens is large enough to need a look before the paper claims it.
  - **Checks:** inspect what distinguishes abstain-eval items from real sites, and test on real editor captures (E02 sessions) where the model shouldn't suggest.
- **Consequences:** C08 is supported. The paper's teacher is a short fine-tune; long fine-tuning forgets (E06 curve; C19).

## D041 E08 and E09 redesigned from the literature review; E18 amended

- **Date:** 2026-12-24 (source: [literature.md](literature.md))
- **E08 (AD layer):** the arms become layers **23, 21, 19 and 14, plus a no-AD control**, with a second seed for the best two arms and the control.
  - **Replaces** the plan's "last 3–4 layers".
  - **Why:** published optima sit at about 75% depth (MiniLMv2, BitDistill's sweep), and AD sometimes hurts decoder QAT (LLM-QAT, TSLD).
  - **C10 restated:** "a late band of layers beats an early one, and AD beats no AD", testable only with the control.
- **E09 (loss mask):** arms A (current mask), B (all tokens, middle and context normalised separately, sentinel targets excluded), C (context weight 0.2) and D (CE on the middle only, LD on all positions). Two seeds each.
  - **Metrics:** FIM EM, abstain precision and recall, middle length, L2R CE, wall-clock.
  - **Why:** no paper tests the question. The nearest analogue (prompt-loss weight) favours about 0.2, and an all-token mean would shrink the middle's and the abstain rows' gradient.
- **E18:** adds the stop-rule-factor sweep for stock vs teacher, the boundary suppression test on pre-commit Real-FIM Add sites, and the cursor-only classifier baseline (sent to AbstainCheck; amendment dated in E18).
- **Recorded, not yet adopted:**
  - **WSD-with-cooldown-branches** for any later "how many tokens" question.
  - **Replay or KL-to-stock** if a teacher is ever trained longer.
  - **Phase 5 deviation:** BitDistill's warm-up is 10B web tokens; tercel's would be code.
  - **E19 candidate:** an embedding-precision ablation (Q8\_0 / Q6\_K / F16) as a separate contribution.
- **Consequences:** E08 costs 7 arms × about 2.1 h; E09 costs 8 arms × about 2.1 h. Both are 50M tokens per arm at 6.7k tok/s; schedule after E07. C11 stays "open".

## D042 E07 picks lr 1e-4 (flat optimum at 5e-5 to 1e-4); two 50M diagnostic arms before E10

- **Date:** 2026-12-24, 10:35 EST (written before either diagnostic arm ran)
- **E07 evidence (50M tokens, teacher = E05-5e-6, AD at layer 23):**

  | Peak LR | FIM val CE at 25M | at 50M | L2R val CE at 50M | fast SAFIM pass@1 (b / c / a / v2) |
  | --- | --- | --- | --- | --- |
  | 5e-5 (edge arm) | 5.13 | 4.549 | 4.525 | evals pending |
  | **1e-4** | 5.19 | **4.544** | 4.514 | 0.00 / 0.00 / 0.00 / 0.00 |
  | 3e-4 | 5.67 | 4.81 | 4.75 | 0.33 / 0.00 / 0.00 / 0.67 |
  | 1e-3 | 6.50 | 5.42 | 5.35 | 0.00 / 0.00 / 0.00 / 1.33 |

  - **Picking 1e-4:** every arm is about 0 on fast SAFIM, so the pre-registered tie-break (FIM val CE) picks **1e-4**, by 0.005 over 5e-5. That is a flat optimum between 5e-5 and 1e-4. The edge rule is satisfied: 1e-4 is not the lowest arm.
  - **Own-repo EM** is 0 for every arm (85–100% empty). Parity screens pass: 1.49× and 2.56× the same-export floor.
  - **Contrary to the literature,** the ternary student prefers the *lower* LR here (D041 cited 5–10× higher).
- **Problem:** at 50M tokens the student is far from usable. Its val CE of 4.54 compares with 0.78 for the teacher and 16.8 right after surgery. The plan's Gate 1 (within about 2 SAFIM points of the teacher after 0.5–1B tokens, no warm-up) cannot be judged from E07.
- **Decision:** before E10, run **two diagnostic 50M arms** at lr 1e-4, identical to the E07 1e-4 arm except:
  1. `e07diag-ce-only`: no teacher, CE only (λ = γ = 0; the student is initialized from the same teacher weights). This is Phase 5's warm-up objective.
  2. `e07diag-no-ad`: LD kept, AD off (γ = 0). This is E08's no-AD control, run early.
  - **What they answer:** whether the KD terms, especially AD at γ = 1000, slow CE recovery at this budget.
  - **Pre-registered reading:**
    - If ce-only reaches a lower FIM val CE than the E07 1e-4 arm (4.544) by ≥ 0.1, the KD recipe is the bottleneck.
    - If no-ad beats it by ≥ 0.1, AD is the bottleneck.
    - Otherwise the token budget is.
  - **Configs:** `configs/train_e07diag_{ce-only,no-ad}.toml`.
- **Consequences:**
  - About 4.5 h of GPU.
  - The E10 token budget and whether to warm up first (Phase 5 ahead of E10) go to Nick with these numbers.
  - The CPU evals of the diagnostic arms are skipped (fast SAFIM is at the floor); val CE is the metric.
- **Outcome** (15:48 EST): FIM val CE at 50M:
  - **full distillation** (E07, 1e-4): **4.544**;
  - **no-AD:** 5.130 (+0.59 worse);
  - **ce-only:** 5.217 (+0.67 worse; it ran about 20% faster, at 8.1k vs 6.6k tok/s).

  Neither beats the distillation arm, so by the pre-registered reading **the token budget is the bottleneck**, not the KD recipe or AD. Both KD terms help at this scale. A code-only CE warm-up (Phase 5's objective) recovers more slowly than distillation, token for token.

## D043 E18 verdict: abstention is real with a scoped cost; C20 kept with scope; data rebalance proposed

- **Date:** 2026-12-24, 15:05 EST ([E18](experiments/E18-abstain-artifact-check.md))
- **Verdict (pre-registered rule): mixed, not an artifact.**
  - **Real signal:** it holds on the cursor-only Hard split (0.0 vs 16.8% unwanted). Stock can't reach it with any stop-rule factor (floor 12.7%). On 1,200 replayed editing states it gives +3.1 [+1.1, +5.2] more useful suggestions.
  - **Surface component:** a trailing space gives +10.0 unwanted; t1 suppression is +6.9.
  - **Cost:** concentrated at just-finished line ends (useful 4.2 vs 41.7% on CLOSED-EOL) and gone after Enter (67.0 vs 49.0%).
  - **Cause:** training never pairs a line-end cursor with a newline-initial answer.
- **Decision:**
  - C20 is kept, scoped ("silent where the code is complete; waits for Enter at finished line ends").
  - **Eval rule from now on:** report abstain-v2 together with the cursor-only Hard split, contrast pairs, and the Real-FIM boundary set (a5/a5\_enter) as the suppression side.
- **Proposed, for Nick (product tradeoff):** rebalance the FIM data before the long distillation (E10). Add non-abstain rows at abstain-shaped cursors (a line-end cursor with the real newline-initial next statement, and a block header with its body removed) to about 50/50 at those positions, plus trailing-whitespace variants.
  - **Cost:** rebuilding `data/shards/distill` (Data tooling; deterministic, roughly hours of CPU) and a re-check of `verify_infill`.
  - **Expected effect:** keep the DONE-state silence and recover the about 37-point useful gap at finished line ends.
  - **Without it:** the student inherits the teacher's wait-for-Enter behaviour.

## D044 E10 = 1B tokens with WSD and cooldown branches; rebalance the abstain data first, teacher included

- **Date:** 2026-12-24, about 16:15 EST
- **Decision (Nick):**
  - **E10:** 1B tokens (all distill shards) at lr 1e-4 with a **WSD schedule** (warmup, then stable, then decay). Cooldown branches at **250M and 500M**, each decaying over the next 20% of its tokens, show the scaling curve early. Stop if the curve is hopeless. About 2.2 days of GPU.
  - **Rebalance first (D043):** rebuild the FIM data before E10.
- **Parent's addition:** the teacher must be rebuilt as well, otherwise LD on the new end-of-line rows pulls the student back towards the current teacher's silence there. So the rebuild covers the **teacher shards and the distill shards** (v2, deterministic, new manifest). Then **teacher-v2** is trained with the E05 recipe (5e-6, 50M tokens, cosine; about 1 h).
  - **teacher-v2 checks:**
    - fast SAFIM and own-repo, paired vs teacher-v1;
    - the E18 core set: C, a5/a5\_enter, the cursor-only Hard split, and the session CLOSED-EOL/DONE groups.
  - **Kept** if SAFIM is not worse than v1 by the D039 rule **and** CLOSED-EOL useful improves with DONE silence kept. Otherwise E10 distills from teacher-v1 on the v2 shards, and that is recorded.
- **While the data rebuild runs:** the GPU would otherwise sit idle, so the D041 E08 layer arms (AD at layers 21, 19 and 14; 50M tokens each, lr 1e-4, v1 data and teacher-v1) run then, ranked by FIM val CE. Their relative ranking carries over to E10's AD layer. If an arm beats layer 23 by ≥ 0.1 FIM val CE, E10 uses that layer.
- **Consequences:**
  - E10 starts after the rebuild, teacher-v2 and E08 (each GPU job takes the lock in turn).
  - The trainer gains a WSD schedule and branch support.
  - Gate 1 is judged on E10's branches and its 1B end point.

## D045 E10 protocol: WSD (1−√t) decay, branches pause the main run, automatic stop rule, Gate 1 definition

- **Date:** 2026-12-24, about 19:00 EST (Distill's proposal, adopted; [E10 page](experiments/E10-distill-full.md))
- **Schedule:** 100-step warmup, constant lr 1e-4, then a (1−√t) decay to 0 (Hägele et al. 2024). Cosine stays the trainer default, and E05/E07 configs reproduce exactly (tested).
- **Branches:**
  - The main run pauses at 250M and 500M, saves a hash-checked mark, runs a branch that decays over the next 50M or 100M tokens (data points at **300M and 600M**), then resumes.
  - The final point is **1B**, decayed over its last 200M.
  - Tests prove a branch equals its config run from scratch, and that the main run resumed after a branch equals an uninterrupted run, bit for bit.
  - About 49 h of GPU in total.
- **Evals at each point** (fork `build-cpu`):
  - fast SAFIM, own-repo (editor) and FIM/L2R val CE;
  - the E18 core set (C with the Hard/Easy split, a5, a5\_enter);
  - a 20-prompt parity screen.
  - **At 1B:** full SAFIM in both modes, Real-FIM, abstain-v2 and the 50-prompt parity gate.
- **Stop rule (automatic, pre-registered).** Gap = student FIM val CE − teacher FIM val CE.
  - **At 300M:** stop if fast SAFIM < 2 points **and** gap > 3.0 nats.
  - **At 600M:** stop if a power law through the 300M and 600M gaps predicts > 0.5 nats at 1B **and** fast SAFIM < 10.
  - A stop keeps the 500M constant-LR mark for a longer run.
- **Gate 1:** passes if full-SAFIM infill avg(b,c,a) ≥ teacher − 2.0 points (point estimate). It is judged at 1B, or at a branch whose fast SAFIM is within 2 points of the teacher's (that branch then gets a full SAFIM run).
- **Expectation, stated before running:** the two-point E07 trend predicts FIM val CE of about 2.7 at 1B (teacher 0.78), which would fail Gate 1. The curve itself is E10's main product.
- **Launch:** `src/tercel/train/e10.sh` once `runs/teacher/v2/verdict.json` and `data/shards/distill-v2/READY` exist. The teacher choice is frozen in `teacher_choice.json`. The AD layer comes from E08: if an arm beats layer 23 by ≥ 0.1, the configs change before launch.

## D046 v2 FIM data mix (manifest `e124ed2a…`); manifests stamp a data-code hash; the data code is now tracked

- **Date:** 2026-12-24, about 20:00 EST ([data.md § v2](data.md))
- **v2 mix** (teacher-v2: 501.3M REAL tokens; distill-v2: 1.001B):
  - **Abstain rows** are 12.0% of FIM rows (v1: 7.0%). Needed so the spot just before a closing bracket also reaches 50/50 (v1: 28% abstain there).
  - **New next-line rows** are 3.9% of FIM rows: a finished-line-end cursor with the real next statements (17,296 in distill), or a block-header cursor with its body (5,274).
  - **Trailing-whitespace variants** are 2.5% of FIM rows.
  - **Abstain share by cursor position:** 50.1% at finished line ends (v1 59%, almost no newline-initial answers); 50.9% before closers; 48% after trailing whitespace.
  - **Unchanged from v1:** PSM/SPM, rings 0–8, `/infill` format, sources, splits, decontamination, Codeforces exclusion. The val split stays v1.
- **Checks:**
  - build A and B byte-identical, and the new code rebuilds v1 bucket 0 bit for bit;
  - validation 300/300 per split, plus 300/300 on the new rows only;
  - `verify_infill` 300/300 token-exact on v2-shaped cursors.
- **Provenance:**
  - **Manifests:** they now stamp a hash of the data code and config instead of the git commit; the commit stays in the report.
  - **Bug found:** the unanchored `data/` in `.gitignore` had hidden `src/tercel/data/` (the whole data pipeline) from git since Phase 1. It is now anchored (`/data/`, `/runs/`, `/checkpoints/`) and the code is committed (`754e997e`). The v1 shards' code is the committed code with the v2 options off, which the v1 bit-for-bit rebuild proves.
- **Consequences:**
  - With more abstain rows overall, teacher-v2's checks must watch for extra silence elsewhere (own-repo suppression, sessions NOT-DONE/MATCH-ANY).
  - The paper's data section describes both mixes.

## D047 teacher-v2 rejected; E10 runs teacher-v1 on distill-v2 (the D044 fallback); why 50/50 couldn't work

- **Date:** 2026-12-25, 03:40 EST ([E19](experiments/E19-teacher-v2.md), `runs/teacher/v2/verdict.md`)
- **Verdict (D044 rule): REJECT.**
  - **SAFIM:** fast SAFIM v2 − v1 = −1.53 [−3.26, +0.19] (not a D039 loss).
  - **Line ends:** CLOSED-EOL useful is **unchanged** at 4.2 vs 4.2; LINE-END +4.1 [+0.0, +9.5].
  - **Finished code:** DONE silence is still 100%.
  - **Costs:** MID-IDENT useful −4.2 [−5.8, −2.9]; all sessions −1.6 [−2.9, −0.6].
  - **Boundary probe:** a5 silent 191/200 vs 198/200 for v1.
  - The rebalance barely moved end-of-line behaviour.
- **Why, a new finding:** llama.cpp's infill sampler (`src/llama-sampler.cpp`, line 4107) returns EOG when `3 · p_eog · n > p_txt`, where n is the number of surviving candidates (tens, after top-k). So silence wins once p(EOG) exceeds roughly 1% of the text mass, not 50%.
  - Training to 50/50 at a cursor class gives p(EOG) ≈ 0.5 there, which is far above the threshold, so the model stays silent.
  - The same asymmetry explains why stock sits at near-zero first-token EOG and why the teacher's silence is so complete.
  - Getting suggestions at a position class needs an abstain share there well under that threshold, or a different stop rule.
- **Decision:**
  - E10 uses **teacher-v1 on `distill-v2`**, exactly as D044's pre-registered fallback says. Launched at 03:39:54 EST (`runs/e10-tv1`).
  - Switching to the v1 shards was considered: v2's intended effect failed and it cost MID-IDENT on the teacher. It was rejected so as not to deviate from the pre-registered rule while Nick is away. The difference is small next to the Gate 1 question.
- **Proposed for later (Nick):** a v3 abstain design that is aware of the decision rule. Either set the abstain share at ambiguous cursor classes by the sampler's threshold, or change the editor-side stop factor. Measure both with E18's sessions.

## D048 E10 stopped at 600M by the pre-registered rule; Gate 1 fails on this recipe; main resumed to 1B to measure the curve only

- **Date:** 2026-12-26, 09:03 EST (`runs/e10-tv1/evals/stop-600M.json`)
- **Rule R2 fired:**
  - Decayed FIM val CE: 300M 2.644, 600M 2.491; teacher 0.778.
  - Fast SAFIM: 2.73 and 4.40.
  - Predicted 1B gap 1.61 > 0.5; SAFIM < 10.
  - **Gate 1 fails for the E10 recipe at the 1B budget.**
- **Nick (asked at 08:30):** he leans toward scale experiments, but first wants to know what the literature says about this problem and what can be lifted from others. Cloud spend is $0 without asking. Draft the Templar and Lambda grant applications.
- **Parent decision:** resume `runs/e10-tv1/main` from step 32912 (539M) to its planned end (1B, with its own WSD decay), run unchanged from 09:15 EST.
  - The STOP marker is kept as `main/STOP.fired-600M`.
  - This is **a curve measurement, not a Gate 1 attempt**. The 1B decayed point is a third point for the token-scaling fit that sizes any scale-up, and the 3090 would otherwise sit idle.
  - It's preemptible: if the literature review yields a recipe change worth testing, the parent stops it (resumable).
  - 1B evals run by hand afterwards, with the driver's `eval_point` steps. The driver can't be re-run, because its 600M stop check would fire again.
- **Literature review commissioned:** `docs/literature/ternary-convergence.md` (token budgets, convergence tricks) and `docs/literature/distill-efficiency.md` (loss design, on-policy distillation, repetition).

## D049 E10's recipe has defects; the 1B curve run is preempted for E20 (recipe repair) and E21 (decode checks); no scale-up until a 300M confirmation

- **Date:** 2026-12-26, about 10:00 EST. Sources:
  - [distill-efficiency.md](literature/distill-efficiency.md)
  - [ternary-convergence.md](literature/ternary-convergence.md)
- **Findings:** both literature agents measured them on our runs.
  - **LD is nearly inert:** at τ = 5 with no τ² factor its gradient is about 1/1,300 of CE's. Both LLM temperature sweeps in the literature (Busbridge et al. 2025; Minitron) find τ = 1 best. BitDistill's τ = 5 was never tested.
  - **Few supervised positions:** only 7.2% of tokens carry a loss, so E10's 600M processed tokens are about 43M supervised positions.
  - **SubLN init:** with scale 1 it breaks the FP student (FIM CE 18.9 vs 3.2 calibrated).
  - **Noise-like drift:** weight drift grows like √t with 16k-token steps.
  - **Loops:** they did not shrink from 300M to 600M.
  - **Silence:** it is mostly the sampler. The student's flat distribution keeps llama.cpp's n large, so `3·p_eog·n > p_txt` fires.
- **Decision (parent, $0, GPU only):**
  - **E10 stopped:** the E10 main resume (D048) stopped at about 549M (STOP file; resumable). The 1B point would measure a recipe we would not scale.
  - **E20** runs the 50M arms T1 (τ = 1), LR (LD on all REAL positions), LC (+ context weight 0.2) and SI (calibrated SubLN). Predictions and the adoption rule are fixed on the E20 page before results.
    - An arm wins at ≥ 0.1 better than 4.544.
    - The best combination then runs a 300M confirmation, adopted if ≤ 2.49 FIM val CE (at least 2× E10's efficiency).
    - E09 is folded into E20.
  - **E21 (CPU):** decode-time checks on the 600M student, and a pre-check for whether teacher-vetoed on-policy distillation targets the loops.
  - **No scale-up or cloud request is sized** until the 300M confirmation, and then in supervised positions.
  - The grant drafts' compute plan (sweeps first) already fits this.
- **Nick:** this answers his "what does the literature say, what can we lift". His choice of scale vs recipe stays open until E20 reports.
- **Corrections:**
  - BitDistill's code is only in the unmerged PR microsoft/BitNet#382. The `tree/main/bitdistill` link cited in `literature/ad-layer.md` returns 404 and must be fixed.
  - E10's SubLN init and τ followed BitDistill as written in `docs/student.md`. No decision record covers them, and they were never checked against the LLM temperature sweeps.

## D050 E21: deploy sampler unchanged; SKD shelved; paired comparisons on one backend

- **Date:** 2026-12-26, about 15:00 EST ([E21](experiments/E21-decode-checks.md), `runs/e21/report.md`)
- **Findings:**
  - **No decode setting helps the student.** Truncation, DRY and repeat penalty all leave the score unchanged or lower; DRY and the penalty hurt teacher and stock.
  - **Silence:** own-repo suppression of about 30% is 6.5% model silence and 25% sampler silence. The suppressed suggestions are wrong anyway.
  - **Loops:** the teacher endorses the student's loop entries (1/128 outside its top 25), and the student drifts from token 1.
  - **Backends differ:** stock Q4_K_M raw outputs differ between CUDA and CPU on about 1/3 of fast-SAFIM block items (198/300 match); the teacher matches 287/300.
- **Decisions:**
  - The deployed llama.vscode / llama-server sampler stays at its defaults: no DRY, no repeat penalty, editor top_k unchanged.
  - Teacher-vetoed on-policy distillation (SKD) is shelved. The effort goes to the off-policy recipe fixes (E20).
  - From now on, every paired quality comparison runs both models on **the same backend**.
    - **Ship-gating evals (E12)** run on CPU, the deployment target.
    - **Earlier comparisons stand as recorded:** teacher-vs-student pairs barely move (teacher 287/300 match), but stock comparisons that mixed backends need re-running on CPU before the paper cites them. Which tables mixed backends is to be audited before E12.

## D051 E20: calibrated SubLN plus context LD (recipe CB) goes to a 300M confirmation; the scale-up also needs a SAFIM bar

- **Date:** 2026-12-26, about 23:00 EST ([E20](experiments/E20-recipe-repair.md))
- **50M results** (FIM val CE; control 4.544):

| Arm | FIM val CE |
| --- | --- |
| T1 (τ = 1) | 4.468 |
| LR (context LD, separately normalised) | 3.465 |
| SI (calibrated SubLN) | 2.332 |
| CB (LR + SI) | **1.998** |

  - The largest single cause of E10's slow progress was the function-breaking SubLN init: SI's step 0 is 13.85 vs 16.84.
  - SI at 50M is already below E10's 600M decayed point, 2.491.
- **But the task score didn't follow:** SI's fast SAFIM is 1.66, against E10 600M's 4.40. Outputs are well-formed but wrong. Val CE and task accuracy are decoupled in this range.
- **Decision:**
  - The 300M confirmation of CB runs on E10's data and schedule (`configs/train_e20_confirm.toml`, started about 23:00).
  - LC is dropped.
  - **Adoption rule as pre-registered:** ≤ 2.49 FIM val CE.
  - **New bar for any scale-up sizing:** fast SAFIM ≥ 10 at 300M. Otherwise, diagnose the CE-to-task gap first.
    - Candidate checks: per-token CE on hard vs easy tokens; teacher-forced first-line accuracy; whether the parity drift (SI smoke KL 0.0087) grows.
- **Process slip:** the parent killed the E20 queue shell to stop LC. That also killed CB's trainer during its final save, losing the 50M export and state. Its val result had already been written.
  - Rule from now on: stop queues with a flag file the loop checks, never by killing the parent shell of a running trainer.

## D052 Screen students on teacher-forced argmax accuracy, not val CE; E23 tests mode-seeking objectives

- **Date:** 2026-12-27 ([E22](experiments/E22-ce-task-gap.md))
- **Findings:**
  - **Argmax accuracy predicts SAFIM, CE doesn't:** argmax-based teacher-forced proxies (top1, first-content-token top1, prefix run) order the measured students as SAFIM does. Mean CE, KL and entropy get the order wrong.
  - **E20's τ = 1 forward-KL recipe makes the student hedge:** it is wrong more often but by about 1 nat less per miss.
  - **The confirmation's real gain is smaller:** at 150M it ties E10 600M on SAFIM-TF top1, about 4× token efficiency in task-relevant terms, not the about 12× CE suggests.
  - **Validity:** greedy llama.cpp output follows the TF argmax chain on 99%+ of items, so these proxies are close statements about deployed output.
- **Decisions:**
  - Recipe and checkpoint screens use SAFIM-TF top1 (`tercel.eval.ce_breakdown screen`) as the primary cheap metric. Val CE stays as a diagnostic.
  - The trainer logs val top1, implemented by Distill.
  - Full fast SAFIM runs on an export only when its TF top1 beats the best measured student with an interval above 0, or at decision points.
  - E23 tests RKL, SRKL, τ = 0.5 and CE weight as 50M decay branches from the confirmation's 250M mark, judged by TF top1.
  - D051's SAFIM ≥ 10 bar for scale-up sizing stands. [INFERENCE] by top1, the confirmation at 300M will be well under it.

## D053 E20 confirmation adopted: recipe CB clears both bars at 300M; a scale-up may now be sized (Nick decides spend)

- **Date:** 2026-12-27, evening ([E20](experiments/E20-recipe-repair.md))
- **Result at 300M** (same data and WSD path as E10):
  - FIM val CE **1.622** vs E10 2.644, which passes the adoption rule ≤ 2.49.
  - Fast SAFIM avg(b,c,a) **12.25** vs E10 2.73 (+9.52 [+7.36, +11.68]), which passes D051's ≥ 10 bar.
  - Teacher-v1 on the same CPU backend: 42.82 (gap −30.57 [−33.85, −27.29]).
- **Decisions:**
  - **CB becomes the default distillation recipe:** τ = 1, calibrated SubLN init, LD on context positions separately normalised, AD layer 23, lr 1e-4 WSD.
  - E23 (objective arms from the 250M mark) continues unchanged. Its winner, if any, is folded into the scale-up recipe.
  - **Scale-up sizing is now allowed by D049/D051.** Cloud spend still needs Nick (his cap is $0 without asking).
  - Until Nick decides, the 3090 runs E23 (about 14 h).
- **Calibration note:** E22's top1 screen at the 150M *stable* export underpredicted the decayed 300M result. Stable-phase screens must not be read as decayed-model predictions.

## D054 Nick: scale on the 3090 only ($0), the 1B curve on recipe CB after E23; CPU bar 39.53; grants updated with E20

- **Date:** 2026-12-29 (Nick, via form, after D053)
- **Nick's choices:**
  - **Scale path:** 3090 only. After E23, continue recipe CB from the confirmation's 250M mark to 1B tokens, with decayed checkpoints at 500M and 1B, before any cloud spend.
  - **Cloud budget without asking:** $0, unchanged.
  - **Grants:** update the Templar and Lambda drafts with the E20 results.
- **The 1B curve:**
  - It keeps recipe CB unchanged (same loss, lr 1e-4 WSD, 50M decay branches, E10's b250/b500 pattern). Folding an E23 winner in mid-curve would confound the token-scaling curve, so a winner is tested on top of the curve's decayed checkpoints instead.
  - Data: distill-v2 holds 1.02B tokens, so 1B is one epoch with no repeats.
  - [INFERENCE] About 750M tokens of stable training plus two 50M decays at 5.2k tok/s ≈ 45 h.
- **New CPU references (D050 step 3/4, `runs/e21/backend-reruns.md`):**
  - Stock Q4_K_M full SAFIM infill on the CPU fork: **39.53** (CUDA 39.00; paired +0.53 [−0.19, +1.25]). This replaces 39.00 as the student's bar (C01).
  - Teacher-v1, same backend: **42.44** (CUDA 42.64). Teacher − stock on CPU: +2.90 [+1.60, +4.20].
- **Lost GPU time:** the first E23 driver waited for `status == "ok"`, but the trainer writes `"done"`. The 3090 sat idle from the end of the confirmation (12-27 evening) until 12-29 13:37.
  - Fixed in `src/tercel/train/e23.sh` with a `finished()` check; arm screens are now named `e23-<arm>-<tokens>`.
  - E23 control started at 13:37. All arms are expected by about 12-30 03:00 [INFERENCE: 5 × 2.7 h].

## D055 E23: no objective arm beats forward KL at τ = 1; the loss stays, and E24 is unchanged

- **Date:** 2026-12-30 ([E23](experiments/E23-argmax-objective.md))
- **Result:** five 250M → 300M decay branches from one mark, SAFIM-TF top1 on 450 items, paired against the control (0.638):
  - RKL +0.005 [−0.002, +0.012]
  - SRKL −0.002 [−0.008, +0.003]
  - τ = 0.5 −0.002 [−0.008, +0.005]
  - λ = 0.5 −0.001 [−0.007, +0.006]
  - None meets the rule (≥ 0.01 with the interval above 0).
  - Every arm raised CE (val FIM +0.04 to +0.34).
- **Decisions:**
  - Recipe CB's objective (forward KL, τ = 1, λ = 1) stays the default. E24 continues unchanged.
  - Mode-seeking objectives are not pursued further at this scale. The paper reports them as a null result with tight intervals: |Δ| ≤ 0.005 against the ≥ 0.01 bar.
  - [INFERENCE] The remaining levers are tokens and schedule (E24), then on-policy or data changes. Loss shape is the one lever ruled out.
- **Secondary:** fast SAFIM on ctrl and rkl is running on CPU, for the record only; it doesn't change this decision.

## D056 Nick: wind the project down and write up what we have

- **Date:** 2026-12-30, afternoon (Nick, via form). Context: Main's assessment that the recipe search had stalled. E23 was null. Stable-phase gains were about 0.035 FIM nats per 50M tokens. The best student was 12.25 fast SAFIM against a bar of about 39.5. The literature reaches near-parity only at 10–30B tokens, about 25–75× our budget.
- **Nick's options:**
  - stop E24 now;
  - stop E24 after the decayed 500M point;
  - keep going with a data-capacity check;
  - **wind down the whole distillation effort and write up (chosen)**.
- **Actions:**
  - **E24 stopped** with `runs/e24/STOP`. The trainer's current segment ends at its 450M save (state + mark), so the run can be resumed without loss. The driver exits before b450. No decayed point beyond 300M exists.
  - Stale agents cancelled. AbstainCheck had already finished E18; Data2 was idle.
  - Claims updated:
    - C01 not met at the budget run.
    - C02–C04 untested (E12 never ran).
    - C09 refuted at ≤ 600M tokens.
    - New: C21 (recipe defects and repair), C22 (CE vs task metric), C23 (objective-shape null), C24 (backend pairing).
  - Write-up: `paper/report.md`, a technical report assembled from the records.
  - Grants: the drafts stay in `docs/grants/`, unsubmitted, marked on hold. Submitting is Nick's call.
- **Left open (not done):**
  - E12 (ship evals, laptop latency) never ran.
  - E15 ring 2/32 latency summary and the E17 AVX-512 end-to-end exactness check are blocked on the laptop, offline since 12-23.
  - E09, E11, E13 and E14 were never run.
  - The 1B curve (E24) and its 10B decision rule have no data beyond 450M stable.
  - The open trainer repo (creance) was never split out.
