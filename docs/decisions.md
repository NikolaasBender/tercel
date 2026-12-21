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
