# Agentic Digital Twins

**From RGB-D Observations to Editable, Interactive, and Maintainable Worlds**

Peifeng Jiang, Wei Chen, Xieyuanli Chen, Yunfan Yu, Wenzhen Dong, Jiaxin Guo,
Qiwei Meng, Gang Wang, and Yun-Hui Liu. CUHK · HKCLR · NUDT.

[Paper (PDF)](docs/assets/Agentic_Digital_Twins_V15_1.pdf) · [LaTeX source](paper/main.tex) · [90-second demo](docs/assets/Agentic_Digital_Twins_90s.mp4) · [Project page source](docs/index.html)

An Agent links observations to construction decisions, independent assets,
targeted verification, and recoverable scene revisions. This release accompanies
the English technical report and makes the numerical evidence inspectable.

## Build the paper

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

V15.1 retains 31 pages, 19 figures, and nine tables. Every embedded figure has an
explicit safety margin and consistent PDF page boxes. Fig. 4 is embedded as a
standalone vector PDF, with its editable TikZ source included. Numerical records
and evaluation populations are unchanged.

## Reproduce the quantitative figures

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/evidence_make_figures.py
python analysis/verify_release.py
python analysis/verify_tiny_masks.py
```

The first command draws five current figure sets (PDF, SVG and PNG) in `figures/`:
acquisition diagnostics (Fig. 8), paired geometry revisions (Fig. 9), depth and
coverage (Fig. 10), support/contact stability (Fig. 11), and task contact traces
(Fig. 13). No original RGB-D sequence, full scene, simulator, network connection,
or GPU is needed after dependency installation. The plotting process rejects
external scene-data reads. Helvetica is used when installed; otherwise Matplotlib's
bundled DejaVu Sans is used. Numerical checks are font-independent.

## What the evidence contains

- Acquisition: all 67 eligible reserved pairs in 34 temporal blocks, including
  62 lower and five higher residuals; the separate depth sweep retains all offsets.
- Paired geometry: common camera rays, 14 baseline and 34 targeted views with
  two shared frames; all category tails and the cable-exclusion sensitivity remain.
- Tiny-room R2: 24 logged views, 23 scored; frame 478 has no source-valid rays.
  Model-hit coverage is 497,277 / 517,755 (96.04%).
- Support: eleven geometric checks and a separate six-item rigid-contact check.
- Execution: complete modeled task records; the 25 Hz replay peak and the 1 kHz
  contact-audit peak remain distinct. Every cleaning stage is retained.
- Maintenance: twelve offline transaction checks and source snapshots for
  parent-aware local USD pose writes, stale-base rejection and rollback.

The manuscript's system-scope matrix and limitations section define what each
record establishes. These are archived engineering records and deterministic
recomputations, with no new randomized or hardware trials in this release.

## Repository layout

`analysis/` holds frozen chart inputs and portable plotting/checking scripts.
`evidence/` holds selected source records, the E42 accounting report and inspected
implementation snapshots. E42 also includes saved per-ray masks and pooled
residual arrays; `verify_tiny_masks.py` recomputes all 24 frame populations and
pooled residual statistics from those arrays. Its evaluator snapshot preserves
the original protocol with personal paths redacted as `${SCENE_ROOT}`; rerunning
the full ray-casting evaluator requires the owning tiny-room scene/capture
project and its original dependencies.
`tools/local_asset_update.py` is the archived E10 writer;
it requires an appropriate USD package, NumPy and OpenUSD. `docs/` is a buildless
project page; serve the repository with `python -m http.server 8000` and open
`http://localhost:8000/docs/`. `qa/` contains generated reproduction reports.
The project page includes the 31-page English report and a 90-second silent
1080P overview with English captions. It has passed static link, resource and
JavaScript checks; a browser interaction review remains to be performed.

## Optional raw-feature acquisition audit

```bash
python analysis/evidence_audit_timing.py --source-root /path/to/capture_audit
```

This deeper audit requires the owning capture-audit directory (raw poses, cached
features, timing reports and original helper scripts). Those large source inputs
are separate from the self-contained figure-reproduction package. The archived
result and original source hashes are included for provenance.

## Provenance and release handling

`RELEASE_PROVENANCE.json` records original and distributed hashes. Public copies
redact personal filesystem prefixes and private host addresses; the numerical
arrays, source IDs and measurement semantics are retained. The paper's historical
evidence hashes refer to originals, while the release manifest identifies these
distributed copies. Full RGB-D captures and scene packages are distributed
separately from this audit repository.

## Citation

```bibtex
@misc{jiang2026agenticdigitaltwins,
  title={Agentic Digital Twins: From RGB-D Observations to Editable,
         Interactive, and Maintainable Worlds},
  author={Jiang, Peifeng and Chen, Wei and Chen, Xieyuanli and Yu, Yunfan
          and Dong, Wenzhen and Guo, Jiaxin and Meng, Qiwei and Wang, Gang
          and Liu, Yun-Hui},
  year={2026},
  howpublished={Technical report},
  url={https://github.com/Ziya-Jiang/Agentic-Digital-Twins}
}
```
