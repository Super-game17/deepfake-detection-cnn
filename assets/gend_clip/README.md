# Published GenD candidate

Authors' [GenD CLIP-L/14 weights](https://huggingface.co/yermandy/GenD_CLIP_L_14), implementing the WACV 2026 paper [Deepfake Detection that Generalizes Across Benchmarks](https://github.com/yermandy/GenD). The MIT license is included in `LICENSE`; the code revision, model revision, CLIP configuration revision, labels, and verified checkpoint checksum are recorded in `provenance.json`.

The 1.2 GB safetensors file and resumable download state are ignored by Git. Fetch it explicitly with `python -m src.download_gend`. The app does not download this model during analysis. The adapter uses strict local safetensors loading, without executing remote model Python or fetching an unused CLIP text encoder. Install `requirements-research.txt` for this optional comparison.

**Experimental, rejected for deployment:** it did not pass the recorded validation requirements in this project's pipeline. The active app continues to use `exp_robust_v3`. See [the measured comparison](../../reports/gend-comparison-results.md).
