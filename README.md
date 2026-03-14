# MIE1517 Bird Song Project

Course project workspace for bird-song data preparation, conditional diffusion training, evaluation, and report delivery.

Published code repository: [https://github.com/Andyzhou2431/mie1517-birdsong-project](https://github.com/Andyzhou2431/mie1517-birdsong-project)

## Frozen Final Baseline

The canonical final submission baseline in this workspace is the saved `cfg_guidance_v1` run.

- Checkpoint: `artifacts/checkpoints/cfg_guidance_v1/best.pt`
- Evaluation summary: `artifacts/eval/cfg_guidance_v1/metrics_summary.json`
- Headline metrics: `real_test_accuracy = 0.495`, `generated_target_accuracy = 0.400`
- Listening-test bundle size: `20`
- New-data demo for the report: a held-out clip from the `test` split

This repo is being prepared for a lightweight public code release. Raw data, cached features, checkpoints, generated audio, and bulky artifacts are intentionally excluded from Git tracking.

## Dataset

- Primary dataset: Kaggle Bird Song Data Set
  [Bird Song Data Set](https://www.kaggle.com/datasets/vinayshanbhag/bird-song-data-set/data)
- Local raw-data location in this workspace: `data/raw/Dataset_5`

## Install

```bash
python -m pip install -r requirements.txt
```

## Use The Frozen Final Artifacts

Generate class-conditional samples from the saved final checkpoint:

```bash
python sample.py --checkpoint artifacts/checkpoints/cfg_guidance_v1/best.pt --species "Cardinalis cardinalis" --num-samples 4 --device cuda --guidance-scale 2.5
```

Re-run the evaluation bundle against the frozen checkpoint:

```bash
python evaluate.py --checkpoint artifacts/checkpoints/cfg_guidance_v1/best.pt --device cuda --guidance-scale 2.5
```

Export the final walkthrough notebook to HTML:

```bash
python -m nbconvert --to html --execute notebooks/reports/MIE1517_final_report_walkthrough.ipynb --output-dir artifacts/eval/report_preview
```

Note: the public repo includes the exported HTML report, but re-executing the notebook requires the external Kaggle dataset plus locally generated artifacts such as cached features and the frozen checkpoint.

## Optional Reproduction Run

If you want to retrain a comparable baseline instead of relying on the frozen artifacts, write it to a new run directory so the final submission assets stay unchanged:

```bash
python train.py --run-name cfg_guidance_v1_repro --device cuda --label-drop-prob 0.1
```

## Project Layout

```text
project/
|- docs/                      # Course handouts and project writeups
|- notebooks/                 # Analysis and report notebooks
|- scripts/                   # Standalone helpers
|- src/birdsong/              # Reusable data, model, inference, and eval code
|- train.py                   # Main conditional diffusion training entrypoint
|- sample.py                  # Sample generation from a trained checkpoint
|- evaluate.py                # Probe-classifier evaluation + listening-test bundle
`- requirements.txt           # Reproducible dependency spec
```

## Notes

- Training, sampling, and evaluation scripts resolve the project root automatically.
- The strongest current setup uses classifier-free guidance: label dropout during training plus guided sampling at inference time.
- The final report notebook is pinned to `cfg_guidance_v1` so future experiments do not silently change the submission content.
- Public repo for submission sharing: [https://github.com/Andyzhou2431/mie1517-birdsong-project](https://github.com/Andyzhou2431/mie1517-birdsong-project)
