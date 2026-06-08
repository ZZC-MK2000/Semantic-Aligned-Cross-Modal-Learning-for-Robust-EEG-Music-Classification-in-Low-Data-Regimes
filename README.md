# NMED-T CLIP-EEG Image Project

This standalone project operationalizes a CLIP-like EEG pipeline on NMED-T-derived features:

1. Build EEG images from `processed_data/{train,val,test}_features.csv`.
2. Inject music metadata into image panels (song name, BPM, Hz, duration).
3. Stage-1 pretraining: EEG-image and text contrastive alignment.
4. Stage-2 fine-tuning: EEG-image classification (with optional light contrastive regularization).

## Why this project

- It is independent from existing training scripts.
- It allows quick experiments where music metadata is directly embedded into image samples.
- It provides a bridge toward EEG-image + language supervision.

## Project structure

- `src/image_builder.py`: converts feature rows into EEG+metadata images and writes `manifest.csv`.
- `src/song_metadata.py`: 10-song metadata table (from your provided chart).
- `src/dataset.py`: dataset, tokenizer, vocabulary, and batch collation.
- `src/model.py`: CLIP-like dual encoder + classifier.
- `src/train_clip_eeg.py`: two-stage training and evaluation.
- `src/run_pipeline.py`: one-command build + train entry.

## Install

```bash
cd clip_eeg_image_project
pip install -r requirements.txt
```

## Run end-to-end

```bash
python -m src.run_pipeline \
  --processed-data-dir ../processed_data \
  --image-root ./artifacts/images \
  --train-output-dir ./artifacts/train \
  --force-channels 128 \
  --trigger-channel-index -1 \
  --pretrain-epochs 20 \
  --finetune-epochs 40 \
  --batch-size 32 \
  --pretrain-lr 2e-4 \
  --finetune-lr 1e-4 \
  --weight-decay 1e-3
```

## Outputs

- `artifacts/images/manifest.csv`
- `artifacts/images/{train,val,test}/.../*.png`
- `artifacts/train/best_clip_eeg.pt`
- `artifacts/train/metrics.json`

## Notes

- This baseline uses NMED-T processed features as source, then renders EEG spatial maps.
- For `--force-channels 128`, image builder uses an 8x16 serpentine channel grid.
- Trigger/status channel removal is enabled by default to avoid label leakage.
- Use `--trigger-channel-index` to choose which channel to drop (default `-1`, i.e., last channel).
- If label format is not numeric/song-index style, metadata falls back to `Unknown music piece`.
- You should keep your existing train/val/test leakage safeguards when updating source features.

## Notebook evaluation protocol

`train_and_analysis/semantic_validity_experiment.ipynb` and `train_and_analysis/training_results_analysis.ipynb`
now use one shared subject-level evaluation protocol for strict comparability:

- protocol id: `subject_protocol_18_1_1`
- subject split: 18 pretrain-train + 1 pretrain-val + 1 finetune/test subject
- within finetune subject: `finetune_ratio=0.7` for finetune/test row split
- protocol seed: `42`
- shared split directory: `artifacts/protocol_18_1_1_shared/seed_42`
- split metadata file: `split_meta_18_1_1.json`

The same default training hyperparameters are aligned across both notebooks unless an experiment
explicitly overrides a variable.
