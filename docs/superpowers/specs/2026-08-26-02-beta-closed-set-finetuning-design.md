# 02 Beta Closed-Set Fine-Tuning Design

## Goal

Fine-tune the existing 02 beta SegFormer-B4 model on all 500 labeled images and evaluate on the same 500 images. The acceptance target is mIoU >= 78% and aAcc >= 80%; mIoU >= 80% remains the stretch target. These numbers are closed-set fitting metrics and do not claim generalization to unseen images.

## Scope

- Reuse the current MMSegmentation project, Python environment, 500-image split, recovered masks, CLI, and 02 beta checkpoint.
- Add one concise fine-tuning configuration and its checkpoint/prediction directories.
- Do not add Optuna, a search database, a scheduler, or a new training subsystem.
- Do not use label copying, filename lookup, or post-processing that reads ground-truth masks during inference.

## Training Design

Start from the best 02 beta checkpoint. Optimize the existing model for the weak-IoU classes with a loss aligned more closely to mean IoU: cross-entropy plus Lovasz or Dice, subject to the losses already supported by the installed MMSegmentation version. Use moderate class weighting for Background, Barren, Agricultural, and Vehicle without allowing rare-class weights to dominate training.

Reduce augmentation that works against closed-set memorization. Keep geometrically safe operations such as horizontal flipping and crop/resize handling required by the model; remove or weaken strong color perturbation. Fine-tune all model parameters with a small learning rate for at most 12,000 iterations, evaluate every 500 iterations on the same 500 images, and retain the checkpoint with the highest mIoU. Stop early once a checkpoint has mIoU >= 78% and aAcc >= 80%.

## Evaluation and Inference

Use the existing 500 recovered masks and current metric implementation. Record mIoU, mAcc, aAcc, and per-class IoU for every evaluation checkpoint. After selecting the best checkpoint, run normal inference first; use flip/multi-scale TTA only if it improves the measured mIoU while preserving the normal CLI output contract.

## Failure Handling

- If a configured auxiliary loss is unavailable or incompatible, fall back to the simplest installed IoU-oriented loss rather than adding a custom framework component.
- If training becomes unstable or aAcc drops below 80%, reduce class weights or the auxiliary-loss coefficient and resume from the 02 beta checkpoint.
- If the best mIoU remains below 78% after 12,000 iterations, stop this single-run approach and report the result before considering the small manual grid or Optuna.

## Verification

- Confirm exactly 500 image/mask pairs are loaded.
- Smoke-test config loading and a short training run before the full run.
- Confirm checkpoint creation, 500 prediction files, CLI exit code zero, and metric reproduction from the saved predictions.
- Run the existing unit and CLI regression tests after configuration changes.
