# F26-12: Can Early Training Dynamics Predict Out-of-Distribution Generalization?

AI2002 Artificial Intelligence (BDS-5A), FAST NUCES Lahore. Track A: Research and Development.

**Group:** Laiba Shahzad (24L-2600, lead), Abdul Ahad (24L-2594), Yousuf (24L-2539)
**Instructor:** Hajra Waheed. **TA:** Saad Bin Ather.

## What this project does

Neural networks trained on data with a shortcut (an easy feature that predicts the label in training but not in deployment, such as digit colour or image background) tend to rely on it and can fail when it stops working. We ask:

> If a model is observed for only the first 10-20% of training, can signals computed from that window predict its final accuracy on shifted data, and do they predict it better than Average Thresholded Confidence (ATC) and Agreement-on-the-Line (AGL) computed on the fully trained model?

Each trained model is one data point. Signals are measured at checkpoints at 5, 10, 15 and 20% of training (and 100% for reference); the target is the final accuracy on shifted data.

|Early signal|Short description|
|-|-|
|Prediction depth|k-NN probes on hidden layers; the first layer from which all later layers agree with the network's answer|
|Gradient-starvation proxy (our own definition)|Loss and gradient of shortcut-mismatched against shortcut-aligned training images|
|Reliance|Accuracy lost when the shortcut is removed or changed (Colored MNIST), or the accuracy gap between matching and mismatching groups (Waterbirds)|

Static baselines: ATC (raw and calibrated) and, on Waterbirds, AGL. A recipe-only reference (`p\_only` on Colored MNIST, `type\_only` on Waterbirds) checks whether a signal adds anything beyond the training recipe.

## Data and models

||Colored MNIST|Waterbirds|
|-|-|-|
|Data|Built from MNIST; 10 hues; shortcut strength p in {0.10, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99}; test sets: reversed (colour always wrong) and uncorrelated|Original release (Sagawa et al.), 11,788 images; split table built in `01\_datasetup`|
|Models|SmallCNN and SmallMLP, trained from scratch (Adam, batch 128, 5 epochs)|ResNet-18, pretrained or from scratch (SGD, batch 64, 20 epochs)|
|Population|290 models (seeds, learning rates, widths)|20 models (5 recipes x 4 seeds)|
|Target|Accuracy on the reversed test set|Average and worst-group test accuracy|

## Main results (summary)

Full tables, figures and error analysis are in the report (`report/F26-12\_final\_report.pdf`).

* **Colored MNIST (leave-one-p-out, 10% checkpoint):** every early-signal group beats `p\_only` (MAE 0.0704); the best, `all\_signals`, has MAE 0.0378. ATC (raw) has MAE 0.0274 and is lower than every early signal. ATC over-estimates accuracy when the shortcut is strong (p of 0.97 and above), especially for the MLP.
* **Waterbirds (leave-one-configuration-out, 10% checkpoint):** `type\_only` (pretrained or not) has the lowest MAE (0.032) and no signal beats it. ATC over-estimates (MAE 0.101); AGL has MAE 0.084. The combined signals beat ATC and AGL clearly at the 15% checkpoint only, so we treat that as suggestive, not established.
* **Within one training recipe,** the early signals say little about which seed does better.
* **Bias check:** both datasets show strong shortcut bias. On Waterbirds, accuracy on the worst group (waterbird on land) is 0.449 for pretrained and 0.077 for scratch models.
* Reliance scores computed on data that looks like the OOD set (`reliance\_random`, `reliance\_val`) are flagged as leaky: they are nearly a direct measurement of OOD accuracy.

## Setup

* **Platform:** Google Colab with a GPU runtime (the free T4 is enough). Notebooks 02, 04 and 06 need the GPU (training and signal computation); 01, 03, 05 and 07 do not.
* **Python packages:** PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow. All are preinstalled on Colab.
* **Google Drive:** every notebook mounts Drive and uses one folder, `MyDrive/F26\_12`:

```
F26\_12/
  data/
    mnist/                          MNIST files
    colored\_mnist\_colors.npz        colour assignments (and \*\_extra\_p.npz, colored\_mnist\_stats.npz)
    waterbirds/
      waterbird\_complete95\_forest2water2/   images and metadata.csv
      waterbirds\_meta\_with\_splits.csv       split table (train\_fit, id\_holdout, val, test)
  phase3\_outputs/                   phase3\_results.csv and checkpoints/ (5 weight files per Colored MNIST model)
  phase4\_outputs/                   signals.csv, predictions/, tables/, figures/
  phase5\_outputs/                   waterbirds\_results.csv, wb\_predictions/
```

## How to run and reproduce

Run each notebook from top to bottom. Do not skip the self-check and timing cells; they catch mistakes before the long runs. The training and signal notebooks are **resumable**: one row is saved after every model and finished models are skipped, so you can run a notebook again after a disconnect.

1. **`01\_datasetup.ipynb`** builds everything in `F26\_12/data`. The Waterbirds download is large; if the extraction onto Drive stops part-way, extract the archive again and check that `metadata.csv` and all 11,788 listed images exist before continuing.
2. **`02\_training\_gpu\_v3.ipynb`** (use this one; `02\_training` is the first CPU implementation). Enable the GPU runtime, run the plan cell, then the training batches one at a time. About 7.5 seconds per CNN model on a T4. Writes `phase3\_results.csv` and the checkpoints.
3. **`03\_evaluation\_and\_plots.ipynb`** (optional): Phase 3 verification and plots.
4. **`04\_signals.ipynb`** loads the checkpoints and writes `signals.csv` and the saved predictions. The recomputed accuracies must match the stored ones (Check 1 in the notebook).
5. **`05\_evaluation.ipynb`** produces the Colored MNIST tables and figures.
6. **`06\_waterbirds\_train\_signals.ipynb`** trains the 20 ResNet-18 models (about 2 minutes per model, about 40 minutes in total on a T4) and writes `waterbirds\_results.csv` and the predictions. Settings (image size, epochs, seeds, recipes, `MAX\_MINUTES`) are in the second cell.
7. **`07\_waterbirds\_eval.ipynb`** needs no GPU. It reads `waterbirds\_results.csv` and the predictions from Drive, or from the Colab file panel (`/content/waterbirds\_results.csv` and `/content/wb\_predictions.zip`), and writes all tables and figures; the last cell zips and downloads them.

**Seeds.** Colored MNIST: seeds 0 to 9 (CNN) and 0 to 4 (MLP); colour assignments use seed 0 plus a fixed offset per p. Waterbirds: seeds 0 to 3; split seed 0. Fixed image subsets for the probes and gradient proxy use seed 123.

## Model files

Every Colored MNIST model saves five weight files (at 5, 10, 15, 20 and 100% of training), named `<arch>\_<run\_id>\_ck<NN>.pt` (the first 18 CPU models use `cnn\_p<p>\_seed<s>\_ck<NN>.pt`). Load them with the `SmallCNN` and `SmallMLP` class definitions in `02\_training\_gpu\_v3.ipynb` and `04\_signals.ipynb`. Waterbirds models are not saved as weights; their predictions on the hold-out, validation and test splits are saved per model in `wb\_predictions/`.

## Limitations

* The Waterbirds population is small (20 models in 5 recipes, dominated by pretrained against scratch), so intervals are wide.
* Colored MNIST has only 10 values of p; models with the same p share the same colour assignment.
* Not done: AGL on Colored MNIST (final-model predictions are saved by `04\_signals`, so it can be added without retraining), the colour-uncorrelated test set as a target, paired tests between signals, and a segmentation-based reliance ablation on Waterbirds (the release has no segmentation masks, so reliance there is a group-accuracy gap).

## References and external resources

* Baldock et al., *Deep Learning Through the Lens of Example Difficulty*, NeurIPS 2021 (prediction depth).
* Pezeshki et al., *Gradient Starvation: A Learning Proclivity in Neural Networks*, NeurIPS 2021.
* Garg et al., *Leveraging Unlabeled Data to Predict Out-of-Distribution Performance*, ICLR 2022 (ATC).
* Baek et al., *Agreement-on-the-Line*, NeurIPS 2022 (AGL).
* Arjovsky et al., *Invariant Risk Minimization*, 2019 (Colored MNIST idea).
* Sagawa et al., *Distributionally Robust Neural Networks for Group Shifts*, ICLR 2020 (Waterbirds).
* Yang et al., *Identifying Spurious Biases Early in Training through the Lens of Simplicity Bias*, AISTATS 2024.
* Datasets: MNIST; Waterbirds, built from CUB-200-2011 (Wah et al.) and Places (Zhou et al.). ResNet-18 (He et al.) with torchvision ImageNet weights for the pretrained models. PyTorch and scikit-learn.

The full reference list is in the report.

