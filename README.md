# KinDroid: Multi-Teacher Distillation for Class-Incremental Android Malware Family Classification

## Introduction

KinDroid learns new Android malware families while retaining the ability to recognize earlier ones. It uses grayscale images derived from Android packages. At each update, KinDroid freezes existing feature branches and adds a new one. The initial model provides a fixed reference for the original families. The previous model teaches the families introduced in earlier updates. After pruning, KinDroid fine-tunes the new branch on pairs of easily confused new and replayed samples.

Over the initial task and ten updates, KinDroid achieved mean accuracies of 86.93% on AMD, 73.93% on VirusShareImg and 70.67% on VirusShareYearsImg across three training seeds.

![](framwork.png)

## How To Use

### Run experiment

1. Use Python 3.10–3.12. Install a matching PyTorch and torchvision pair for your GPU, then run `pip install -r requirements.txt`.
2. Select a configuration in `exps/` (`kindroid.json`, `replay.json`, `icarl.json`, `bic.json` or `foster.json`).
3. Place the image archives as described below and run `python main.py --config=./exps/kindroid.json` from the repository root.

### Datasets

Download the images for the setting you want to run. Choose **one source per row** from the [revised release](https://drive.google.com/drive/folders/1iuqS1_Pr6x3AMA0KPXmhqvWiUuods_k6) or the [original archives](https://drive.google.com/drive/folders/1zRYfso7YJlm8SooZtosUkVHpsZw5ICr_?usp=drive_link). Both use the same evaluation split. Place the ZIP files in `data/` without extracting them, or pass their directory with `--data-root PATH`.

| Setting | `--dataset` | Revised images | Original images | Train | Test |
| --- | --- | --- | --- | ---: | ---: |
| AMD | `amd` | [ZIP](https://drive.google.com/file/d/11LC_qE96wSfU8OXiVik7PTbcbgU12lYi/view?usp=sharing) | [`AMD.zip`](https://drive.google.com/file/d/15YIa6zYU_R8IcMlf3p4gB7Ln0qc6e1nQ/view?usp=sharing) | 18,067 | 3,456 |
| VirusShareImg | `vs` | [Part 1](https://drive.google.com/file/d/1RiFtM_BoYTkZLXF5PIWpTqaeriJHfZgI/view?usp=sharing) + [Part 2](https://drive.google.com/file/d/1Aw0MevDQgA5FanUIltkTRD5_14qtzOXS/view?usp=sharing) | [`Virusshare.zip`](https://drive.google.com/file/d/1KsmJB6l5swMgZuw1GunXrfJcAI7gtkb_/view?usp=sharing) | 44,418 | 9,718 |
| VirusShareYearsImg | `years` | [ZIP](https://drive.google.com/file/d/1puzbxRoSpOe2nPcg9ypEsoKddnYZeNza/view?usp=sharing) | [`Virusshareyear.zip`](https://drive.google.com/file/d/1oqcyqo8ke0TU9KJbPrGbjzNjPU3RCEJX/view?usp=sharing) | 20,865 | 9,770 |

**VirusShareImg** spans two ZIP files in the revised release. Keep both ZIP files in the same directory with their original names. The loader reads them together and assigns each image to training or testing using the manifest.

The loader verifies the required PNGs against the revised manifests and uses fixed family orders from [`resources/splits/`](resources/splits/). Folder names in the original archives only identify storage locations. The two VirusShare settings reuse images and are evaluated separately.

For independent verification, download the [split manifests and family orders](https://drive.google.com/file/d/1IAznzOI6jgF-XfmBfFidCWbr7wG72E8m/view?usp=sharing) or the [SHA-256 checksums](https://drive.google.com/file/d/1MXdKvpreeFfNHJmbYA0Sw6JZ9KDy0j2z/view?usp=sharing). The repository already includes the splits needed for training.

### Run

The default KinDroid run uses VirusShareYearsImg, training seed 1993 and GPU 0. To compare the five methods, select the same dataset and seeds for each configuration.

```bash
python main.py --config=./exps/kindroid.json
python main.py --config=./exps/kindroid.json --dataset vs --seed 1993 1994 1995
```

Add `--verify-only` to check the selected dataset without training. For a quick installation test using 36 AMD images, run `python main.py --config=./exps/kindroid.json --smoke --device cpu`. Full runs save per-stage reports, predictions and checkpoints under `runs/`. Use `--output-root PATH` to change the destination.

The default training protocol uses paired fine-tuning. For the teacher and weighting comparisons, add `--control prev_targets` or `--control fixed_weight`. The replay-budget and pruning controls use the `per_image` reference. Run `python main.py --help` for the available settings.

### Acknowledgments
This work is based on [**PyCIL**](https://github.com/G-U-N/PyCIL).

### Contact
If you have any questions, please contact the author Hongpeng Bai (bai931214@tju.edu.cn).
