# rPPG skin-tone proxy study

Code for *Luma-Based Skin-Tone Proxies Can Be Inseparable from Image Brightness in Uncontrolled Video:
A Case Study of Apparent Bias in Pretrained rPPG Models on a Two-Site Dataset* (UrRehman and Ujager).

## What is here
- `notebooks/rPPG_SkinTone_Bias_Study.ipynb`: the full analysis (inference, statistics, frame-rate controls, and a cell that checks every number quoted in the paper against its output).
- `src/rppg_inference.py`: PURE-pretrained DeepPhys / PhysNet / EfficientPhys inference (180-frame chunks, 15 fps). SHA-256 begins `69e7418de5c042eb`, matching the paper. It is not standalone: the notebook executes it after defining `TOOLBOX_PATH`, `DATASET_PATH`, `OUTPUT_PATH` and `backup_to_drive`. Run it through the notebook.
- `results/`: provenance hashes and, once added, the prediction and colour CSVs.
- `scripts/record_environment.py`: prints package versions and the toolbox and dataset commits.

## Data (not redistributed)
Videos come from the public release of Dasari et al., npj Digital Medicine 4:91 (2021):
`github.com/AiPEX-Lab/rppg_biases` (MIT; commit `e8e1da5020997de8aace471e17731e4bce8343b6`).
The notebook clones it. rPPG-Toolbox (`github.com/ubicomplab/rPPG-Toolbox`) is cloned by the notebook for the pretrained PURE weights.

## Run
Open the notebook in Colab or locally, set the path cell, and run top to bottom. Python 3.13, see `requirements.txt`.

## Licence
MIT. The dataset and toolbox keep their own licences.
