# HAM10000 Skin Lesion Classification

Educational PyTorch computer-vision portfolio project using transfer learning with ResNet18 to classify HAM10000 images into seven labels: akiec, bcc, bkl, df, mel, nv, vasc.

**Medical disclaimer:** This project is for education and research only. It is not a medical device and must not be used for diagnosis or clinical decisions.

## Dataset
Download HAM10000 separately and check its license/terms. The dataset is not included in this repository.

Expected layout:
```text
data/
  HAM10000_metadata.csv
  images/
    ISIC_....jpg
```
The CSV must contain `image_id`, `dx`, and `patient_id`. Images should be named `<image_id>.jpg`.

## Run
```bash
pip install -r requirements.txt
python src/train.py --metadata data/HAM10000_metadata.csv --image-dir data/images --output-dir outputs
```

The script uses patient-level train/validation/test splits, class-weighted loss, a pretrained ResNet18, and reports test metrics plus a confusion matrix. No performance numbers are claimed here: run the experiment and report your measured results.

Do not upload the dataset, model weights, passwords, API keys, or private files to GitHub.
