# HOG-based Object Classification with Sliding Windows

This project extracts HOG features from sliding windows and classifies them with a small PyTorch MLP. It uses ten COCO object classes together with a background class and evaluates the results at different IoU thresholds.

## Pipeline

1. `main.py` prepares the HOG feature arrays.
2. `train.py` trains and evaluates the classifier.
3. `test.py` evaluates the saved model.
4. `visualize_image.py` draws predictions on a sample image.

## Setup

```bash
pip install -r requirements.txt
```

Place the prepared COCO subset in `data_10_class/`, then run:

```bash
python main.py
python train.py
```

The dataset and generated HOG feature archive are not included because of their size.
