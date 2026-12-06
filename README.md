# Waste Classification with a CNN

A deep-learning model that classifies a waste image as **organic** or **recyclable**, to support automated sorting.

![Training curves](screenshots/waste_2.png)

## Data
- Waste Classification Dataset — 13,880 organic and 10,825 recyclable images (24,705 total).
- Preprocessing and a train / validation / test split.

## Model and results
- A CNN built from scratch with TensorFlow / Keras (`Conv2D`, pooling, `Dense`), trained for 20 epochs.
- **Test accuracy: 91.3%** · **ROC AUC: 0.97**.
- Evaluated with a confusion matrix, classification report and ROC curve.
- Tested on real photos from outside the dataset:

| Image | Prediction |
|---|---|
| `plastic_bottle.jpg` | recyclable · 97.7% |
| `glass_bottle.jpg` | recyclable · 99.2% |
| `water_bottle_photo.jpg` | recyclable · 92.7% |
| `food_scraps.jpg` | organic · 98.4% |
| `vegetable_scraps.jpg` | organic · 99.0% |

| | |
|---|---|
| ![](screenshots/waste_3.png) | ![](screenshots/waste_4.png) |

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```
Upload an image (or pick a sample) and get the class with its confidence. On Windows you can also double-click `run.bat`.

![App](screenshots/ui.jpg)

## Repository
| Path | Contents |
|---|---|
| `waste_classification_cnn.ipynb` | Data loading, model, training and evaluation |
| `model/waste_classifier_cnn.h5` | Trained model (38 MB) |
| `app.py` | Streamlit interface |
| `samples/` | Real test images |
| `waste_classification_report.pdf` | Project report |

The dataset is not included. To retrain, place it under `data/waste_dataset` and run the notebook.

## Tech
Python · TensorFlow · Keras · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit

---
**Sami Durrah AlOmari** · [Portfolio](https://sami-durrah.github.io)
