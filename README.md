# Nigerian Food Image Classifier

A CNN-based image classifier that identifies 8 food dishes from a photo, combining Nigerian dishes with foreign ones. Built with TensorFlow/Keras and served through a Streamlit app.

**Live app:** _add Streamlit Cloud URL here after deploying_

## Categories

Afang Soup, Egusi Soup, Moi Moi, Rice and Stew, Pasta, Pizza, Sandwich, Waffles

## Model

- Custom CNN: 3x (Conv2D -> MaxPooling2D) blocks -> Flatten -> Dense(128) -> Dropout(0.5) -> Dense(softmax)
- Input size: 128x128
- Trained on 749 images (599 train / 150 test, stratified 80/20 split)
- Data augmentation: horizontal flip, rotation, zoom, contrast jitter

See [Food_Image_Recognition_Pipeline.ipynb](Food_Image_Recognition_Pipeline.ipynb) for the full training pipeline, and [model_info.json](model_info.json) for training parameters.

## Run locally

Requires **Python 3.12 or newer** (verified on 3.12 and 3.14).

```bash
pip install -r requirements.txt
streamlit run food_classifier_app.py
```

Upload a JPG/PNG of a dish and the app returns the predicted category.

To run the training notebook as well:

```bash
pip install -r requirements.txt -r requirements-notebook.txt
```

## Deploy

Deployed on [Streamlit Community Cloud](https://share.streamlit.io) pointing at `food_classifier_app.py` on the `main` branch. No Python version override is needed - the pinned dependencies resolve on the Python 3.14 that Community Cloud currently provisions.

The model file is tracked directly in the repo (38 MB), so no external model download or storage is required at startup.
