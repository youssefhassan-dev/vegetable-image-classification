# Vegetable Image Classification

A Keras CNN that classifies a photo into one of 15 vegetables, with a Streamlit app on top.

[**Live demo →**](https://vegetable-image-classification.streamlit.app//)


## What it does

`notebook.ipynb` downloads the Kaggle Vegetable Image Dataset, counts and plots the class distribution across the three splits, builds the image generators, defines and trains a small CNN, evaluates it, plots the accuracy and loss curves, and saves the trained model to `weights/vegetable_cnn.keras`.

`app.py` loads that file and gives you a single-image demo: upload a jpg, png or webp and it shows the predicted class, the confidence, the full probability table for all 15 classes, and a bar chart of the top 5. There is also a button that gives the uploaded image back as PNG.

The app reads the input size from the loaded model, resizes the image to it, and divides by 255, the same rescale the notebook trained with. If `weights/vegetable_cnn.keras` is missing, it stops with an error telling you to run the notebook first.

The trained model is committed, so you can run the app without training anything. Training is only needed to reproduce the numbers or change the model.

## Dataset

[Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) by M Israk Ahmed, slug `misrakahmed/vegetable-image-dataset`, licensed CC BY-SA 4.0. 21,000 JPG images at 224x224, 1,400 per class, photographed by the dataset authors at a vegetable farm and market.

| Split      | Images per class | Images  |
| ---------- | ---------------- | ------- |
| Train      | 1,000            | 15,000  |
| Validation | 200              | 3,000   |
| Test       | 200              | 3,000   |

15 classes, in the alphabetical order the Keras generators assign them:

`Bean`, `Bitter_Gourd`, `Bottle_Gourd`, `Brinjal`, `Broccoli`, `Cabbage`, `Capsicum`, `Carrot`, `Cauliflower`, `Cucumber`, `Papaya`, `Potato`, `Pumpkin`, `Radish`, `Tomato`

The dataset is perfectly balanced: every class has the same count in every split, so no class weighting is needed.

It is not committed to this repository. It is about 545 MB of JPGs, which does not belong in git, and `dataset/` is in `.gitignore`. Two ways to get it:

- Download it from the Kaggle link above and put the train, test and validation folders under `dataset/vegetables/`.
- Or let the notebook do it: it calls `kagglehub.dataset_download("misrakahmed/vegetable-image-dataset")` and copies the downloaded `Vegetable Images` folder into `dataset/`. You need a Kaggle account for kagglehub.

The notebook reads `dataset/vegetables/{train,test,validation}` with those paths hardcoded, so if your copy lands somewhere else, edit those three lines.

## Model

A plain CNN built with `Sequential`. No transfer learning, no pretrained weights:

| Layer                    | Output shape        | Params |
| ------------------------ | ------------------- | ------ |
| Conv2D 32, 3x3, same     | (None, 224, 224, 32) | 896    |
| MaxPooling2D 2x2         | (None, 112, 112, 32) | 0      |
| Conv2D 64, 3x3, same     | (None, 112, 112, 64) | 18,496 |
| MaxPooling2D 2x2         | (None, 56, 56, 64)   | 0      |
| Conv2D 128, 3x3, same    | (None, 56, 56, 128)  | 73,856 |
| MaxPooling2D 2x2         | (None, 28, 28, 128)  | 0      |
| GlobalAveragePooling2D   | (None, 128)          | 0      |
| Dense 512, ReLU          | (None, 512)          | 66,048 |
| Dropout 0.5              | (None, 512)          | 0      |
| Dense 15, softmax        | (None, 15)           | 7,695  |

Input 224x224x3. 166,991 parameters in total, 652 KB as float32, all trainable.

`GlobalAveragePooling2D` averages each of the 128 feature maps down to one number, so the head sees 128 values instead of a flattened 28x28x128 tensor. That is what keeps the whole model at 167k parameters: a `Flatten` at that point would feed 100,352 values into the dense layer and put tens of millions of weights in a single layer. The committed model file is 2.0 MB on disk, about three times the weight size, because `.keras` stores the optimizer state next to the weights and Adam keeps two moment arrays.

## Training setup

- Optimizer `adam`, loss `categorical_crossentropy`, metric `accuracy`, batch size 32.
- 15 epochs with `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`.
- Augmentation on the training generator only: rescale 1/255, rotation 20 degrees, width and height shift 0.2, shear 0.2, zoom 0.2, horizontal flip. The validation generator only rescales.
- Trained on one GPU, an NVIDIA RTX 2070 SUPER, at 60 to 75 seconds per epoch over 375 steps.

Early stopping never fired: validation loss improved often enough that it never went five epochs without a gain, so all 15 epochs ran. Validation loss was lowest at the last epoch (0.2110), so `restore_best_weights` returned the epoch-15 weights, which is what got saved and evaluated.

Worth knowing: validation accuracy peaked at epoch 14 (0.9500), one epoch before validation loss did. The callback watches loss, so the committed model is the epoch-15 one at 0.9383 accuracy, not the 0.9500 the curve shows.

## Evaluation

The notebook was executed and its outputs are committed, so everything in this section is what it actually printed.

### Training and validation results

| Epoch | Train acc | Train loss | Val acc | Val loss |
| ----- | --------- | ---------- | ------- | -------- |
| 1     | 0.3108    | 1.9957     | 0.3733  | 1.8517   |
| 2     | 0.5506    | 1.3241     | 0.6383  | 1.0489   |
| 3     | 0.6639    | 1.0056     | 0.7667  | 0.7603   |
| 4     | 0.7277    | 0.8211     | 0.8017  | 0.6932   |
| 5     | 0.7622    | 0.7159     | 0.8117  | 0.5524   |
| 6     | 0.8001    | 0.6187     | 0.8250  | 0.5653   |
| 7     | 0.8259    | 0.5503     | 0.8617  | 0.4318   |
| 8     | 0.8403    | 0.4981     | 0.9000  | 0.3391   |
| 9     | 0.8541    | 0.4452     | 0.9200  | 0.3006   |
| 10    | 0.8664    | 0.4260     | 0.9167  | 0.2822   |
| 11    | 0.8838    | 0.3647     | 0.9300  | 0.2329   |
| 12    | 0.8900    | 0.3473     | 0.9100  | 0.2974   |
| 13    | 0.8994    | 0.3193     | 0.9367  | 0.2146   |
| 14    | 0.9079    | 0.2986     | 0.9500  | 0.2208   |
| 15    | 0.9168    | 0.2764     | 0.9383  | 0.2110   |

Final `model.evaluate`, run on the epoch-15 weights:

```
Training Accuracy:   0.9305
validation Accuracy: 0.9383
Training loss:       0.2212
validation loss:     0.2110
```

**93.83% validation accuracy on 600 validation images.** That is the headline number this project has.

One note on the training figure: 0.9305 (93.05%) was measured by evaluating `train_data`, which comes from the augmented generator, so those batches were freshly transformed rather than the original files. That is why it reads higher than the 0.9168 in the last epoch column. It is accuracy on augmented training data, not a plain pass over the training set.

### What is missing: no test evaluation

The committed notebook never evaluates the test split. The 3,000 test images are counted in the EDA table and then not used again; there is no `flow_from_directory` call on `test_path`, no `model.evaluate` on it, and no predictions.

So this repository has no held-out test accuracy. It also has no per-class precision, recall or F1, and no confusion matrix, because the notebook stops at overall accuracy. Which vegetables get confused with which is not measured here; the pairs worth watching are Bitter_Gourd / Bottle_Gourd, Cabbage / Cauliflower and Papaya / Pumpkin.

The 93.83% is a validation number on 600 images, where one image is 0.17%. Treat it as a training-time check, not a result.

### How to evaluate on the test split

This is not in the notebook yet. Add it after the model is trained, or after loading the committed weights, and it produces the numbers the section above is missing:

```python
from sklearn.metrics import classification_report, confusion_matrix

test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False,          # required: keeps file order aligned with test_data.classes
)

test_loss, test_accuracy = model.evaluate(test_data)
print("test accuracy:", test_accuracy)
print("test loss:", test_loss)

y_pred = model.predict(test_data, verbose=0).argmax(axis=1)
y_true = test_data.classes      # same order as the files, because shuffle=False

print(classification_report(
    y_true, y_pred,
    target_names=list(test_data.class_indices.keys()),
))
print(confusion_matrix(y_true, y_pred))
```

`shuffle=False` is the part that matters. With shuffling on, `y_true` no longer lines up with the predictions and the report is garbage that still looks plausible. `class_indices` is alphabetical, which is the same order as `CLASS_NAMES` in `app.py`.

`scikit-learn` is already in `requirements.txt`, so this snippet has what it needs, but nothing in the notebook imports it yet.

## Limitations

- **Only part of the data was used.** The generators were given `validation_split=0.2` on folders that the dataset had already split, so training ran on 12,000 of the 15,000 training images and validation on 600 of the 3,000 validation images. The two printouts in the notebook, `Found 12000 images` and `Found 600 images`, are the only sign of it. 3,000 training images and 2,400 validation images were never seen, and the test split was never touched. That is 5,400 labelled images out of 21,000 unused, on top of the 3,000 test images.
- **The headline metric is validation, not test.** 93.83% comes from 600 images the model was checked against epoch by epoch. There is no independent number.
- **The accuracy shown by the curves is not the accuracy of the saved model.** Validation accuracy reached 0.9500 at epoch 14, but the callback restores the lowest validation loss, which was epoch 15 at 0.9383. Both numbers are real; the committed weights are the second one.
- **One run, one split, no cross-validation.** Nothing here shows how far the number moves between runs or seeds.
- **Single vegetables on clean backgrounds.** The dataset images are one vegetable per frame. The app has not been tried on a real kitchen counter photo, on several vegetables in one frame, or in poor light.
- **Preprocessing is duplicated.** The notebook rescales inside the generator and `app.py` rescales inside `preprocess_image`. They agree today, but nothing enforces it.
- **`requirements.txt` is written for the app, not the notebook.** It pins `tensorflow-cpu`, which is right for a free Streamlit deploy, and it leaves out `kagglehub` and `matplotlib`, which the notebook imports. Training on a GPU needs the GPU build of TensorFlow.

## Project structure

```
vegetable-image-classification/
├── notebook.ipynb              # download, EDA, generators, model, training, evaluation, export
├── app.py                      # Streamlit single-image demo
├── weights/
│   └── vegetable_cnn.keras     # trained model, 2.0 MB, committed so the app runs as-is
├── requirements.txt            # streamlit, tensorflow-cpu, numpy, pandas, Pillow, scikit-learn
├── packages.txt                # apt packages for Streamlit Community Cloud: libgl1, libglib2.0-0
├── .gitignore                  # dataset/, .venv/, __pycache__/, *.pyc, .ipynb_checkpoints/
└── README.md
```

Not in the repository:

```
dataset/                        # 21,000 images, ~545 MB, from Kaggle
```

## How to run

1. Install the dependencies. `requirements.txt` covers the app and the evaluation snippet:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the notebook, add the two packages it imports that are not in that file:

```bash
pip install kagglehub matplotlib
```

2. Get the dataset, either from the Kaggle link above into `dataset/vegetables/`, or by letting the notebook download it with kagglehub.

3. Run the app from the repository root, because `app.py` looks for the model at `weights/vegetable_cnn.keras` relative to its own file:

```bash
streamlit run app.py
```

The committed model means this works immediately. To retrain, open `notebook.ipynb` in Jupyter from the repository root and run all cells; it trains for up to 15 epochs and overwrites `weights/vegetable_cnn.keras`.

`packages.txt` lists two apt packages, `libgl1` and `libglib2.0-0`, so the same repository deploys on Streamlit Community Cloud, which installs those before the Python requirements.

## What I learned

- **Where the parameters were hiding.** `GlobalAveragePooling2D` instead of `Flatten` is the whole difference between a model that could not be committed and one that is 2.0 MB with 167k parameters. The convolutions hold 93,248 of those; the rest is the dense head. The flattened feature map was the reason the model was enormous, and averaging it away costs nothing in code.
- **A generator keeps augmenting after training.** `train_datagen` carries the rotations and flips, and `model.evaluate(train_data)` draws from that same generator, so the reported training accuracy is measured on freshly augmented batches rather than on the files themselves. That is a real quantity, but it is not the per-epoch training column, and the 0.9305 against 0.9168 gap is that difference rather than an improvement.
- **The callback optimises loss, not the metric I care about.** Validation accuracy was best at epoch 14, validation loss at epoch 15, so the model that got saved is not the one that scored highest. `monitor='val_accuracy'` would have saved a different checkpoint. Choosing the monitored quantity is a decision, not a default.
- **`validation_split` on an already split dataset quietly throws data away.** The dataset ships with train, validation and test folders; adding `validation_split=0.2` on top left 12,000 training images and 600 validation images in use. Nothing in the output says "you are training on 80% of your data" loudly enough to notice. Read the `Found N images` lines.
- **Class order is a hidden contract.** `flow_from_directory` assigns indices alphabetically and `app.py` hardcodes the 15 names in that same order. If the folders and that list ever disagree, the app keeps working and returns confidently wrong labels with no error. The comment in `app.py` exists for that reason.
- **Stopping at accuracy leaves you unable to say what went wrong.** Overall accuracy is the only number this notebook produces, so a class that is systematically confused with its neighbour is invisible. The confusion matrix is a few lines of code and it is the difference between a score and an understanding.

## Next steps

- Evaluate on the 3,000-image test set and commit the classification report and confusion matrix, using the snippet in Evaluation. That is the first missing piece, and it decides whether 93.83% holds up.
- Drop `validation_split` and use the dataset's own train and validation folders, so all 18,000 labelled images are used. That is the cheapest accuracy available here.
- Change the callback to `monitor='val_accuracy'`, or evaluate both checkpoints, so the saved model is the one with the best accuracy rather than the best loss.
- Fine-tune a pretrained backbone (MobileNetV3 or EfficientNetB0) and put it next to this CNN as a baseline comparison, the same way my spam project compares its from-scratch model with the scikit-learn one.
- Move the resize-and-rescale step into a shared module imported by both the notebook and the app.
- Add `kagglehub` and `matplotlib` to `requirements.txt`, or split it into an app file and a notebook file, so one install covers both.
- Add brightness and contrast augmentation, then test on photos taken with a phone rather than on the dataset's own images.
