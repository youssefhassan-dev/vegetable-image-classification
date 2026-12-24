# Vegetable Image Classification

A Keras CNN that classifies a photo into one of 15 vegetables, with a Streamlit app on top.

## What it does

`notebook.ipynb` downloads the Kaggle Vegetable Image Dataset, counts and plots the class distribution, builds the image generators, defines and trains a small CNN, evaluates it, plots the accuracy and loss curves, and saves the trained model to `weights/vegetable_cnn.keras`.

`app.py` loads that file and gives you a single-image demo: upload a jpg, png or webp, and it shows the predicted class, the confidence, the full probability table for all 15 classes and a bar chart of the top 5. There is also a button to download the uploaded image back as PNG.

The app reads the input size from the loaded model, resizes the image to it, and divides by 255, the same rescale the notebook trained with. If `weights/vegetable_cnn.keras` is missing it stops with an error telling you to run the notebook first.

## Dataset

[Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) by M Israk Ahmed (`misrakahmed/vegetable-image-dataset`), CC BY-SA 4.0. 21,000 images, 1,400 per class, 224x224 JPG, photographed by the dataset authors at a vegetable farm and market.

15 classes, in the alphabetical order the generators assign them:

`Bean`, `Bitter_Gourd`, `Bottle_Gourd`, `Brinjal`, `Broccoli`, `Cabbage`, `Capsicum`, `Carrot`, `Cauliflower`, `Cucumber`, `Papaya`, `Potato`, `Pumpkin`, `Radish`, `Tomato`

| Split      | Images per class | Images  |
| ---------- | ---------------- | ------- |
| Train      | 1,000            | 15,000  |
| Validation | 200              | 3,000   |
| Test       | 200              | 3,000   |

The dataset is perfectly balanced: every class has the same count in every split, so no class weighting is needed.

The dataset is not committed to this repository. It is about 545 MB of JPGs, which does not belong in git, and `dataset/` is in `.gitignore`. Download it from the Kaggle link above, or let the notebook do it: it calls `kagglehub.dataset_download("misrakahmed/vegetable-image-dataset")`, then copies the `Vegetable Images` folder into `dataset/`. The paths are hardcoded to `dataset/vegetables/{train,test,validation}`, so if your copy lands somewhere else, edit those three lines.

## Model

A plain CNN, no transfer learning, built with `Sequential`:

| Layer            | Output shape          | Params     |
| ---------------- | --------------------- | ---------- |
| Conv2D 32, 3x3    | (None, 222, 222, 32)  | 896        |
| MaxPooling2D 2x2 | (None, 111, 111, 32)  | 0          |
| Conv2D 64, 3x3    | (None, 109, 109, 64)  | 18,496     |
| MaxPooling2D 2x2 | (None, 54, 54, 64)    | 0          |
| Conv2D 128, 3x3   | (None, 52, 52, 128)   | 73,856     |
| MaxPooling2D 2x2 | (None, 26, 26, 128)   | 0          |
| Flatten          | (None, 86,528)        | 0          |
| Dense 512, ReLU  | (None, 512)           | 44,302,848 |
| Dropout 0.5      | (None, 512)           | 0          |
| Dense 15, softmax| (None, 15)            | 7,695      |

Total: 44,403,791 parameters, 169 MB as float32. All of them are trainable. 44.3M of the 44.4M sit in the single dense layer after `Flatten`, which is the obvious thing to fix (see Next steps).

Training setup:

- Input 224x224x3, rescaled by 1/255.
- Augmentation on the training generator only: rotation 20 degrees, width and height shift 0.2, shear 0.2, zoom 0.2, horizontal flip. The validation generator only rescales.
- `adam`, `categorical_crossentropy`, metric `accuracy`, batch size 32.
- 15 epochs with `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`.
- Trained on one GPU (RTX 2070 SUPER), about 60 seconds per epoch, 375 steps per epoch.

## Results

The notebook was executed and the outputs are committed, so these numbers are the ones it printed.

All 15 epochs ran. Early stopping never triggered, but `restore_best_weights` did its job: the best validation loss was epoch 14, not epoch 15, and that is the model that got saved and evaluated.

| Epoch | Train acc | Train loss | Val acc | Val loss |
| ----- | --------- | ---------- | ------- | -------- |
| 1     | 0.4220    | 1.7684     | 0.6467  | 1.0708   |
| 2     | 0.6598    | 1.0144     | 0.8050  | 0.6170   |
| 3     | 0.7423    | 0.7781     | 0.7817  | 0.6981   |
| 4     | 0.7950    | 0.6282     | 0.8167  | 0.5798   |
| 5     | 0.8279    | 0.5436     | 0.8633  | 0.4442   |
| 6     | 0.8447    | 0.4897     | 0.9133  | 0.2856   |
| 7     | 0.8623    | 0.4382     | 0.9267  | 0.2463   |
| 8     | 0.8796    | 0.3965     | 0.8933  | 0.3307   |
| 9     | 0.8888    | 0.3655     | 0.9200  | 0.2922   |
| 10    | 0.8929    | 0.3382     | 0.9450  | 0.1902   |
| 11    | 0.9032    | 0.3154     | 0.9300  | 0.2169   |
| 12    | 0.9032    | 0.3136     | 0.9450  | 0.1749   |
| 13    | 0.9088    | 0.2984     | 0.9250  | 0.2192   |
| 14    | 0.9100    | 0.2882     | 0.9633  | 0.1282   |
| 15    | 0.9219    | 0.2549     | 0.9500  | 0.1617   |

Final `model.evaluate`, after the epoch-14 weights were restored:

```
Training Accuracy: 0.9607
validation Accuracy: 0.9633
Training loss: 0.1301
validation loss: 0.1282
```

Headline number: **96.3% validation accuracy** on 600 images.

### Read these numbers with care

- **This is validation accuracy, not test accuracy.** The 3,000-image test set is counted in the EDA and then never used. No number here has been measured on it.
- **The training accuracy above is not a plain pass over the training images.** It was measured by evaluating `train_data`, which comes from the augmented generator, so every batch was a fresh randomly transformed copy. That is why it reads 0.9607 while the last epoch column reads 0.9219.
- **It is one run, one split, no cross-validation.** Nothing here shows how much the number moves between runs.
- **600 validation images is small.** One image is 0.17%, so the swings between epochs 10 and 14 (0.9450 to 0.9633) are a handful of images and mean little.
- **There is no confusion matrix and no per-class precision, recall or F1.** The notebook stops at overall accuracy, so which vegetables get confused with which is not measured. Given the classes in this dataset (Bitter_Gourd / Bottle_Gourd, Cauliflower / Cabbage, Pumpkin / Papaya) that is the metric worth having.
- **Only part of the data was used.** The generators were given `validation_split=0.2` on folders that were already split, so training ran on 12,000 of the 15,000 training images (the printout says `Found 12000 images`) and validation on 600 of the 3,000 validation images (`Found 600 images`). 3,000 training images and 2,400 validation images were never seen, and the test folder was not touched.

## Project structure

```
vegetable-image-classification/
├── notebook.ipynb      # download, EDA, generators, model, training, evaluation, export
├── app.py              # Streamlit single-image demo
├── packages.txt        # apt packages for Streamlit Community Cloud (libgl1, libglib2.0-0)
├── requirements.txt    # empty at the moment, see How to run
├── .gitignore          # dataset/, weights/, .venv/, __pycache__, *.pyc, .ipynb_checkpoints/
└── README.md
```

Not in the repository, on purpose, both gitignored:

```
dataset/                     # 21,000 images, ~545 MB, from Kaggle
weights/vegetable_cnn.keras  # the trained model, written by the notebook
```

## How to run

Install the dependencies. `requirements.txt` is empty in this repository right now, so `pip install -r requirements.txt` installs nothing. These are the packages the notebook and the app import:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install tensorflow kagglehub pandas numpy matplotlib pillow streamlit
```

Download the dataset and train the model. Open `notebook.ipynb` in Jupyter from the repository root and run all cells. It pulls the dataset through `kagglehub` (you need a Kaggle account), copies it into `dataset/`, trains for up to 15 epochs, and writes `weights/vegetable_cnn.keras` at the end. Nothing after that step works until the file exists.

Then the app:

```bash
streamlit run app.py
```

Run it from the repository root, because `app.py` looks for the model at `weights/vegetable_cnn.keras` relative to its own file.

`packages.txt` lists two apt packages, `libgl1` and `libglib2.0-0`, so the same repository deploys on Streamlit Community Cloud, which installs those before the Python requirements.

## What I learned

- **A generator keeps augmenting after training.** `train_datagen` has the rotations and flips, and `model.evaluate(train_data)` draws from that same generator, so the reported training accuracy is measured on freshly augmented batches rather than the images themselves. Accuracy on augmented data is a legitimate number, but it is not the same quantity as the per-epoch training column, and the 0.9607 vs 0.9219 gap is that difference, not an improvement.
- **`validation_split` on an already split dataset silently throws data away.** The dataset ships with train, validation and test folders. Passing `validation_split=0.2` on top of that left 12,000 training images and 600 validation images in use, and nothing in the output says "you are using 80% of your data" loudly enough to notice. The two printouts, `Found 12000` and `Found 600`, are the only clue.
- **`restore_best_weights` matters even when early stopping does not fire.** Validation loss bottomed out at epoch 14 and rose at epoch 15. Without the callback the saved model would have been the worse one, and the accuracy would have been 95.0% instead of 96.3%.
- **Almost all the parameters are in one layer.** 44.3M of 44.4M are in the dense layer after `Flatten`. The three convolution stacks together are under 100k. That is the wrong place for the capacity, and it is why the model file is 169 MB for a 15-class problem.
- **Class order is a hidden contract.** `flow_from_directory` assigns indices alphabetically, and `app.py` hardcodes the 15 names in that same order. If the folder names or the list ever disagree, the app keeps working and returns confidently wrong labels, with no error. It is written down in a comment in `app.py` for that reason.
- **Preprocessing lives in two places here.** The notebook rescales inside the generator; the app rescales inside `preprocess_image`. They agree today, but nothing enforces it, unlike the shared `service/preprocessing.py` in my spam project.

## Known limitations

- The test split is unused, so the 96.3% is a validation number on 600 images, not a held-out result.
- No confusion matrix or per-class metrics, so the failure mode is unmeasured.
- Single-vegetable photos on clean backgrounds only. It has not been tried on a real kitchen counter photo, on several vegetables in one frame, or in bad light.
- 169 MB of float32 weights, so it is a desktop or server model, not a phone model.

## Next steps

- Evaluate on the 3,000-image test set and commit the confusion matrix and classification report. That is the first missing piece, and it decides whether the 96.3% is real.
- Drop `validation_split` and use the dataset's own train and validation folders, so all 18,000 labelled images are used.
- Replace `Flatten` + `Dense(512)` with `GlobalAveragePooling2D`, which cuts the parameter count by roughly 44M and should cost little accuracy.
- Fine-tune a pretrained backbone (MobileNetV3 or EfficientNetB0) and put it next to this CNN as a baseline comparison, the same way the spam project compares its from-scratch model with the sklearn one.
- Move the resize-and-rescale step into a shared module imported by both the notebook and the app.
- Fill in `requirements.txt` with the packages listed above so the repo installs in one command.
- Add brightness and contrast augmentation, then test on photos taken with a phone rather than the dataset's images.
