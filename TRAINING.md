# Retraining on PlantVillage (38 classes)

1. Dataset: Kaggle "New Plant Diseases Dataset (Augmented)" (user: vipoooool). It has `train/` and `valid/` with 38 class folders.
2. Run in Google Colab (free GPU): Runtime -> Change runtime type -> T4 GPU.
3. Colab cells:
   ```python
   !pip install -q kaggle scikit-learn matplotlib
   from google.colab import files; files.upload()          # upload kaggle.json
   !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   !kaggle datasets download -d vipoooool/new-plant-diseases-dataset
   !unzip -q new-plant-diseases-dataset.zip -d /content/data
   !find /content/data -maxdepth 4 -type d -name train      # note the exact path
   ```
4. Upload `train_model.py` to Colab, then test first (about 5 min):
   ```python
   !python train_model.py --data_dir "<path>/train" --val_dir "<path>/valid" --quick
   ```
5. Real run (about 1.5-3 hours on a T4):
   ```python
   !python train_model.py --data_dir "<path>/train" --val_dir "<path>/valid"
   ```
6. Download `model_output/plant_disease_model.h5` and `model_output/class_indices.json`
   and put both next to `app.py` (replace the old ones). Also keep `classification_report.txt`,
   `confusion_matrix.png`, `training_curves.png` for your project report.
7. Locally run `pip install -r requirements.txt` (TensorFlow must be 2.16 or newer, same family as Colab).
