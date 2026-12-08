import os

import config
from data import load_data, balance_data, split_data
from preprocess import apply_preprocessing
from model import nvidia_model
import explore


def main():
    session = config.SESSION
    data = load_data(session)

    print(data.head())
    print(f"Loaded {len(data)} frames from {session}")
    bins, centre = explore.bin_and_plot_data(data)

    balanced_data = balance_data(data, bins)
    explore.plot_balanced_data(balanced_data, centre)

    X_train, X_valid, y_train, y_valid, image_paths = split_data(balanced_data, session)
    print(f"First training image: {X_train[0]} (exists: {os.path.exists(X_train[0])}), steering {y_train[0]:.3f}")
    explore.plot_validation_training_distribution(y_train, y_valid)

    X_train_pre, X_valid_pre = apply_preprocessing(X_train, X_valid)
    print(f"Pre-processed training images {X_train_pre.shape}, validation images {X_valid_pre.shape}")
    explore.show_original_and_preprocessed_sample_image(image_paths)

    model = nvidia_model()
    model.summary()
    print(f"Predictions for 10 validation images: {model.predict(X_valid_pre[:10], verbose=0).shape}")

if __name__ == "__main__":
    main()