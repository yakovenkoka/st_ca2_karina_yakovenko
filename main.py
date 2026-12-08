import os

import config
from data import load_sessions, balance_data, split_data
from model import nvidia_model
from train import train_and_test_model
from augment import random_augment
import explore


def main():
    data = load_sessions(config.SESSIONS)
    print(data.head())

    print(f"Loaded {len(data)} frames")
    explore.print_dataset_summary(data)
    bins, centre = explore.bin_and_plot_data(data)

    balanced_data = balance_data(data, bins)
    explore.plot_balanced_data(balanced_data, centre)

    X_train, X_valid, y_train, y_valid, image_paths = split_data(balanced_data)
    print(f"First training image: {X_train[0]} (exists: {os.path.exists(X_train[0])}), steering {y_train[0]:.3f}")
    explore.plot_validation_training_distribution(y_train, y_valid)
    explore.show_original_and_preprocessed_sample_image(image_paths)

    augmented_image, augmented_steering = random_augment(X_train[0], y_train[0])
    print(f"Augmented image {augmented_image.shape}, steering {y_train[0]:.3f} -> {augmented_steering:.3f}")
    explore.display_augmented_and_original(X_train, y_train)

    model = nvidia_model()
    model.summary()
    train_and_test_model(model, X_train, y_train, X_valid, y_valid)


if __name__ == "__main__":
    main()