import os
import random

import numpy as np
import matplotlib.pyplot as plt

import config
from preprocess import load_image, img_preprocess
from augment import random_augment


def finish_plot(name):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.savefig(os.path.join(config.FIGURES_DIR, name + '.png'), bbox_inches='tight')
    plt.show()


def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], config.NUM_BINS)
    print(bins)
    centre = (bins[:-1] + bins[1:])*0.5
    plt.bar(centre, hist, width=0.05)
    plt.title('Steering before balancing')
    plt.show()
    return bins, centre

def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data['steering'], config.NUM_BINS)
    plt.bar(centre, hist, width=0.05)
    plt.plot((np.min(balanced_data['steering']), np.max(balanced_data['steering'])),
             (config.SAMPLES_PER_BIN, config.SAMPLES_PER_BIN))
    plt.title('Steering after balancing')
    plt.show()

def plot_validation_training_distribution(y_train, y_valid):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y_train, bins=config.NUM_BINS, width=0.05, color='blue')
    axes[0].set_title('Training data')
    axes[1].hist(y_valid, bins=config.NUM_BINS, width=0.05, color='red')
    axes[1].set_title('Validation data')
    plt.show()

def show_original_and_preprocessed_sample_image(image_paths):
    image = image_paths[100]
    original_image = load_image(image)
    preprocessed_image = img_preprocess(original_image)
    fig, axes = plt.subplots(1, 2, figsize=(15, 10))
    fig.tight_layout()
    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[1].imshow(preprocessed_image)
    axes[1].set_title("Preprocessed Image")
    plt.show()

def display_augmented_and_original(image_paths, steering_angles):
    random_index = random.randint(0, len(image_paths) - 1)
    image = image_paths[random_index]
    original_steering = steering_angles[random_index]
    original_image = load_image(image)
    augmented_image, augmented_steering = random_augment(image, original_steering)
    fig, axs = plt.subplots(1, 2, figsize=(15, 10))
    fig.tight_layout()
    axs[0].imshow(original_image)
    axs[0].set_title("Original Image " + str(original_steering))
    axs[1].imshow(augmented_image)
    axs[1].set_title("Augmented Image " + str(augmented_steering))
    plt.show()

def print_dataset_summary(data):
    print("\n=== Dataset summary ===")
    print(data.groupby('session').size().to_string())
    print(f"Total frames: {len(data)}")