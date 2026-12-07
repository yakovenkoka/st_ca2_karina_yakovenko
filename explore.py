import numpy as np
import matplotlib.pyplot as plt

import config


def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], config.NUM_BINS)
    print(bins)
    centre = (bins[:-1] + bins[1:])*0.5
    plt.bar(centre, hist, width=0.05)
    plt.show()
    return bins, centre

def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data['steering'], config.NUM_BINS)
    plt.bar(centre, hist, width=0.05)
    plt.plot((np.min(balanced_data['steering']), np.max(balanced_data['steering'])),
             (config.SAMPLES_PER_BIN, config.SAMPLES_PER_BIN))
    plt.show()