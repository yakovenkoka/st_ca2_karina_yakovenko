import os
import ntpath

import numpy as np
import pandas as pd
from sklearn.utils import shuffle

import config


def path_leaf(path):
    _, tail = ntpath.split(path)
    return tail


def load_data(session):
    datadir = os.path.join(config.DATA_DIR, session)

    columns = ['center', 'left', 'right', 'steering',
               'throttle', 'reverse', 'speed']

    data = pd.read_csv(
        os.path.join(datadir, 'driving_log.csv'),
        names=columns
    )

    pd.set_option('display.width', None)

    data['center'] = data['center'].apply(path_leaf)
    data['left'] = data['left'].apply(path_leaf)
    data['right'] = data['right'].apply(path_leaf)

    return data


def compute_bins(data):
    hist, bins = np.histogram(data['steering'], config.NUM_BINS)
    centre = (bins[:-1] + bins[1:]) * 0.5
    return hist, bins, centre


def balance_data(data, bins):
    remove_list = []

    for i in range(config.NUM_BINS):
        list_ = []

        for j in range(len(data['steering'])):
            if bins[i] <= data['steering'][j] <= bins[i+1]:
                list_.append(j)

        list_ = shuffle(list_, random_state=config.RANDOM_STATE)
        list_ = list_[config.SAMPLES_PER_BIN:]
        remove_list.extend(list_)

    print("Remove: ", len(remove_list))
    data = data.drop(data.index[remove_list])
    print("Remaining: ", len(data))

    return data