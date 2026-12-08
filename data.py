import os
import ntpath

import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

import config


def path_leaf(path):
    _, tail = ntpath.split(path)
    return tail


def load_data(session_dir):
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(session_dir, 'driving_log.csv'), names=columns)
    pd.set_option('display.width', None)
    data['center'] = data['center'].apply(path_leaf)
    data['left'] = data['left'].apply(path_leaf)
    data['right'] = data['right'].apply(path_leaf)
    data['img_dir'] = os.path.join(session_dir, 'IMG')
    return data

def load_sessions(session_names):
    frames = []
    for name in session_names:
        session = load_data(os.path.join(config.DATA_DIR, name))
        session['session'] = name
        print(f"{name}: {len(session)} frames")
        frames.append(session)

    return pd.concat(frames, ignore_index=True)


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

def load_steering_img(data):
    image_path = []
    steerings = []
    correction = config.STEERING_CORRECTION

    for i in range(len(data)):
        indexed_data = data.iloc[i]
        center, left, right = indexed_data['center'], indexed_data['left'], indexed_data['right']
        datadir = indexed_data['img_dir']

        steering = float(indexed_data['steering'])

        image_path.append(os.path.join(datadir, center.strip()))
        steerings.append(steering)

        image_path.append(os.path.join(datadir, left.strip()))
        steerings.append(steering + correction)

        image_path.append(os.path.join(datadir, right.strip()))
        steerings.append(steering - correction)

    image_paths = np.asarray(image_path)
    steerings = np.asarray(steerings)

    return image_paths, steerings


def split_data(data):
    image_paths, steerings = load_steering_img(data)
    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths, steerings,
        test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    print(f"Training samples {len(X_train)}, Validation samples {len(X_valid)}")
    return X_train, X_valid, y_train, y_valid, image_paths