import os
import ntpath

import pandas as pd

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