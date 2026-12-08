import cv2
import numpy as np
import matplotlib.image as mpimg

import config


def load_image(path):
    return mpimg.imread(path)


def img_preprocess(img):
    img = img[config.CROP_TOP:config.CROP_BOTTOM, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT))
    img = img/255
    return img


def preprocess_file(path):
    return img_preprocess(load_image(path))


def apply_preprocessing(X_train, X_valid):
    X_train = np.array(list(map(preprocess_file, X_train)))
    X_valid = np.array(list(map(preprocess_file, X_valid)))
    return X_train, X_valid