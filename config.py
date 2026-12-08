import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

SESSIONS = ["track1", "track2"]

NUM_BINS = 25
SAMPLES_PER_BIN = 500
RANDOM_STATE = 77

TEST_SIZE = 0.2

CROP_TOP = 60
CROP_BOTTOM = 135
IMG_HEIGHT = 66
IMG_WIDTH = 200

LEARNING_RATE = 0.001

MODEL_NAME = "model_v5_multi_session"
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
BATCH_SIZE = 100
EPOCHS = 20
STEPS_PER_EPOCH = 100
VALIDATION_STEPS = 100

STEERING_CORRECTION = 0.2

FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")