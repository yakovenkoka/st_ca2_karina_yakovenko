import os

import matplotlib.pyplot as plt

import config
from explore import finish_plot

def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    history = model.fit(X_train, y_train, epochs=100, validation_data=(X_valid, y_valid), batch_size = 100, verbose=1, shuffle=1)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    model.save(os.path.join(config.MODELS_DIR, config.MODEL_NAME + '.keras'))
    model.save('basic_nvidia_model.keras')
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    finish_plot('loss_' + config.MODEL_NAME)