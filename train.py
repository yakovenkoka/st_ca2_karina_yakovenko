import os

import matplotlib.pyplot as plt

import config
from augment import batch_generator
from explore import finish_plot

def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    history = model.fit(batch_generator(X_train, y_train, config.BATCH_SIZE, 1),
                    steps_per_epoch=config.STEPS_PER_EPOCH,
                    epochs=config.EPOCHS,
                    validation_data=batch_generator(X_valid, y_valid, config.BATCH_SIZE, 0),
                    validation_steps=config.VALIDATION_STEPS,
                    verbose=1, shuffle=1)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    model.save(os.path.join(config.MODELS_DIR, config.MODEL_NAME + '.keras'))
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    finish_plot('loss_' + config.MODEL_NAME)