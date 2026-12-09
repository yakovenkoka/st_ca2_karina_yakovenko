import socketio
import eventlet
from flask import Flask
from keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import os

import config
from preprocess import img_preprocess

sio = socketio.Server()
app = Flask(__name__)
SPEED_LIMIT = 40

@sio.on('telemetry')
def telemetry(sid, data):
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.array([image])
    speed = float(data['speed'])
    steering_angle = float(model.predict(image, verbose=0)[0][0])
    target_speed = max(config.MIN_CORNER_SPEED, SPEED_LIMIT * (1 - config.BRAKE_FACTOR * abs(steering_angle)))
    throttle = max(-1.0, 1.0 - speed/target_speed)
    send_control(steering_angle, throttle)

@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)

def send_control(steering_angle, throttle):
    sio.emit('steer', data={'steering_angle':steering_angle.__str__(), 'throttle': throttle.__str__()})

if __name__ == '__main__':
    model = load_model(os.path.join(config.MODELS_DIR, config.MODEL_NAME + '.keras'))
    app = socketio.WSGIApp(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)