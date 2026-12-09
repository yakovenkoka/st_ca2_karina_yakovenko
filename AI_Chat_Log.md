# Prompts and responses

## Prompt 1

> how to make a path relative to the project instead of hardcoding one in python?

### Response

Hardcoding a path like `/Users/me/project/data/file.csv` breaks on any other machine. A bare relative path like `"data/file.csv"` also breaks easily, because Python resolves it against the current working directory (the folder you ran the command from), not the folder your script is in.

The fix is to build paths from the location of the script itself, using `__file__`.

#### With pathlib (recommended)

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent   # folder containing this .py file
DATA_DIR = BASE_DIR / "data"

csv_path = DATA_DIR / "file.csv"
with open(csv_path) as f:
    ...
```

- `__file__` is the path of the current script.
- `.resolve()` turns it into an absolute path and follows symlinks.
- `.parent` drops the filename and leaves the folder.
- `/` joins path parts and works on every operating system.

If the script is in a subfolder (for example `project/src/script.py`) and you want the project root, go up more levels:

```python
ROOT = Path(__file__).resolve().parent.parent
# or: Path(__file__).resolve().parents[1]
```

#### With os.path (older style)

```python
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "data", "file.csv")
```

#### Tips

- Define the base path once, in something like `config.py` or `settings.py`, and import it everywhere else. Then a change happens in one place.
- Jupyter notebooks don't have `__file__`. Use `Path.cwd()` there, or set the path explicitly.
- Let an environment variable override the default when the data might be stored elsewhere:

  ```python
  import os
  DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
  ```

- For files shipped inside an installed package, use `importlib.resources` instead of `__file__`:

  ```python
  from importlib.resources import files
  text = files("mypackage").joinpath("data/file.txt").read_text()
  ```

---

## Prompt 2

> the cat in the simlator does not move. How to fix it?

### Response

I couldn't run my check. It would have started a second server and then stopped every `drive.py` process, and that could have killed the one you're running. So here's the fix based on your setup.

**The likely cause:** you have python-socketio 5.19 and python-engineio 4.15 installed. The Udacity simulator uses an old version of the Socket.IO protocol, and engineio 4 refuses it. The simulator opens, but `Connected` is never printed and the car never gets a steering command. Your terminal probably shows a 400 response or a line like `The client is using an unsupported version of the Socket.IO or Engine.IO protocols`.

**The fix:** install the last versions that still accept the old protocol:

```bash
uv add "python-socketio==4.6.1" "python-engineio==3.13.2"
```

Then:

1. Stop the running `drive.py` with Ctrl+C.
2. Run `uv run drive.py` again.
3. In the simulator, go back to the menu and click **Autonomous Mode** again.

---

## Prompt 3

> How to improve my models performance

### Response

Your loss numbers no longer tell you much on their own, because v4 to v6 were measured on different data. What matters now is how fast the car completes each track, compared with the benchmarks of 2:05 on track 1 and 5:00 on track 2. v5 completed both tracks at speed 10, so the goal is to drive the same way at higher speeds. Here's what I'd do, most useful first, changing one thing per run so the sheet shows what each change did:

1. **Fix the underfitting (training).** v5 and v6 were both still improving at epoch 20.
   - v7 is ready: learning rate 0.001, 200 steps per epoch. Train it next.
   - Then add `ModelCheckpoint(save_best_only=True)` and `EarlyStopping(patience=5, restore_best_weights=True)` to `model.fit` in `train.py`, and raise `EPOCHS` to 40. The run stops once validation loss stops improving, and you keep the best epoch rather than the last one.

2. **Better data.** This usually helps the most once training is long enough.
   - Recovery clips where the car fails. Record short clips th and steer back to the centre, at the exact corners where itleaves the road at speed 40. Save them as a new session (`track2_recovery`) and add it to `SESSIONS`.
   - `track2_reverse`: you've recorded 3,540 frames that aren't ONS.
   - `SAMPLES_PER_BIN` 500 → 800: balancing currently throws away two thirds of your frames. Track 2 has many curved sections, and the cap removes useful turning data.

3. **Steadier steering at speed** (`drive.py`, no retraining). Flarts with the steering jumping between frames. Averaging thelast few predictions smooths it out:

   ```python
   recent = []
   ```

I can add steps 1 (`ModelCheckpoint`/`EarlyStopping`) and 3 (steering smoothing) to the code now.

---

## Prompt 4

> How to make the car break before sharp bends

### Response

If the car runs at a fixed speed limit with no braking, the throttle usually looks like this:

```python
throttle = 1.0 - speed/SPEED_LIMIT
```

This keeps the car near `SPEED_LIMIT` all the time, so it goes into sharp bends at full speed. To make it brake before them, make the speed limit depend on the steering angle.

#### 1. Predict the steering angle first

The target speed depends on the steering, so predict it before you calculate the throttle:

```python
speed = float(data['speed'])
steering_angle = float(model.predict(image, verbose=0)[0][0])
```

#### 2. Turn the steering angle into a target speed

A larger `|steering_angle|` means a sharper bend, so the target speed should be lower. Set a floor so the car never crawls or stalls in a corner:

```python
target_speed = max(config.MIN_CORNER_SPEED,
                   SPEED_LIMIT * (1 - config.BRAKE_FACTOR * abs(steering_angle)))
```

With the recommended values below:

- Driving straight (`steering ≈ 0`) gives `target_speed ≈ 40`.
- A sharp bend (`|steering| ≈ 0.5`) gives `target_speed ≈ 20`.
- The speed never drops below `12`, however sharp the bend.

#### 3. Let the throttle go negative so the car brakes

```python
throttle = max(-1.0, 1.0 - speed/target_speed)
```

When the car is faster than the target, `speed/target_speed > 1`, so the throttle becomes negative and the simulator brakes. Clamping at `-1.0` keeps the value in the range the simulator accepts. Because `MIN_CORNER_SPEED` keeps `target_speed` above zero, the division is always safe.

#### 4. Recommended values

In `drive.py`:

```python
SPEED_LIMIT = 40
```

In `config.py`:

```python
BRAKE_FACTOR = 1.0       # how strongly steering reduces speed
MIN_CORNER_SPEED = 12    # slowest the car will go in a bend
```

A limit of 40 is only safe with braking in place. Without it, a low limit of about 10 is needed to stay on the track. Once the car slows for corners by itself, it can drive much faster on the straights.
