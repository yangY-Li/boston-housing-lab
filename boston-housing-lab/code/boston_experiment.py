"""Run the Boston housing regression experiment and save its evidence."""

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf


def scores(actual, predicted):
    residual = np.asarray(predicted, dtype=np.float64) - actual
    square_sum = np.sum(residual ** 2)
    return {
        'mae': float(np.mean(np.abs(residual))),
        'rmse': float(np.sqrt(np.mean(residual ** 2))),
        'r2': float(1 - square_sum / np.sum((actual - np.mean(actual)) ** 2)),
        'bias': float(np.mean(residual)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('boston_results'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    (x_develop, y_develop), (x_test_raw, y_test) = (
        tf.keras.datasets.boston_housing.load_data(test_split=0.2, seed=113)
    )
    assert x_develop.shape == (404, 13) and x_test_raw.shape == (102, 13)
    assert y_develop.shape == (404,) and y_test.shape == (102,)
    assert all(np.isfinite(a).all() for a in (x_develop, y_develop, x_test_raw, y_test))

    # Exclude field B, at index 11 in the source feature order.
    x_develop = np.delete(x_develop, 11, axis=1)
    x_test_raw = np.delete(x_test_raw, 11, axis=1)
    x_train_raw, x_val_raw = x_develop[:-80], x_develop[-80:]
    y_train, y_val = y_develop[:-80], y_develop[-80:]
    center = x_train_raw.mean(axis=0)
    scale = x_train_raw.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    x_train, x_val, x_test = [
        ((data - center) / scale).astype(np.float32)
        for data in (x_train_raw, x_val_raw, x_test_raw)
    ]

    # Build a fixed constant baseline and an ordinary least squares baseline.
    baseline = np.full(y_test.shape, y_train.mean())
    train_linear = np.column_stack((np.ones(len(x_train)), x_train))
    test_linear = np.column_stack((np.ones(len(x_test)), x_test))
    coefficients = np.linalg.lstsq(train_linear, y_train, rcond=None)[0]
    linear = test_linear @ coefficients

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='mse', metrics=['mae'])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_mae', patience=30, restore_best_weights=True,
    )
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=300, batch_size=16, callbacks=[stop], verbose=0,
    ).history
    predictions = model(x_test, training=False).numpy().ravel()
    assert predictions.shape == y_test.shape and np.isfinite(predictions).all()

    groups = {}
    for name, mask in (
        ('below_15', y_test < 15),
        ('15_to_under_30', (y_test >= 15) & (y_test < 30)),
        ('30_and_up', y_test >= 30),
    ):
        groups[name] = {'count': int(mask.sum()), **scores(y_test[mask], predictions[mask])}

    cache = Path(os.environ.get('KERAS_HOME', Path.home() / '.keras')) / 'datasets' / 'boston_housing.npz'
    summary = {
        'python': platform.python_version(), 'tensorflow': tf.__version__,
        'numpy': np.__version__, 'keras': tf.keras.__version__,
        'dataset_sha256': hashlib.sha256(cache.read_bytes()).hexdigest() if cache.is_file() else None,
        'sizes': [len(y_train), len(y_val), len(y_test)],
        'train_mean': float(y_train.mean()), 'train_range': [float(y_train.min()), float(y_train.max())],
        'test_mean': float(y_test.mean()), 'test_range': [float(y_test.min()), float(y_test.max())],
        'counts_at_50': [int(np.count_nonzero(y == 50)) for y in (y_train, y_val, y_test)],
        'params': model.count_params(), 'epochs': len(history['loss']),
        'best_epoch': int(np.argmin(history['val_mae'])) + 1,
        'scores': {name: scores(y_test, p) for name, p in
                   [('mean', baseline), ('linear', linear), ('mlp', predictions)]},
        'groups': groups,
        'worst': [{'row': int(i + 1), 'actual': float(y_test[i]),
                   'prediction': float(predictions[i])}
                  for i in np.argsort(np.abs(predictions - y_test))[-3:][::-1]],
    }
    (args.out / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.out / 'history.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['epoch', 'train_mae', 'val_mae'])
        writer.writerows(zip(range(1, len(history['mae']) + 1), history['mae'], history['val_mae']))
    with (args.out / 'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['test_row', 'actual', 'mean_baseline', 'linear', 'mlp'])
        writer.writerows(zip(range(1, len(y_test) + 1), y_test, baseline, linear, predictions))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
