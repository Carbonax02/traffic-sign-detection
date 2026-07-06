"""train_cnn.py
Train a CNN on GTSRB dataset (single-file script replacement for notebook).
Usage:
    python train_cnn.py --data-dir ./GTSRB_CNN --epochs 10 --batch-size 64 --img-size 64
"""
import argparse
import logging
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, default='.', help='Path to project root containing GTSRB_CNN')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--output', type=str, default='cnn_model.h5')
    p.add_argument('--mixed-precision', action='store_true', help='Enable mixed precision if available')
    p.add_argument('--xla', action='store_true', help='Enable XLA JIT compilation')
    return p.parse_args()


def build_model(img_size, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax', dtype='float32')
    ])
    return model


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
    root = Path(args.data_dir).resolve()
    # Updated dataset folder name: GTSDB_CNN (was GTSRB_CNN)
    train_dir = root / 'GTSDB_CNN' / 'Train'
    test_dir = root / 'GTSDB_CNN' / 'Test_Organized'

    if args.xla:
        try:
            tf.config.optimizer.set_jit(True)
            logging.info('XLA JIT enabled')
        except Exception as e:
            logging.warning('Could not enable XLA: %s', e)

    if args.mixed_precision:
        try:
            from tensorflow.keras import mixed_precision
            mixed_precision.set_global_policy('mixed_float16')
            logging.info('Mixed precision enabled')
        except Exception as e:
            logging.warning('Mixed precision not enabled: %s', e)

    logging.info('TensorFlow %s, GPUs: %s', tf.__version__, tf.config.list_physical_devices('GPU'))

    IMG_SIZE = args.img_size
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs

    if not train_dir.exists():
        logging.error('Train directory not found: %s', train_dir)
        return
    if not test_dir.exists():
        logging.warning('Test directory not found: %s', test_dir)

    logging.info('Creating datasets using tf.data')
    AUTOTUNE = tf.data.AUTOTUNE

    raw_train = tf.keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels='inferred',
        label_mode='categorical',
        batch_size=BATCH_SIZE,
        image_size=(IMG_SIZE, IMG_SIZE),
        shuffle=True
    )

    raw_val = None
    if test_dir.exists():
        raw_val = tf.keras.utils.image_dataset_from_directory(
            str(test_dir),
            labels='inferred',
            label_mode='categorical',
            batch_size=BATCH_SIZE,
            image_size=(IMG_SIZE, IMG_SIZE),
            shuffle=False
        )

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.1, 0.1)
    ])

    def prepare(ds, training=False):
        ds = ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
        return ds.cache().prefetch(AUTOTUNE)

    train_ds = prepare(raw_train, training=True)
    val_ds = prepare(raw_val, training=False) if raw_val is not None else None

    num_classes = raw_train.element_spec[1].shape[-1]
    logging.info('Found %d classes', num_classes)

    model = build_model(IMG_SIZE, num_classes)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    logging.info('Start training: epochs=%d batch_size=%d', EPOCHS, BATCH_SIZE)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    out_path = Path(args.output)
    model.save(str(out_path))
    logging.info('Model saved to %s', out_path)


if __name__ == '__main__':
    main()
