from pathlib import Path
import json
import tensorflow as tf
import matplotlib.pyplot as plt

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 35
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "dataset" / "train"
TEST_DIR = ROOT / "dataset" / "test"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


def make_dataset(directory, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=42,
    )


def build_model():
    inputs = tf.keras.Input(shape=(48, 48, 1))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

    for filters, dropout in [(32, 0.20), (64, 0.25), (128, 0.30)]:
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(dropout)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if not TRAIN_DIR.exists() or not TEST_DIR.exists():
        raise FileNotFoundError(
            "Dataset folders not found. See README.md for the required "
            "dataset/train and dataset/test directory structure."
        )

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_ds = make_dataset(TRAIN_DIR, shuffle=True)
    test_ds = make_dataset(TEST_DIR, shuffle=False)

    # Improve input throughput while keeping memory use reasonable.
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    model = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "emotion_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    best_model = tf.keras.models.load_model(MODEL_DIR / "emotion_model.keras")
    loss, accuracy = best_model.evaluate(test_ds, verbose=0)
    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "class_names": CLASSES,
    }
    (OUTPUT_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "test_metrics.txt").write_text(
        f"Test loss: {loss:.4f}\nTest accuracy: {accuracy:.4%}\n",
        encoding="utf-8",
    )

    plt.figure()
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss.png")
    plt.close()

    print(f"Training complete. Test accuracy: {accuracy:.2%}")
    print(f"Model saved to: {MODEL_DIR / 'emotion_model.keras'}")


if __name__ == "__main__":
    main()
