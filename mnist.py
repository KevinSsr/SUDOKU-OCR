# mnist
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

def train_and_save_model(model_path="mnist_mlp_keras.h5", epochs=10, batch_size=128):
    # Cargar dataset MNIST
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalización
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # One-hot encoding
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    # Modelo MLP
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(256, activation='relu'),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    model.fit(x_train, y_train_cat,
              validation_split=0.1,
              epochs=epochs,
              batch_size=batch_size,
              callbacks=[es])

    # Evaluación y métricas
    test_loss, test_acc = model.evaluate(x_test, y_test_cat)
    print(f"Test accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(x_test), axis=1)
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

    # Guardar el modelo
    model.save(model_path)
    print(f"Modelo guardado en {model_path}")

if __name__ == "__main__":
    train_and_save_model()
