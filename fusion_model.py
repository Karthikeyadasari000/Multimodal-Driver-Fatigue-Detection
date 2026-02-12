import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Concatenate
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -------------------------------
# Load extracted features
# -------------------------------
facial_features = np.load("facial_features.npy")
physio_features = np.load("physio_features.npy")
labels = np.load("labels.npy")

# -------------------------------
# Prepare data for LSTM
# -------------------------------
# Facial features: [samples, timesteps, features]
facial_features = facial_features.reshape(
    (facial_features.shape[0], 1, facial_features.shape[1])
)

# Physiological features repeated for all samples
physio_features = np.repeat(physio_features, facial_features.shape[0], axis=0)
physio_features = physio_features.reshape(
    (physio_features.shape[0], 1, physio_features.shape[1])
)

# Convert labels to categorical
labels = to_categorical(labels, num_classes=3)

# Train-test split
Xf_train, Xf_test, Xp_train, Xp_test, y_train, y_test = train_test_split(
    facial_features,
    physio_features,
    labels,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Facial LSTM branch
# -------------------------------
facial_input = Input(shape=(1, facial_features.shape[2]))
facial_lstm = LSTM(32)(facial_input)

# -------------------------------
# Physiological LSTM branch
# -------------------------------
physio_input = Input(shape=(1, physio_features.shape[2]))
physio_lstm = LSTM(16)(physio_input)

# -------------------------------
# Fusion & Output
# -------------------------------
fusion = Concatenate()([facial_lstm, physio_lstm])
dense = Dense(32, activation="relu")(fusion)
output = Dense(3, activation="softmax")(dense)

# Build model
model = Model(inputs=[facial_input, physio_input], outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Model summary
model.summary()

# -------------------------------
# Train model
# -------------------------------
model.fit(
    [Xf_train, Xp_train],
    y_train,
    epochs=15,
    batch_size=8,
    validation_split=0.1
)

# -------------------------------
# Evaluate model
# -------------------------------
loss, accuracy = model.evaluate([Xf_test, Xp_test], y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# -------------------------------
# Save trained model
# -------------------------------
model.save("fatigue_fusion_model.h5")

