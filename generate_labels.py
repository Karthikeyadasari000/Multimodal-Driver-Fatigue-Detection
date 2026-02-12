import numpy as np

# Load facial features to know number of samples
facial_features = np.load("facial_features.npy")

# Generate labels:
# 0 = Alert
# 1 = Slightly Fatigued
# 2 = Highly Fatigued
labels = np.random.choice([0, 1, 2], size=len(facial_features))

np.save("labels.npy", labels)

print("Labels generated:", len(labels))

