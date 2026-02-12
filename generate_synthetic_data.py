import numpy as np

# Number of samples
N = 300

# Simulated facial features
# EAR: lower = sleepy, MAR: higher = yawning
ear = np.random.uniform(0.15, 0.35, N)
mar = np.random.uniform(0.2, 0.7, N)
facial_features = np.column_stack((ear, mar))

# Simulated physiological features
mean_hr = np.random.uniform(55, 95, N)
hrv = np.random.uniform(5, 25, N)
physio_features = np.column_stack((mean_hr, hrv))

# Labels based on simple logic
labels = []
for i in range(N):
    if ear[i] < 0.2 and mar[i] > 0.5:
        labels.append(2)   # Highly fatigued
    elif ear[i] < 0.25:
        labels.append(1)   # Slightly fatigued
    else:
        labels.append(0)   # Alert

labels = np.array(labels)

# Save files
np.save("facial_features.npy", facial_features)
np.save("physio_features.npy", physio_features[:1])  # single physio profile
np.save("labels.npy", labels)

print("Synthetic data generated:")
print("Facial samples:", facial_features.shape)
print("Labels:", labels.shape)


