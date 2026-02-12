import numpy as np

# Simulated heart rate data
heart_rate = np.random.normal(75, 8, 300)

mean_hr = np.mean(heart_rate)
hrv = np.std(heart_rate)

physio_features = np.array([[mean_hr, hrv]])
np.save("physio_features.npy", physio_features)

print("Physio features saved:")
print("Mean HR:", mean_hr)
print("HRV:", hrv)

