
import os
import numpy as np

folder = r"C:\NIH dataset\preprocessed\train"

files = [f for f in os.listdir(folder) if f.endswith(".npy")]

image = np.load(os.path.join(folder, files[0]))

print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum value:", image.min())
print("Maximum value:", image.max())
print("Total preprocessed images:", len(files))
