#Pre-Processingi
import os
import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray

SZ = (128, 128)

def openAndFix(p):
    img = Image.open(p).convert("RGB")
    img = img.resize(SZ)
    return np.array(img)

def hogStuff(arr):
    g = rgb2gray(arr)
    f, _ = hog(g, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), visualize=True)
    return f

def colorHist(arr):
    h = np.histogram(arr.reshape(-1, 3), bins=32, range=(0, 256))[0]
    return h / (h.sum() + 1e-7)

def makeFeats(arr):
    return np.concatenate([hogStuff(arr), colorHist(arr)])
