#Training
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import joblib

DATASET_PATH = 'dataset'
IMG_SIZE     = (128, 128)
BATCH_SIZE   = 32
EPOCHS       = 20
SEED         = 42

trainGen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

trainData = trainGen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    seed=SEED,
    shuffle=True
)

valData = trainGen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=SEED,
    shuffle=False
)

NUM_CLASSES = len(trainData.class_indices)
CLASS_NAMES = list(trainData.class_indices.keys())

print(f"Classes found: {NUM_CLASSES}")
print(f"Train images : {trainData.samples}")
print(f"Val images   : {valData.samples}")

def buildCnn(numClasses):
    inpt = keras.Input(shape=(128, 128, 3))
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(inpt)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(numClasses, activation='softmax')(x)
    return keras.Model(inpt, out)

cnnMdl = buildCnn(NUM_CLASSES)
cnnMdl.summary()

cnnMdl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5,
        restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        'best_plant_cnn.keras',
        monitor='val_accuracy',
        save_best_only=True, verbose=1
    )
]

print("\nStarting training...\n")
hist = cnnMdl.fit(
    trainData,
    validation_data=valData,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

joblib.dump(CLASS_NAMES, 'class_names.pkl')

trainAcc  = hist.history['accuracy']
valAcc    = hist.history['val_accuracy']
trainLoss = hist.history['loss']
valLoss   = hist.history['val_loss']
epochNums = range(1, len(trainAcc) + 1)i

fig = plt.figure(figsize=(15, 5))
fig.suptitle("CNN Training — Ayurvedic Plant Classifier",
             fontsize=13, fontweight='bold', color='#1b5e20')
gs = gridspec.GridSpec(1, 3, figure=fig)

ax1 = fig.add_subplot(gs[0])
ax1.plot(epochNums, [a*100 for a in trainAcc], marker='o', markersize=4,
         color='#2e7d32', linewidth=2, label='Train Accuracy')
ax1.plot(epochNums, [a*100 for a in valAcc], marker='s', markersize=4,
         color='#81c784', linewidth=2, linestyle='--', label='Val Accuracy')
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy per Epoch", fontweight='bold')
ax1.legend()
ax1.set_ylim(0, 105)
ax1.grid(True, alpha=0.3)
ax1.set_facecolor('#f9fbe7')

ax2 = fig.add_subplot(gs[1])
ax2.plot(epochNums, trainLoss, marker='o', markersize=4,
         color='#2e7d32', linewidth=2, label='Train Loss')
ax2.plot(epochNums, valLoss, marker='s', markersize=4,
         color='#81c784', linewidth=2, linestyle='--', label='Val Loss')
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.set_title("Loss per Epoch", fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_facecolor('#f9fbe7')

ax3 = fig.add_subplot(gs[2])
lrHist = hist.history.get('lr', [0.001]*len(epochNums))
ax3.plot(epochNums, lrHist, marker='o', markersize=4,
         color='#ff7043', linewidth=2)
ax3.set_xlabel("Epoch")
ax3.set_ylabel("Learning Rate")
ax3.set_title("Learning Rate Schedule", fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.set_facecolor('#f9fbe7')
ax3.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

plt.tight_layout()
plt.savefig('training_plot.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nBest Val Accuracy : {max(valAcc)*100:.2f}%")
print(f"Best Val Loss     : {min(valLoss):.4f}")
print("Model saved to best_plant_cnn.keras")
