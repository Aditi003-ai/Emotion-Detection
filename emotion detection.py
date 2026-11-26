import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator 

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)



train_dir = "fer2013_extracted/train"
test_dir = "fer2013_extracted/test"

# Check dataset folders
if not os.path.exists(train_dir):
    raise FileNotFoundError(f"Training folder not found: {train_dir}")

if not os.path.exists(test_dir):
    raise FileNotFoundError(f"Test folder not found: {test_dir}")

# Get emotion classes in alphabetical order
classes = sorted([
    name for name in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, name))
])

print("Emotion Classes:", classes)


if not os.path.exists("model.h5"):
    raise FileNotFoundError("model.h5 not found. Train your model first.")

model = load_model("model.h5")

print("\nModel loaded successfully!")



test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    color_mode="grayscale",
    batch_size=64,
    class_mode="categorical",
    classes=classes,
    shuffle=False
)

print("\nTest Class Mapping:")
print(test_generator.class_indices)


loss, accuracy = model.evaluate(test_generator)

print("\n========== MODEL EVALUATION ==========")

print("Test Accuracy: {:.2f}%".format(accuracy * 100))

print("Test Loss: {:.4f}".format(loss))



predictions = model.predict(test_generator)

y_pred = np.argmax(predictions, axis=1)

y_true = test_generator.classes


print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)



cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

plt.title("Emotion Recognition Confusion Matrix")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()

print("\nConfusion matrix saved successfully!")


with open("evaluation_results.txt", "w") as file:

    file.write("EMOTION RECOGNITION MODEL RESULTS\n")

    file.write("---------------------------------\n")

    file.write(
        "Test Accuracy: {:.2f}%\n".format(accuracy * 100)
    )

    file.write(
        "Test Loss: {:.4f}\n\n".format(loss)
    )

    file.write("CLASSIFICATION REPORT\n")

    file.write(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

print("Evaluation results saved successfully!")
