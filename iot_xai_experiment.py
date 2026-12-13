import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ---------------------------------------------------------
# 1. تولید داده‌ی مصنوعی دما و فشار
# ---------------------------------------------------------
def generate_iot_data(n_samples=1000, random_state=42):
    """
    ساخت داده‌ی مصنوعی برای دو حسگر:
    Temperature و Pressure

    برچسب:
    0 = عادی
    1 = ناهنجاری/حمله‌ی شبیه‌سازی‌شده
    """
    rng = np.random.default_rng(random_state)

    temperature = rng.normal(loc=25, scale=2, size=n_samples)
    pressure = rng.normal(loc=105, scale=5, size=n_samples)

    # قانون تعریف‌شده برای شبیه‌سازی حمله
    labels = ((pressure > 112) | (temperature > 28)).astype(int)

    X = pd.DataFrame({
        "Temperature": temperature,
        "Pressure": pressure
    })

    y = pd.Series(labels, name="Label")

    return X, y


print("1. Generating synthetic IIoT data...")
X, y = generate_iot_data(n_samples=1000, random_state=42)

print("\nClass counts in the full dataset:")
print(y.value_counts().sort_index().rename(index={
    0: "Normal (0)",
    1: "Attack (1)"
}))


# ---------------------------------------------------------
# 2. تقسیم داده‌ها
# stratify=y نسبت کلاس‌ها را در هر دو بخش حفظ می‌کند
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain labels:", np.unique(y_train, return_counts=True))
print("Test labels:", np.unique(y_test, return_counts=True))


# ---------------------------------------------------------
# 3. آموزش مدل
# ---------------------------------------------------------
print("\n2. Training Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ---------------------------------------------------------
# 4. ارزیابی مدل
# ---------------------------------------------------------
print("\n3. Evaluating the model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print("\nConfusion Matrix (rows=true, columns=predicted; labels 0, 1):")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal (0)", "Attack (1)"],
    zero_division=0
))


# ---------------------------------------------------------
# 5. ساخت و ذخیره‌ی نمودار ماتریس اغتشاش
# ---------------------------------------------------------
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Normal (0)", "Attack (1)"], rotation=20)
plt.yticks(tick_marks, ["Normal (0)", "Attack (1)"])
plt.xlabel("Predicted label")
plt.ylabel("True label")

threshold = cm.max() / 2 if cm.max() > 0 else 0
for row in range(cm.shape[0]):
    for col in range(cm.shape[1]):
        plt.text(
            col, row, str(cm[row, col]),
            ha="center",
            va="center",
            color="white" if cm[row, col] > threshold else "black"
        )

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()
print("\nSaved: confusion_matrix.png")


# ---------------------------------------------------------
# 6. محاسبه‌ی SHAP و ذخیره‌ی نمودار اهمیت کلی
# ---------------------------------------------------------
print("\n4. Generating SHAP explanations...")

# برای محدود کردن زمان محاسبه، از حداکثر 200 نمونه‌ی آزمون استفاده می‌کنیم
X_explain = X_test.iloc[:min(200, len(X_test))]

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_explain)

# کلاس 1 یعنی حمله
attack_class_index = list(model.classes_).index(1)

# نمودار bar اهمیت کلی ویژگی‌ها برای کلاس حمله
shap.plots.bar(
    shap_values[:, :, attack_class_index],
    show=False
)
plt.tight_layout()
plt.savefig("shap_global_importance.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: shap_global_importance.png")


# ---------------------------------------------------------
# 7. توضیح محلی برای یک نمونه‌ی واقعی حمله
# ---------------------------------------------------------
attack_positions = np.flatnonzero(y_test.to_numpy() == 1)

if len(attack_positions) == 0:
    print(
        "\nNo attack sample found in the test set. "
        "Check the printed class counts above."
    )
else:
    i = int(attack_positions[0])
    sample = X_test.iloc[[i]]
    actual_label = int(y_test.iloc[i])
    predicted_label = int(model.predict(sample)[0])

    print("\nAttack sample selected for local explanation:")
    print(sample.to_string(index=False))
    print("Actual label:", actual_label)
    print("Predicted label:", predicted_label)

    sample_shap = explainer(sample)

    shap.plots.waterfall(
        sample_shap[0, :, attack_class_index],
        show=False
    )
    plt.tight_layout()
    plt.savefig("shap_local_attack.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: shap_local_attack.png")


# ---------------------------------------------------------
# 8. نمایش محل ذخیره‌ی خروجی‌ها
# ---------------------------------------------------------
print("\nExperiment completed.")
print("Output folder:", os.getcwd())
print(
    "Expected output files: "
    "confusion_matrix.png, "
    "shap_global_importance.png, "
    "shap_local_attack.png"
)
