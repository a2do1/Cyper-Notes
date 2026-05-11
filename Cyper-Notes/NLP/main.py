import tkinter as tk
from tkinter import ttk
import numpy as np

from utils import load_data, clean_text


def train_test_split(X, y, test_size=0.2, random_state=42):
    """Simple train/test split without sklearn."""
    rng = np.random.default_rng(seed=random_state)
    n = len(y)
    indices = rng.permutation(n)
    split = int(n * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], X[test_idx], np.array(y)[train_idx], np.array(y)[test_idx]

import naive_bayes
import logistic_regression
import knn
import decision_tree
import svm

# =========================
# Load Data
# =========================
X, y, tfidf, df = load_data()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Train Models
# =========================
models = {
    "Naive Bayes": naive_bayes.train(X_train, y_train),
    "Logistic Regression": logistic_regression.train(X_train, y_train),
    "KNN": knn.train(X_train, y_train),
    "Decision Tree": decision_tree.train(X_train, y_train),
    "SVM": svm.train(X_train, y_train)
}

print("\nAll models trained successfully!\n")

# =========================
# Evaluate Models
# =========================
print("Model Evaluation:\n")

naive_bayes.evaluate(models["Naive Bayes"], X_test, y_test)
logistic_regression.evaluate(models["Logistic Regression"], X_test, y_test)
knn.evaluate(models["KNN"], X_test, y_test)
decision_tree.evaluate(models["Decision Tree"], X_test, y_test)
svm.evaluate(models["SVM"], X_test, y_test)

print("\n=================================\n")

# =========================
# GUI Functions
# =========================

def process():
    msg = entry.get("1.0", tk.END).strip()

    if msg == "":
        for var in result_vars.values():
            var.set("Enter a message!")
        return

    # Clean the message
    cleaned = clean_text(msg)

    # Convert to vector
    vector = tfidf.transform([cleaned]).toarray()

    # Predict with each model and update its result box
    for model_name, model in models.items():
        result = model.predict(vector)
        pred = result[0] if hasattr(result, '__len__') else result
        label = "Spam ❌" if int(pred) == 1 else "Not Spam ✅"
        result_vars[model_name].set(label)


def random_message():
    row = df.sample(1).iloc[0]
    entry.delete("1.0", tk.END)
    entry.insert(tk.END, row['text'])
    # Clear results
    for var in result_vars.values():
        var.set("")


# =========================
# GUI Design
# =========================
root = tk.Tk()
root.title("Spam Detection App")
root.geometry("500x580")
root.resizable(False, False)

# --- Input Section ---
tk.Label(root, text="Enter Message", font=("Arial", 12, "bold")).pack(pady=(10, 2))

entry = tk.Text(root, height=4, width=55, font=("Arial", 10))
entry.pack(padx=10)

# --- Buttons ---
btn_frame = tk.Frame(root)
btn_frame.pack(pady=8)

tk.Button(btn_frame, text="Process", command=process,
          bg="#4CAF50", fg="white", font=("Arial", 11, "bold"),
          width=12).grid(row=0, column=0, padx=8)

tk.Button(btn_frame, text="Random Message", command=random_message,
          font=("Arial", 11), width=14).grid(row=0, column=1, padx=8)

# --- Results Section ---
tk.Label(root, text="Results", font=("Arial", 12, "bold")).pack(pady=(5, 2))

result_vars = {}
model_names = list(models.keys())

results_frame = tk.Frame(root, bd=1, relief=tk.SUNKEN, padx=10, pady=8)
results_frame.pack(fill=tk.X, padx=15, pady=4)

for i, name in enumerate(model_names):
    row_frame = tk.Frame(results_frame)
    row_frame.pack(fill=tk.X, pady=3)

    tk.Label(row_frame, text=f"Algorithm {i+1} - {name}:",
             font=("Arial", 10, "bold"), width=28, anchor="w").pack(side=tk.LEFT)

    var = tk.StringVar(value="")
    result_vars[name] = var

    result_box = tk.Entry(row_frame, textvariable=var, state="readonly",
                          font=("Arial", 10), width=18,
                          readonlybackground="#f0f0f0",
                          justify="center")
    result_box.pack(side=tk.LEFT, padx=(4, 0))

root.mainloop()
