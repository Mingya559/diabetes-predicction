import tkinter as tk
from tkinter import messagebox
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load model and scaler
model = load_model("C:\Python\ml_code\diabetes\diabetes_model.h5")
scaler = joblib.load("C:\Python\ml_code\diabetes\scaler.pkl")

# Prediction function
def predict_diabetes():
    try:
        # Read and validate inputs
        glucose = float(entry_glucose.get())
        blood_pressure = float(entry_bp.get())
        bmi = float(entry_bmi.get())
        age = int(entry_age.get())

        # Validate numeric ranges
        if glucose <= 0 or bmi <= 0 or age <= 0:
            raise ValueError("Glucose, BMI, and Age must be greater than 0")

        # Create full 8-feature input (zeros for others)
        X_full = np.zeros((1, 8))
        X_full[0, 1] = glucose
        X_full[0, 2] = blood_pressure
        X_full[0, 5] = bmi
        X_full[0, 7] = age

        # Scale input
        X_scaled = scaler.transform(X_full)

        # Predict
        prediction = model.predict(X_scaled)[0][0]

        # Display result
        if prediction >= 0.5:
            result.set("⚠️ You are likely to have diabetes.")
        else:
            result.set("✅ You are not likely to have diabetes.")

    except ValueError as ve:
        messagebox.showerror("Invalid Input", str(ve))
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")

# GUI setup
app = tk.Tk()
app.title("AI Diabetes Risk Assessment")
app.geometry("400x400")
app.resizable(False, False)

tk.Label(app, text="Enter the following information:", font=("Arial", 14)).pack(pady=10)

# Input fields
frame = tk.Frame(app)
frame.pack(pady=10)

tk.Label(frame, text="Glucose:").grid(row=0, column=0, sticky="e")
entry_glucose = tk.Entry(frame)
entry_glucose.grid(row=0, column=1, padx=10, pady=5)

tk.Label(frame, text="Blood Pressure:").grid(row=1, column=0, sticky="e")
entry_bp = tk.Entry(frame)
entry_bp.grid(row=1, column=1, padx=10, pady=5)

tk.Label(frame, text="BMI:").grid(row=2, column=0, sticky="e")
entry_bmi = tk.Entry(frame)
entry_bmi.grid(row=2, column=1, padx=10, pady=5)

tk.Label(frame, text="Age:").grid(row=3, column=0, sticky="e")
entry_age = tk.Entry(frame)
entry_age.grid(row=3, column=1, padx=10, pady=5)

# Predict button
tk.Button(app, text="Predict", font=("Arial", 12), bg="#4CAF50", fg="white", command=predict_diabetes).pack(pady=20)

# Result display
result = tk.StringVar()
tk.Label(app, textvariable=result, font=("Arial", 12), fg="blue").pack()

# Instructions
tk.Label(app, text="\n* All values must be numeric.\n* Age must be an integer.", font=("Arial", 10), fg="gray").pack(pady=10)

app.mainloop()
