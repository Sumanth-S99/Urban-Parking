import joblib

label_encoders = joblib.load("label_encoders.pkl")

for col, le in label_encoders.items():
    print(f"\nColumn: {col}")
    print("Label ↔ Encoded Number Mapping:")
    for label, encoded in zip(le.classes_, range(len(le.classes_))):
        print(f"  {label} → {encoded}")
