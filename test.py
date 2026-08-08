import pandas as pd
import joblib
import numpy as np

model = joblib.load('model.pkl')
label_encoder = joblib.load('label_encoder.pkl')
gender_encoder = joblib.load('gender_encoder.pkl')
meta = joblib.load('feature_meta.pkl')

FEATURE_ORDER = meta['feature_order']

feature_map = {
    'glukosa_puasa_num': 200.0,
    'glukosa_sewaktu_num': 190.0,
    'hba1c_num': 7.5,
    'bmi_auto': 35.16,
    'usia_tahun': 50.0,
    'gender_encoded': int(gender_encoder.transform(['Laki-laki'])[0]),
    'sistolik': 180.0,
    'diastolik': 90.0,
}

X = pd.DataFrame([[feature_map[col] for col in FEATURE_ORDER]], columns=FEATURE_ORDER)

print("X:")
print(X)
print("\nDecision path prediction:")
print("pred:", model.predict(X)[0])
print("label:", label_encoder.inverse_transform([model.predict(X)[0]])[0])
print("proba:", dict(zip(label_encoder.classes_, model.predict_proba(X)[0])))

tree = model.named_steps['dt']
print("\nTree depth:", tree.get_depth())
print("Tree leaves:", tree.get_n_leaves())