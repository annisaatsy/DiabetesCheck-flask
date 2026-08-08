from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, 'model.pkl'))
label_encoder = joblib.load(os.path.join(BASE_DIR, 'label_encoder.pkl'))
gender_encoder = joblib.load(os.path.join(BASE_DIR, 'gender_encoder.pkl'))
meta = joblib.load(os.path.join(BASE_DIR, 'feature_meta.pkl'))

FEATURE_ORDER = meta.get('feature_order', [
    'glukosa_puasa_num', 'glukosa_sewaktu_num', 'hba1c_num',
    'bmi_auto', 'usia_tahun', 'gender_encoded', 'sistolik', 'diastolik'
])

def get_bmi_category(bmi):
    if bmi < 18.5:
        return 'Underweight', 'warning'
    elif bmi < 25.0:
        return 'Normal', 'normal'
    elif bmi < 30.0:
        return 'Overweight', 'warning'
    elif bmi < 35.0:
        return 'Obesitas I', 'danger'
    else:
        return 'Obesitas II', 'danger'

def clinical_diabetes_flag(glukosa_puasa, glukosa_sewaktu, hba1c):
    return glukosa_puasa >= 126 or glukosa_sewaktu >= 200 or hba1c >= 6.5

def clinical_label(glukosa_puasa, glukosa_sewaktu, hba1c):
    if clinical_diabetes_flag(glukosa_puasa, glukosa_sewaktu, hba1c):
        return 'Diabetes', 'danger', 'Berbasis kriteria klinis: Diabetes'
    return 'Non-Diabetes', 'success', 'Berbasis kriteria klinis: Tidak langsung mengarah ke Diabetes'

@app.route('/')
def home():
    return render_template('beranda.html')

@app.route('/prediksi')
def prediksi():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        nama_pasien = request.form.get('nama_pasien', '-').strip() or '-'
        glukosa_puasa = float(request.form.get('glukosa_puasa', 0))
        glukosa_sewaktu = float(request.form.get('glukosa_sewaktu', 0))
        hba1c = float(request.form.get('hba1c', 0))
        berat_badan = float(request.form.get('berat_badan', 0))
        tinggi_badan_cm = float(request.form.get('tinggi_badan', 0))
        usia_tahun = float(request.form.get('usia', 0))
        sistolik = float(request.form.get('sistolik', 0))
        diastolik = float(request.form.get('diastolik', 0))
        gender_text = request.form.get('gender', 'Perempuan')

        tinggi_m = tinggi_badan_cm / 100.0
        bmi_auto = berat_badan / (tinggi_m ** 2) if tinggi_m > 0 else 0.0
        bmi_label, bmi_color = get_bmi_category(bmi_auto)

        gender_encoded = int(gender_encoder.transform([gender_text])[0])

        feature_map = {
            'glukosa_puasa_num': glukosa_puasa,
            'glukosa_sewaktu_num': glukosa_sewaktu,
            'hba1c_num': hba1c,
            'bmi_auto': bmi_auto,
            'usia_tahun': usia_tahun,
            'gender_encoded': gender_encoded,
            'sistolik': sistolik,
            'diastolik': diastolik,
        }

        X = pd.DataFrame([[feature_map[col] for col in FEATURE_ORDER]], columns=FEATURE_ORDER)

        model_pred_encoded = model.predict(X)[0]
        model_pred_label = label_encoder.inverse_transform([model_pred_encoded])[0]
        model_proba = model.predict_proba(X)[0]
        model_confidence = round(float(np.max(model_proba)) * 100, 2)
        model_proba_dict = {label_encoder.classes_[i]: round(float(p) * 100, 2) for i, p in enumerate(model_proba)}

        clinical_pred_label, clinical_color, clinical_text = clinical_label(glukosa_puasa, glukosa_sewaktu, hba1c)
        display_label = clinical_pred_label
        result_color = clinical_color
        risk_level = 'Tinggi' if display_label == 'Diabetes' else 'Rendah'

        if display_label == 'Diabetes' and model_pred_label != 'Diabetes':
            model_note = 'Model memprediksi Non-Diabetes, tetapi kriteria klinis sudah mengarah ke Diabetes.'
        elif display_label == 'Non-Diabetes' and model_pred_label == 'Diabetes':
            model_note = 'Model memprediksi Diabetes, tetapi kriteria klinis belum mengarah ke Diabetes.'
        else:
            model_note = 'Hasil model dan kriteria klinis sejalan.'

        input_summary = {
            'Nama Pasien': nama_pasien,
            'Glukosa Puasa': f'{glukosa_puasa:.1f} mg/dL',
            'Glukosa Sewaktu': f'{glukosa_sewaktu:.1f} mg/dL',
            'HbA1c': f'{hba1c:.2f} %',
            'Berat Badan': f'{berat_badan:.1f} kg',
            'Tinggi Badan': f'{tinggi_badan_cm:.1f} cm',
            'BMI': f'{bmi_auto:.2f}',
            'Usia': f'{int(usia_tahun)} tahun',
            'Sistolik': f'{int(sistolik)} mmHg',
            'Diastolik': f'{int(diastolik)} mmHg',
            'Jenis Kelamin': gender_text,
        }

        return render_template(
            'result.html',
            nama_pasien=nama_pasien,
            prediction=display_label,
            confidence=model_confidence,
            proba_dict=model_proba_dict,
            risk_level=risk_level,
            result_color=result_color,
            input_summary=input_summary,
            bmi_value=f'{bmi_auto:.2f}',
            bmi_label=bmi_label,
            bmi_color=bmi_color,
            clinical_text=clinical_text,
            model_note=model_note,
            model_name=meta.get('best_model_name', 'Decision Tree')
        )
    except Exception as e:
        return render_template('result.html', error=str(e), model_name=meta.get('best_model_name', 'Decision Tree'))

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True, use_reloader=False)