import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


# ============================================================
# 1️⃣ Setup Streamlit UI
# ============================================================
st.set_page_config(page_title="SVM Stroke Prediction", layout="wide")
st.title("🧠 Support Vector Machine (SVM) Stroke Prediction")
st.write("""
Aplikasi ini melakukan klasifikasi **kemungkinan seseorang mengalami stroke** menggunakan **SVM (Support Vector Machine)** 
dengan tiga jenis kernel: Linear, Polynomial, dan RBF.
""")

st.markdown("""
### ℹ️ Tentang Dataset
Dataset ini digunakan untuk memprediksi kemungkinan seseorang mengalami stroke berdasarkan faktor medis dan demografis.

- **stroke = 1** 🩸 → pasien **pernah mengalami stroke**  
- **stroke = 0** 💚 → pasien **tidak mengalami stroke**
""")

# ============================================================
# 2️⃣ Baca dataset kategorikal
# ============================================================
df = pd.read_csv("stroke_data_categorical.csv")
st.subheader("📂 Dataset yang Digunakan")
st.dataframe(df.head())

# Encode semua kolom kategorikal ke numerik
encoder = LabelEncoder()
df_encoded = df.apply(encoder.fit_transform)

# ============================================================
# 3️⃣ Split data
# ============================================================
X = df_encoded.drop(columns=["stroke"])
y = df_encoded["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# 3.1️⃣ Tampilkan X_test dan y_test
# ============================================================
st.subheader("🔹 Contoh Data Uji (X_test dan y_test)")
col1, col2 = st.columns(2)
with col1:
    st.write("#### 🧩 X_test (Fitur)")
    st.dataframe(X_test.head())
with col2:
    st.write("#### 🎯 y_test (Label Target)")
    st.dataframe(y_test.head())

# ============================================================
# 4️⃣ Definisikan kernel dan model
# ============================================================
kernels = {
    "Linear": SVC(kernel="linear", probability=True, random_state=42),
    "Polynomial": SVC(kernel="poly", degree=3, probability=True, random_state=42),
    "RBF": SVC(kernel="rbf", gamma="scale", probability=True, random_state=42)
}

# ============================================================
# 5️⃣ Evaluasi tiap kernel
# ============================================================
results = []

st.header("📊 Evaluasi Model SVM Berdasarkan Kernel")

for name, model in kernels.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Kernel": name,
        "Akurasi": acc,
        "Presisi": prec,
        "Recall": rec,
        "F1-Score": f1
    })

    # --- tampilkan confusion matrix untuk masing-masing kernel ---
    st.subheader(f"📈 Confusion Matrix - Kernel {name}")

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0 (Tidak Stroke)", "Actual 1 (Stroke)"],
        columns=["Pred 0", "Pred 1"]
    )

    # 🔽 Ukuran heatmap kecil agar rapi
    fig, ax = plt.subplots(figsize=(2.2, 1.6))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt='d',
        cmap="Blues",
        cbar=False,
        ax=ax,
        annot_kws={"size": 8}
    )
    ax.set_title(f"Confusion Matrix ({name})", fontsize=9, pad=6)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    plt.xticks(fontsize=7)
    plt.yticks(fontsize=7)
    st.pyplot(fig, use_container_width=False)

# ============================================================
# 6️⃣ Perbandingan hasil evaluasi
# ============================================================
st.subheader("📋 Perbandingan Performa Kernel")
results_df = pd.DataFrame(results)
results_df["Akurasi"] = (results_df["Akurasi"] * 100).round(2)
results_df["Presisi"] = (results_df["Presisi"] * 100).round(2)
results_df["Recall"] = (results_df["Recall"] * 100).round(2)
results_df["F1-Score"] = (results_df["F1-Score"] * 100).round(2)
st.dataframe(results_df)

# ============================================================
# 7️⃣ Visualisasi Perbandingan Kernel SVM
# ============================================================
st.subheader("📊 Visualisasi Perbandingan Kernel SVM")

fig, ax = plt.subplots(figsize=(2.5, 1.8))
sns.barplot(
    data=results_df,
    x="Kernel",
    y="Akurasi",
    palette="viridis",
    ax=ax
)
ax.set_title("Perbandingan Akurasi Berdasarkan Kernel", fontsize=9, pad=6)
ax.set_ylabel("Akurasi (%)", fontsize=8)
ax.set_xlabel("Jenis Kernel", fontsize=8)
ax.tick_params(axis='x', labelsize=7)
ax.tick_params(axis='y', labelsize=7)
st.pyplot(fig, use_container_width=False)

# ============================================================
# 8️⃣ Input Manual Prediksi untuk Semua Kernel
# ============================================================
st.header("🧾 Input untuk Prediksi Stroke")
st.caption("Pilih nilai setiap atribut, lalu sistem akan menghitung prediksi untuk **semua kernel (Linear, Polynomial, dan RBF)**.")

input_data = {}
cols = st.columns(3)
for i, f in enumerate(df.columns[:-1]):  # exclude 'stroke'
    vals = sorted(df[f].unique())
    with cols[i % 3]:
        input_data[f] = st.selectbox(f"{f}", vals)

# Encode input sesuai label encoder
input_encoded = {f: encoder.fit(df[f]).transform([input_data[f]])[0] for f in df.columns[:-1]}
input_df = pd.DataFrame([input_encoded])

# ============================================================
# 9️⃣ Prediksi dari 3 Kernel Sekaligus
# ============================================================
if st.button("🔮 Prediksi Stroke"):
    st.subheader("📊 Hasil Prediksi Menggunakan Berbagai Kernel")

    for name, model in kernels.items():
        model.fit(X_train, y_train)
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0]
        
        if pred == 1:
            label = f"🩸 Prediksi ({name}): Pasien kemungkinan **mengalami STROKE**"
        else:
            label = f"💚 Prediksi ({name}): Pasien **TIDAK mengalami stroke**"
        
        st.write(label)
        st.progress(float(prob[1]))  # progress bar sesuai probabilitas stroke
        st.caption(f"Probabilitas Tidak Stroke: {prob[0]:.4f} | Probabilitas Stroke: {prob[1]:.4f}")
        st.divider()
