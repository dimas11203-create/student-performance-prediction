
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================
# KONFIGURASI HALAMAN
# ==============================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# ==============================
# CUSTOM CSS
# ==============================

st.markdown("""
<style>
.stApp {
    background-color: #f8fafc;
    color: #1e293b;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #ffffff !important;
}

.stMetric {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #172554 !important;
}

h1, h2, h3 {
    color: #172554 !important;
}

p, label {
    color: #334155;
}
[data-testid="stSidebar"] .stButton > button {
    background-color: transparent;
    color: white;
    border: none;
    text-align: left;
    border-radius: 10px;
    padding: 12px 15px;
    font-weight: 500;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #1e40af;
    color: white;
    border: none;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #3b82f6) !important;
    color: #ffffff !important;
    border: 1px solid #60a5fa !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.25);
}

/* Navigation button */
[data-testid="stSidebar"] .stButton > button {
    min-height: 48px;
    border-radius: 10px;
    font-size: 14px;
    transition: all 0.2s ease;
}

/* Hover effect */
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateX(3px);
}
</style>
""", unsafe_allow_html=True)

# ==============================
# HEADER
# ==============================

st.markdown("""
<div style="background: linear-gradient(90deg, #172554, #2563eb);
padding: 30px; border-radius: 15px; color: white;">
<h1 style="color:white;">🎓 Student Performance Prediction</h1>
<p style="color:#dbeafe;">
Machine Learning untuk Analisis dan Prediksi Nilai Akhir Siswa
</p>
</div>
""", unsafe_allow_html=True)

st.write("")


# ==============================
# NAVIGASI
# ==============================

with st.sidebar:

    # HEADER SIDEBAR
    st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1e40af, #172554);
            padding: 22px 16px;
            border-radius: 14px;
            margin-bottom: 20px;
        ">
            <div style="font-size: 30px;">🎓</div>
            <h2 style="
                color: white;
                font-size: 21px;
                margin: 8px 0 3px 0;
            ">Student Analytics</h2>
            <p style="
                color: #bfdbfe;
                font-size: 10px;
                letter-spacing: 1.5px;
                margin: 0;
            ">MACHINE LEARNING PROJECT</p>
        </div>
    """, unsafe_allow_html=True)

    # JUDUL MENU
    st.markdown("""
        <p style="
            color: #94a3b8;
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 1.5px;
            margin: 10px 0 12px 5px;
        ">MAIN MENU</p>
    """, unsafe_allow_html=True)

    # DEFAULT MENU
    if "active_menu" not in st.session_state:
        st.session_state.active_menu = "Dashboard"

    # DAFTAR NAVIGASI
    menu_items = {
        "Dashboard": "🏠  Dashboard",
        "Exploratory Data Analysis": "📊  Exploratory Data Analysis",
        "Model Evaluation": "🧠  Model Evaluation",
        "Student Prediction": "🎯  Student Prediction"
    }

    # TOMBOL NAVIGASI
    for page, label in menu_items.items():

        is_active = st.session_state.active_menu == page

        if st.button(
            label,
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if is_active else "secondary"
        ):
            st.session_state.active_menu = page
            st.rerun()

    # FOOTER SIDEBAR
    st.markdown("""
        <div style="
            margin-top: 35px;
            padding-top: 15px;
            border-top: 1px solid #475569;
        ">
            <p style="
                color: #cbd5e1;
                font-size: 11px;
                margin: 0;
            ">STUDENT PERFORMANCE</p>
            <p style="
                color: #94a3b8;
                font-size: 10px;
                margin-top: 5px;
            ">Machine Learning Project • 2026</p>
        </div>
    """, unsafe_allow_html=True)

menu = st.session_state.active_menu

# ==============================
# DATASET
# ==============================

@st.cache_data
def load_data():
    return pd.read_csv("student-mat.csv", sep=";")

df = load_data()

X = df.drop("G3", axis=1)
y = df["G3"]

# ==============================
# TRAINING MODEL
# ==============================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

def create_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

@st.cache_resource
def train_models(X_train, X_test, y_train, y_test):
    model_definitions = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )
    }

    trained_models = {}
    results = []

    for name, estimator in model_definitions.items():
        pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        trained_models[name] = pipeline

        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2 Score": r2_score(y_test, predictions)
        })

    return trained_models, pd.DataFrame(results)

trained_models, results_df = train_models(
    X_train, X_test, y_train, y_test
)

model = trained_models["Random Forest"]


# ==============================
# HALAMAN DASHBOARD
# ==============================

if menu == "Dashboard":

    st.markdown("""
        <div style="margin-bottom: 25px;">
            <h1 style="font-size: 30px; margin-bottom: 5px;">
                Dashboard Overview
            </h1>
            <p style="color: #64748b; font-size: 15px;">
                Ringkasan analisis dan performa akademik siswa
                berdasarkan dataset Student Performance.
            </p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="👨‍🎓 Total Siswa",
            value=f"{len(df):,}",
            help="Jumlah seluruh siswa dalam dataset."
        )

    with col2:
        st.metric(
            label="📊 Total Fitur",
            value=df.shape[1],
            help="Jumlah seluruh kolom dalam dataset."
        )

    with col3:
        st.metric(
            label="🎯 Rata-rata Nilai Akhir",
            value=f"{df['G3'].mean():.2f} / 20",
            help="Rata-rata nilai akhir seluruh siswa."
        )

    st.divider()

    st.subheader("Preview Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Informasi Nilai Akhir")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Nilai Tertinggi", int(df["G3"].max()))

    with col2:
        st.metric("Nilai Terendah", int(df["G3"].min()))
    
    
    st.divider()

    st.subheader("Distribusi Nilai Akhir Siswa")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        data=df,
        x="G3",
        bins=15,
        kde=True,
        color="#2563eb",
        ax=ax
    )

    ax.set_xlabel("Nilai Akhir (G3)")
    ax.set_ylabel("Jumlah Siswa")
    ax.set_title("Sebaran Nilai Akhir Siswa")

    st.pyplot(fig)
    plt.close(fig)
    
    
    st.divider()

    st.subheader("📌 Academic Insights")

    average_grade = df["G3"].mean()
    pass_students = (df["G3"] >= 10).sum()
    fail_students = (df["G3"] < 10).sum()
    pass_percentage = (pass_students / len(df)) * 100

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Siswa dengan Nilai ≥ 10",
            f"{pass_students} siswa",
            f"{pass_percentage:.1f}% dari total siswa"
        )

    with col2:
        st.metric(
            "Siswa dengan Nilai < 10",
            f"{fail_students} siswa",
            f"{100 - pass_percentage:.1f}% dari total siswa"
        )

    st.info(
        f"Rata-rata nilai akhir siswa adalah {average_grade:.2f} "
        f"dari 20. Terdapat {pass_percentage:.1f}% siswa "
        "yang memperoleh nilai minimal 10."
    )

# ==============================
# HALAMAN EDA
# ==============================

elif menu == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")
    st.write("Analisis karakteristik dan hubungan antar variabel.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribusi Nilai Akhir")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=df, x="G3", bins=15, kde=True, ax=ax)
        ax.set_xlabel("Nilai Akhir (G3)")
        ax.set_ylabel("Jumlah Siswa")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Hubungan G2 dan G3")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=df, x="G2", y="G3", ax=ax)
        ax.set_xlabel("Nilai Periode Kedua")
        ax.set_ylabel("Nilai Akhir")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Korelasi Antar Fitur")

    numeric_df = df.select_dtypes(include="number")

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

# ==============================
# HALAMAN EVALUASI MODEL
# ==============================


elif menu == "Model Evaluation":

    st.markdown("""
        <div style="margin-bottom: 25px;">
            <h1 style="font-size: 30px; margin-bottom: 5px;">
                Model Evaluation
            </h1>
            <p style="color: #64748b; font-size: 15px;">
                Evaluasi dan perbandingan performa algoritma
                Machine Learning dalam memprediksi nilai akhir siswa.
            </p>
        </div>
    """, unsafe_allow_html=True)

    
    st.write(
        "Perbandingan performa Linear Regression "
        "dan Random Forest."
    )

    best_model = results_df.loc[results_df["MAE"].idxmin()]

    st.success(
        f"Model terbaik berdasarkan MAE adalah "
        f"{best_model['Model']} dengan nilai MAE "
        f"{best_model['MAE']:.3f}."
    )

    
    st.dataframe(
        results_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Performance Metrics")

    best_mae = results_df["MAE"].min()
    best_rmse = results_df["RMSE"].min()
    best_r2 = results_df["R2 Score"].max()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Best MAE", f"{best_mae:.3f}")

    with col2:
        st.metric("Best RMSE", f"{best_rmse:.3f}")

    with col3:
        st.metric("Best R² Score", f"{best_r2:.3f}")

   
    st.divider()

    st.subheader("Model Performance Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Perbandingan MAE")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(
            data=results_df,
            x="Model",
            y="MAE",
            ax=ax
        )
        ax.set_ylabel("Mean Absolute Error")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Perbandingan RMSE")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(
            data=results_df,
            x="Model",
            y="RMSE",
            ax=ax
        )
        ax.set_ylabel("Root Mean Squared Error")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Perbandingan R² Score")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(
        data=results_df,
        x="Model",
        y="R2 Score",
        ax=ax
    )
    ax.set_ylabel("R² Score")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "MAE dan RMSE yang lebih rendah menunjukkan "
        "kesalahan prediksi lebih kecil. R2 Score "
        "yang lebih tinggi menunjukkan performa model lebih baik."
    )

# ==============================
# HALAMAN PREDIKSI
# ==============================


elif menu == "Student Prediction":

    st.markdown("""
        <div style="margin-bottom: 25px;">
            <h1 style="font-size: 30px; margin-bottom: 5px;">
                Student Prediction
            </h1>
            <p style="color: #64748b; font-size: 15px;">
                Prediksi nilai akhir siswa menggunakan algoritma
                Random Forest berdasarkan informasi akademik
                dan karakteristik siswa.
            </p>
        </div>
    """, unsafe_allow_html=True)    

    with st.form("prediction_form"):
        st.subheader("📚 Informasi Akademik")

        col1, col2 = st.columns(2)

        with col1:
            school = st.selectbox("Sekolah", ["GP", "MS"])
            sex = st.selectbox("Jenis Kelamin", ["M", "F"])
            age = st.number_input("Usia", 15, 22, 17)
            studytime = st.selectbox("Waktu Belajar", [1, 2, 3, 4])
            failures = st.number_input(
                "Jumlah Kegagalan Kelas", 0, 4, 0
            )
            absences = st.number_input(
                "Jumlah Ketidakhadiran", 0, 100, 0
            )
            G1 = st.slider("Nilai Periode Pertama (G1)", 0, 20, 10)

        st.divider()
        st.subheader("👤 Informasi Siswa")
        
        with col2:
            G2 = st.slider("Nilai Periode Kedua (G2)", 0, 20, 10)
            schoolsup = st.selectbox("Dukungan Sekolah", ["yes", "no"])
            famsup = st.selectbox("Dukungan Keluarga", ["yes", "no"])
            internet = st.selectbox("Akses Internet", ["yes", "no"])
            higher = st.selectbox("Ingin Kuliah", ["yes", "no"])
            romantic = st.selectbox("Hubungan Romantis", ["yes", "no"])

        
        submit = st.form_submit_button(
            "🔮 Prediksi Nilai Akhir Siswa",
            use_container_width=True,
            type="primary"
        )

    if submit:

        input_data = X.iloc[[0]].copy()

        input_data["school"] = school
        input_data["sex"] = sex
        input_data["age"] = age
        input_data["studytime"] = studytime
        input_data["failures"] = failures
        input_data["absences"] = absences
        input_data["G1"] = G1
        input_data["G2"] = G2
        input_data["schoolsup"] = schoolsup
        input_data["famsup"] = famsup
        input_data["internet"] = internet
        input_data["higher"] = higher
        input_data["romantic"] = romantic

        prediction = model.predict(input_data)[0]
        prediction = max(0, min(20, prediction))
        
        
        if prediction >= 15:
            interpretation = "Sangat Baik"
            description = "Prediksi menunjukkan performa akademik siswa sangat baik."

        elif prediction >= 10:
            interpretation = "Cukup Baik"
            description = "Prediksi menunjukkan performa akademik siswa cukup baik."

        else:
            interpretation = "Perlu Perhatian"
            description = "Siswa disarankan meningkatkan waktu belajar dan memperbaiki hasil akademik."
            
        st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #172554, #2563eb);
                padding: 25px;
                border-radius: 15px;
                color: white;
                text-align: center;
                margin-top: 20px;
            ">
                <p style="font-size: 15px; margin-bottom: 8px; color: white;">
                    HASIL PREDIKSI NILAI AKHIR
                </p>
                <h1 style="font-size: 48px; margin: 0; color: white;">
                    {prediction:.2f}
                    <span style="font-size: 20px;">/ 20</span>
                </h1>
                <p style="font-size: 13px; margin-top: 8px; color: #dbeafe;">
                    Random Forest Regression
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Interpretasi Hasil")

        st.info(
            f"Kategori: {interpretation}\n\n{description}"
        )

        st.caption(
            "Prediksi menggunakan model Random Forest. "
            "Nilai G1 dan G2 merupakan nilai dari dua periode sebelumnya."
        )
