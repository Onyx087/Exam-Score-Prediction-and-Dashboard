import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ==================== Configuration ====================
st.set_page_config(
    page_title="Dashboard Prediksi Skor Ujian",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# ==================== Load Data ====================
@st.cache_data
def load_data():
    df = pd.read_csv("Exam_Score_Prediction.csv")
    return df

# ==================== Data Preprocessing ====================
@st.cache_data
def preprocess_data(df):
    df_cleaned = df.drop(columns=['student_id'])
    
    # Ordinal Encoding
    ordinal_mapping = {
        'sleep_quality': {'poor': 0, 'average': 1, 'good': 2},
        'facility_rating': {'low': 0, 'medium': 1, 'high': 2},
        'exam_difficulty': {'easy': 0, 'moderate': 1, 'hard': 2}
    }
    
    for col, mapping in ordinal_mapping.items():
        df_cleaned[col] = df_cleaned[col].map(mapping)
    
    # One-Hot Encoding
    df_preprocessed = pd.get_dummies(df_cleaned, 
                                     columns=['gender', 'course', 'internet_access', 'study_method'], 
                                     drop_first=True)
    
    if df_preprocessed.isnull().values.any():
        df_preprocessed = df_preprocessed.dropna()
    
    return df_preprocessed, df_cleaned

# ==================== Train Models ====================
@st.cache_resource
def train_models(X_train_scaled, X_test_scaled, y_train, y_test):
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    y_pred_lr = lr_model.predict(X_test_scaled)
    
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    y_pred_rf = rf_model.predict(X_test_scaled)
    
    return lr_model, rf_model, y_pred_lr, y_pred_rf

# ==================== Evaluation Metrics ====================
def get_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# ==================== Main App ====================
def main():
    # Header
    st.title("📊 Dashboard Prediksi Skor Ujian")
    st.markdown("**Analisis dan Visualisasi Data Skor Ujian dengan Machine Learning**")
    st.divider()
    
    # Load and preprocess data
    df = load_data()
    df_preprocessed, df_cleaned = preprocess_data(df)
    
    # Prepare data for modeling
    X = df_preprocessed.drop(columns=['exam_score'])
    y = df_preprocessed['exam_score']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    num_cols = ['age', 'study_hours', 'class_attendance', 'sleep_hours']
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])
    
    # Train models
    lr_model, rf_model, y_pred_lr, y_pred_rf = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Sidebar Navigation
    st.sidebar.title("🔍 Menu")
    page = st.sidebar.radio(
        "Pilih Halaman:",
        ["📈 Dashboard Utama", "📊 EDA & Visualisasi", "🤖 Model Performance", "🔮 Prediksi Manual"]
    )
    
    # ==================== PAGE 1: Dashboard Utama ====================
    if page == "📈 Dashboard Utama":
        st.subheader("Ringkasan Data dan Statistik")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📚 Total Data", f"{len(df):,}")
        with col2:
            st.metric("🎯 Rata-rata Skor", f"{df['exam_score'].mean():.2f}")
        with col3:
            st.metric("⬆️ Skor Tertinggi", f"{df['exam_score'].max():.2f}")
        with col4:
            st.metric("⬇️ Skor Terendah", f"{df['exam_score'].min():.2f}")
        
        st.divider()
        
        # Statistik Deskriptif
        st.subheader("📋 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
        
        st.divider()
        
        # Data Sample
        st.subheader("📄 Sampel Data")
        st.dataframe(df.head(10), use_container_width=True)
    
    # ==================== PAGE 2: EDA & Visualisasi ====================
    elif page == "📊 EDA & Visualisasi":
        st.subheader("Exploratory Data Analysis")
        
        # Distribusi Skor Ujian
        st.markdown("### 📈 Distribusi Skor Ujian")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.histplot(df['exam_score'], kde=True, color='steelblue', ax=ax, edgecolor='black')
        ax.set_title('Distribusi Skor Ujian', fontsize=14, fontweight='bold')
        ax.set_xlabel('Skor Ujian')
        ax.set_ylabel('Frekuensi')
        st.pyplot(fig)
        
        st.divider()
        
        # Distribusi Fitur Numerik
        st.markdown("### 🔢 Distribusi Fitur Numerik")
        num_features = ['age', 'study_hours', 'class_attendance', 'sleep_hours']
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        for i, col in enumerate(num_features):
            sns.histplot(df[col], kde=True, color='skyblue', ax=axes[i], edgecolor='black')
            axes[i].set_title(f'Distribusi {col.replace("_", " ").title()}', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.divider()
        
        # Korelasi Heatmap
        st.markdown("### 🔥 Heatmap Korelasi Variabel Numerik")
        numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['student_id'])
        fig, ax = plt.subplots(figsize=(10, 8))
        corr_matrix = numeric_df.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', 
                    linewidths=0.5, ax=ax, cbar_kws={'label': 'Korelasi'})
        ax.set_title('Korelasi Antar Variabel Numerik', fontsize=14, fontweight='bold')
        st.pyplot(fig)
        
        st.divider()
        
        # Pengaruh Variabel Kategorikal
        st.markdown("### 🎭 Pengaruh Variabel Kategorikal terhadap Skor Ujian")
        cat_features = ['gender', 'internet_access', 'sleep_quality', 'study_method', 'facility_rating', 'exam_difficulty']
        
        selected_cat = st.selectbox("Pilih Variabel Kategorikal:", cat_features)
        fig, ax = plt.subplots(figsize=(12, 6))
        order = df[selected_cat].value_counts().index
        sns.boxplot(data=df, x=selected_cat, y='exam_score', palette='Set2', ax=ax)
        ax.set_title(f'Pengaruh {selected_cat.replace("_", " ").title()} terhadap Skor Ujian', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel(selected_cat.replace("_", " ").title())
        ax.set_ylabel('Skor Ujian')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        st.divider()
        
        # Scatter Plot: Variabel Numerik vs Skor
        st.markdown("### 📍 Hubungan Variabel Numerik vs Skor Ujian")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        sns.scatterplot(data=df, x='study_hours', y='exam_score', alpha=0.5, ax=axes[0], color='steelblue')
        axes[0].set_title('Jam Belajar vs Skor Ujian', fontweight='bold')
        
        sns.scatterplot(data=df, x='class_attendance', y='exam_score', alpha=0.5, ax=axes[1], color='orange')
        axes[1].set_title('Kehadiran Kelas vs Skor Ujian', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # ==================== PAGE 3: Model Performance ====================
    elif page == "🤖 Model Performance":
        st.subheader("Performa Model Machine Learning")
        
        # Model Metrics Comparison
        st.markdown("### 📊 Perbandingan Metrik Model")
        
        mae_lr, rmse_lr, r2_lr = get_metrics(y_test, y_pred_lr)
        mae_rf, rmse_rf, r2_rf = get_metrics(y_test, y_pred_rf)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Linear Regression")
            st.metric("MAE (Mean Absolute Error)", f"{mae_lr:.2f}")
            st.metric("RMSE (Root Mean Squared Error)", f"{rmse_lr:.2f}")
            st.metric("R² Score", f"{r2_lr:.4f}")
        
        with col2:
            st.markdown("#### Random Forest")
            st.metric("MAE (Mean Absolute Error)", f"{mae_rf:.2f}")
            st.metric("RMSE (Root Mean Squared Error)", f"{rmse_rf:.2f}")
            st.metric("R² Score", f"{r2_rf:.4f}")
        
        st.divider()
        
        # Actual vs Predicted Comparison
        st.markdown("### 📈 Actual vs Predicted (Random Forest)")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Scatter
        axes[0].scatter(y_test, y_pred_rf, alpha=0.5, color='steelblue')
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Garis Ideal')
        axes[0].set_xlabel('Nilai Asli')
        axes[0].set_ylabel('Nilai Prediksi')
        axes[0].set_title('Perbandingan Nilai Asli vs Prediksi', fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Plot 2: Residual Distribution
        residual = y_test - y_pred_rf
        axes[1].hist(residual, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1].axvline(0, color='red', linestyle='--', lw=2, label='Error = 0')
        axes[1].set_xlabel('Selisih (Asli - Prediksi)')
        axes[1].set_ylabel('Frekuensi')
        axes[1].set_title('Distribusi Error/Residual', fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.divider()
        
        # Feature Importance
        st.markdown("### ⭐ 10 Faktor Utama yang Menentukan Skor Ujian")
        importances = rf_model.feature_importances_
        feature_names = X.columns
        feature_importance_df = pd.DataFrame({
            'Fitur': feature_names, 
            'Tingkat Kepentingan': importances
        }).sort_values(by='Tingkat Kepentingan', ascending=False).head(10)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.barplot(data=feature_importance_df, x='Tingkat Kepentingan', y='Fitur', 
                   palette='viridis', ax=ax)
        ax.set_title('10 Faktor Utama yang Menentukan Skor Ujian', fontsize=14, fontweight='bold')
        ax.set_xlabel('Tingkat Kepentingan')
        st.pyplot(fig)
        
        st.divider()
        
        # Coefficient Analysis (Linear Regression)
        st.markdown("### 📉 Analisis Koefisien (Linear Regression)")
        coeff_df = pd.DataFrame({
            'Fitur': X.columns, 
            'Coefficient': lr_model.coef_
        }).sort_values(by='Coefficient', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**✅ Dampak Positif Tertinggi (Meningkatkan Nilai):**")
            st.dataframe(coeff_df.head(5), use_container_width=True)
        
        with col2:
            st.markdown("**❌ Dampak Negatif Tertinggi (Menurunkan Nilai):**")
            st.dataframe(coeff_df.tail(5), use_container_width=True)
    
    # ==================== PAGE 4: Prediksi Manual ====================
    elif page == "🔮 Prediksi Manual":
        st.subheader("Sistem Prediksi Skor Ujian")
        st.markdown("Masukkan data siswa untuk memprediksi skor ujiannya")
        
        st.divider()
        
        # Input Form
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Usia", min_value=15, max_value=30, value=20)
            study_hours = st.slider("Jam Belajar per Minggu", min_value=0.0, max_value=20.0, value=5.0, step=0.5)
            class_attendance = st.slider("Kehadiran Kelas (%)", min_value=0, max_value=100, value=80)
            sleep_hours = st.slider("Jam Tidur per Hari", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
        
        with col2:
            gender = st.selectbox("Jenis Kelamin", df['gender'].unique())
            course = st.selectbox("Program Studi", df['course'].unique())
            internet_access = st.selectbox("Akses Internet", df['internet_access'].unique())
            study_method = st.selectbox("Metode Belajar", df['study_method'].unique())
        
        col3, col4 = st.columns(2)
        
        with col3:
            sleep_quality = st.selectbox("Kualitas Tidur", ['poor', 'average', 'good'])
            facility_rating = st.selectbox("Rating Fasilitas", ['low', 'medium', 'high'])
        
        with col4:
            exam_difficulty = st.selectbox("Tingkat Kesulitan Ujian", ['easy', 'moderate', 'hard'])
        
        st.divider()
        
        if st.button("🔮 Prediksi Skor Ujian", key="predict_btn", use_container_width=True):
            # Create input dataframe
            input_data = pd.DataFrame({
                'age': [age],
                'study_hours': [study_hours],
                'class_attendance': [class_attendance],
                'sleep_hours': [sleep_hours],
                'gender': [gender],
                'course': [course],
                'internet_access': [internet_access],
                'sleep_quality': [sleep_quality],
                'study_method': [study_method],
                'facility_rating': [facility_rating],
                'exam_difficulty': [exam_difficulty]
            })
            
            # Encode ordinal variables
            ordinal_mapping = {
                'sleep_quality': {'poor': 0, 'average': 1, 'good': 2},
                'facility_rating': {'low': 0, 'medium': 1, 'high': 2},
                'exam_difficulty': {'easy': 0, 'moderate': 1, 'hard': 2}
            }
            
            for col, mapping in ordinal_mapping.items():
                input_data[col] = input_data[col].map(mapping)
            
            # One-hot encode categorical variables
            input_processed = pd.get_dummies(input_data, 
                                            columns=['gender', 'course', 'internet_access', 'study_method'],
                                            drop_first=True)
            
            # Ensure all columns match training data
            for col in X.columns:
                if col not in input_processed.columns:
                    input_processed[col] = 0
            
            input_processed = input_processed[X.columns]
            
            # Scale numerical features
            input_scaled = input_processed.copy()
            input_scaled[num_cols] = scaler.transform(input_processed[num_cols])
            
            # Make predictions
            pred_lr = lr_model.predict(input_scaled)[0]
            pred_rf = rf_model.predict(input_scaled)[0]
            
            # Display Results
            st.success("✅ Prediksi Berhasil!")
            st.divider()
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                st.metric("📌 Linear Regression", f"{pred_lr:.2f}")
            
            with result_col2:
                st.metric("🌳 Random Forest", f"{pred_rf:.2f}")
            
            st.divider()
            
            # Interpretation
            st.markdown("### 📝 Interpretasi Hasil")
            avg_score = df['exam_score'].mean()
            
            if pred_rf >= avg_score + 10:
                interpretation = "🎉 **Sangat Baik** - Skor prediksi jauh di atas rata-rata!"
            elif pred_rf >= avg_score:
                interpretation = "👍 **Baik** - Skor prediksi di atas rata-rata"
            elif pred_rf >= avg_score - 10:
                interpretation = "⚠️ **Sedang** - Skor prediksi di sekitar rata-rata"
            else:
                interpretation = "💪 **Perlu Ditingkatkan** - Skor prediksi masih di bawah rata-rata"
            
            st.markdown(f"{interpretation}")
            st.markdown(f"*Rata-rata skor dalam dataset: {avg_score:.2f}*")
            
            # Recommendation
            st.markdown("### 💡 Rekomendasi")
            recommendations = []
            
            if study_hours < 5:
                recommendations.append("📚 Tingkatkan jam belajar untuk hasil yang lebih baik")
            if class_attendance < 80:
                recommendations.append("📍 Tingkatkan kehadiran kelas")
            if sleep_hours < 7:
                recommendations.append("😴 Pastikan istirahat yang cukup (7-8 jam per hari)")
            if sleep_quality == 'poor' or sleep_quality == 'average':
                recommendations.append("💤 Improve kualitas tidur anda")
            if facility_rating == 'low':
                recommendations.append("🏫 Coba tingkatkan penggunaan fasilitas yang tersedia")
            
            if recommendations:
                for rec in recommendations:
                    st.info(rec)
            else:
                st.success("✨ Semua faktor sudah baik! Pertahankan performa anda!")

if __name__ == "__main__":
    main()
