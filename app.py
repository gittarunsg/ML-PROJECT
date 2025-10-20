import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import plotly.graph_objects as go
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🧠",
    layout="wide",
)

# --- Data Loading ---
@st.cache_data
def load_data(filepath):
    """Loads and cleans the student performance data."""
    try:
        df = pd.read_csv(filepath)
        if 'Student_ID' in df.columns:
            df = df.drop(columns=['Student_ID'])
        df.dropna(subset=['Pass_Fail'], inplace=True)
        return df
    except FileNotFoundError:
        st.error(f"Error: The file '{filepath}' was not found. Please make sure it's in the same folder.")
        return None

# --- Clustering Function ---
@st.cache_data
def get_student_profiles(_df):
    """Performs K-Means clustering to identify student profiles."""
    df = _df.copy()
    # 'Parental_Education_Level' has been removed from the features
    features = [
        'Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores',
        'Internet_Access_at_Home', 'Extracurricular_Activities'
    ]
    numerical_features = df[features].select_dtypes(include=np.number).columns
    categorical_features = df[features].select_dtypes(include=['object']).columns

    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[('num', numerical_transformer, numerical_features), ('cat', categorical_transformer, categorical_features)])
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('cluster', KMeans(n_clusters=4, random_state=42, n_init=10))])
    
    df['Cluster'] = pipeline.fit_predict(df[features])
    
    cluster_means = df.groupby('Cluster')[['Final_Exam_Score']].mean().sort_values('Final_Exam_Score')
    cluster_names = {
        cluster_means.index[0]: "Struggling Students", cluster_means.index[1]: "Potential Improvers",
        cluster_means.index[2]: "Consistent Achievers", cluster_means.index[3]: "High Flyers"
    }
    df['Profile'] = df['Cluster'].map(cluster_names)
    return df

# --- Prediction Model Training ---
@st.cache_resource
def train_prediction_model(_df):
    """Trains a Logistic Regression model for prediction."""
    df = _df.copy()
    # 'Parental_Education_Level' has been removed from the features
    features = [
        'Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores', 'Gender',
        'Internet_Access_at_Home', 'Extracurricular_Activities'
    ]
    target = 'Pass_Fail'
    X = df[features]
    y = df[target]
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    numerical_features = X.select_dtypes(include=np.number).columns
    categorical_features = X.select_dtypes(include=['object']).columns

    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[('num', numerical_transformer, numerical_features), ('cat', categorical_transformer, categorical_features)])
    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(random_state=42))])
    model_pipeline.fit(X, y_encoded)
    return model_pipeline, le

# --- Main Application ---
st.title("🧠 Student Performance Prediction using Machine Learning")

df = load_data('student_performance_dataset.csv')

if df is not None:
    # --- Train Models ---
    df_clustered = get_student_profiles(df)
    prediction_model, target_encoder = train_prediction_model(df)

    # --- Sidebar Navigation ---
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to:", ["📊 Dashboard & Profiles", "🔮 Make a Prediction"])
    
    # --- Page 1: Dashboard & Profiles ---
    if page == "📊 Dashboard & Profiles":
        st.header("Dashboard Overview")
        
        col1, col2 = st.columns(2)
        col1.metric("Average Final Exam Score", f"{df_clustered['Final_Exam_Score'].mean():.2f}")
        col2.metric("Average Attendance Rate", f"{df_clustered['Attendance_Rate'].mean():.2f}%")
        
        st.markdown("### Data Exploration")
        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Final Exam Score Distribution")
            fig_hist = px.histogram(df_clustered, x='Final_Exam_Score', nbins=20, color_discrete_sequence=['#636EFA'])
            st.plotly_chart(fig_hist, use_container_width=True)
        with col4:
            # Replaced the Parental Education chart with one for Internet Access
            st.subheader("Performance by Internet Access")
            fig_box = px.box(df_clustered, x='Internet_Access_at_Home', y='Final_Exam_Score', color='Internet_Access_at_Home')
            st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("---")
        
        st.header("🧑‍🤝‍🧑 Student Profile Analysis")
        sorted_profiles = sorted(df_clustered['Profile'].unique())
        selected_profile = st.selectbox("Choose a Profile to Analyze:", options=sorted_profiles)
        
        col5, col6 = st.columns([1, 2])
        with col5:
            st.subheader("Profile Distribution")
            profile_counts = df_clustered['Profile'].value_counts()
            fig_pie = px.pie(profile_counts, values=profile_counts.values, names=profile_counts.index)
            st.plotly_chart(fig_pie, use_container_width=True)
        with col6:
            if selected_profile:
                profile_df = df_clustered[df_clustered['Profile'] == selected_profile]
                st.subheader(f"'{selected_profile}' Characteristics")
                
                avg_score = profile_df['Final_Exam_Score'].mean()
                avg_attendance = profile_df['Attendance_Rate'].mean()
                avg_study_hours = profile_df['Study_Hours_per_Week'].mean()
                st.markdown(f"**Average Score:** `{avg_score:.2f}` | **Average Attendance:** `{avg_attendance:.2f}%` | **Avg. Study Hours:** `{avg_study_hours:.2f}`")

                st.markdown("**Comparison to Overall Average:**")
                profile_means = profile_df[['Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores']].mean()
                overall_means = df[['Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores']].mean()
                
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(r=profile_means.values, theta=profile_means.index, fill='toself', name='Profile Average'))
                fig_radar.add_trace(go.Scatterpolar(r=overall_means.values, theta=overall_means.index, fill='toself', name='Overall Average'))
                fig_radar.update_layout(height=300, margin=dict(l=40, r=40, t=40, b=40))
                st.plotly_chart(fig_radar, use_container_width=True)

    # --- Page 2: Make a Prediction ---
    elif page == "🔮 Make a Prediction":
        st.header("Predict Student Performance")
        st.markdown("Fill in the student's details below to get a performance prediction.")
        
        with st.form(key="prediction_form"):
            col8, col9 = st.columns(2)
            with col8:
                study_hours = st.slider("Weekly Study Hours:", 1, 40, 15)
                past_scores = st.slider("Past Exam Scores (Avg):", 0, 100, 75)
                attendance = st.slider("Attendance Rate (%):", 0, 100, 85)
            with col9:
                gender = st.selectbox("Gender:", options=df['Gender'].unique())
                # Parental Education selectbox has been removed
                internet = st.selectbox("Internet Access at Home:", options=df['Internet_Access_at_Home'].unique())
                extracurricular = st.selectbox("Has Extracurricular Activities:", options=df['Extracurricular_Activities'].unique())
            
            submit_button = st.form_submit_button(label="Get Prediction")

        if submit_button:
            # Parental Education has been removed from the input data
            input_data = pd.DataFrame({
                'Study_Hours_per_Week': [study_hours], 'Attendance_Rate': [attendance], 'Past_Exam_Scores': [past_scores],
                'Gender': [gender], 'Internet_Access_at_Home': [internet],
                'Extracurricular_Activities': [extracurricular]
            })
            probabilities = prediction_model.predict_proba(input_data)[0]
            prediction_encoded = np.argmax(probabilities)
            prediction_label = target_encoder.inverse_transform([prediction_encoded])[0]

            st.subheader("Prediction Result")
            if prediction_label == "Pass":
                st.success(f"The model predicts the student will **{prediction_label}**.")
            else:
                st.error(f"The model predicts the student will **{prediction_label}**.")
            
            st.json({
                "prediction": prediction_label,
                "probability_fail": f"{probabilities[0]:.4f}",
                "probability_pass": f"{probabilities[1]:.4f}"
            })
