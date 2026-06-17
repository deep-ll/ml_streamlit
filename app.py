import streamlit as st
import pandas as pd
import numpy as np
import io
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, root_mean_squared_error, confusion_matrix, classification_report, \
    silhouette_score

# Set page configuration
st.set_page_config(page_title="Streamlit ML Workbench", layout="wide")


# -------------------------------------------------------------------------
# DATASET GENERATION FUNCTIONS (1 for Supervised, 1 for Unsupervised)
# -------------------------------------------------------------------------

@st.cache_data
def get_supervised_data():
    """Generates 1 unified dataset for all supervised tasks (Housing & Marketing data)"""
    np.random.seed(42)
    n_samples = 200

    # Features
    square_footage = np.random.normal(2000, 500, n_samples).round()
    bedrooms = np.random.choice([2, 3, 4, 5], size=n_samples, p=[0.2, 0.4, 0.3, 0.1])
    age_years = np.random.randint(1, 50, size=n_samples)

    # Continuous Target (for Regression)
    price = (square_footage * 150) + (bedrooms * 25000) - (age_years * 1200) + np.random.normal(0, 15000, n_samples)
    price = np.abs(price).round(-3)

    # Categorical Target (for Classification - e.g., Is Luxury House?)
    luxury_class = (price > np.median(price)).astype(int)

    df = pd.DataFrame({
        'Square_Footage': square_footage,
        'Bedrooms': bedrooms,
        'Age_Years': age_years,
        'Price': price,  # Target for Regression
        'Is_Luxury': luxury_class  # Target for Classification
    })
    return df


@st.cache_data
def get_unsupervised_data():
    """Generates 1 dataset for all unsupervised tasks (Customer Segmentation)"""
    np.random.seed(42)
    n_samples = 150

    # Generating 3 distinct clusters of customers implicitly
    income = np.concatenate([
        np.random.normal(30000, 5000, 50),
        np.random.normal(70000, 8000, 50),
        np.random.normal(120000, 15000, 50)
    ])
    spending_score = np.concatenate([
        np.random.normal(80, 10, 50),
        np.random.normal(50, 12, 50),
        np.random.normal(20, 8, 50)
    ])
    loyalty_years = np.concatenate([
        np.random.randint(1, 3, 50),
        np.random.randint(2, 6, 50),
        np.random.randint(4, 10, 50)
    ])

    df = pd.DataFrame({
        'Annual_Income': income.round(),
        'Spending_Score': spending_score.round(),
        'Loyalty_Years': loyalty_years
    })
    # Shuffle the dataset to hide cluster patterns
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# -------------------------------------------------------------------------
# EXCEL EXPORT HELPER
# -------------------------------------------------------------------------

def create_excel_workbook(raw_df, train_df, test_df, coef_df, eval_df):
    """Generates a 5-sheet Excel workbook in-memory"""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        raw_df.to_excel(writer, sheet_name='Sheet 1 – Raw Data', index=False)
        train_df.to_excel(writer, sheet_name='Sheet 2 – Training Set', index=False)
        test_df.to_excel(writer, sheet_name='Sheet 3 – Test Set', index=False)
        coef_df.to_excel(writer, sheet_name='Sheet 4 – Model Coefficients', index=True)
        eval_df.to_excel(writer, sheet_name='Sheet 5 – Evaluation Parameters', index=True)
    return output.getvalue()


# -------------------------------------------------------------------------
# INTERFACE & APP LOGIC
# -------------------------------------------------------------------------

st.title("🤖 The No-Nonsense ML Workbench")
st.write("Train, evaluate, and export Supervised and Unsupervised Machine Learning pipelines instantly.")

# Main Menu Routing
ml_type = sidebar_selection = st.sidebar.radio("Select ML Paradigm", ["Supervised Learning", "Unsupervised Learning"])

if ml_type == "Supervised Learning":
    st.header("📈 Supervised Learning Pipeline")

    # Load supervised dataset
    df_super = get_supervised_data()
    st.subheader("Dataset Preview: Real Estate Marketing Metrics")
    st.dataframe(df_super.head(), use_container_width=True)

    # Model Selection (3 Options)
    model_choice = st.selectbox(
        "Choose a Supervised Model",
        ["Multiple Linear Regression (Regression)",
         "Logistic Regression (Classification)",
         "Random Forest Classifier (Classification)"]
    )

    # Setup data structures for exporting
    raw_data_export = df_super.copy()

    if "Multiple Linear Regression" in model_choice:
        # Regression logic
        X = df_super[['Square_Footage', 'Bedrooms', 'Age_Years']]
        y = df_super['Price']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        # Calculate evaluation parameters
        mse = mean_squared_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)

        # Display Results
        st.subheader("📊 Model Evaluation Metrics")
        col1, col2 = st.columns(2)
        col1.metric("Mean Squared Error (MSE)", f"{mse:,.2f}")
        col2.metric("Root Mean Squared Error (RMSE)", f"{rmse:,.2f}")

        # Structure for Excel Sheets
        train_export = pd.concat([X_train, y_train], axis=1)
        test_export = pd.concat([X_test, y_test], axis=1)

        coef_df = pd.DataFrame({
            'Feature': X.columns,
            'Coefficient': model.coef_
        }).set_index('Feature')
        # Intercept add-on
        coef_df.loc['Intercept'] = model.intercept_

        eval_df = pd.DataFrame({
            'Metric': ['MSE', 'RMSE'],
            'Value': [mse, rmse]
        }).set_index('Metric')

    else:
        # Classification logic
        X = df_super[['Square_Footage', 'Bedrooms', 'Age_Years']]
        y = df_super['Is_Luxury']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if "Logistic Regression" in model_choice:
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            # Create coefficients data frame
            coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_[0]}).set_index('Feature')
            coef_df.loc['Intercept'] = model.intercept_[0]
        else:
            model = RandomForestClassifier(random_state=42)
            model.fit(X_train, y_train)
            # Random Forest uses feature importance instead of traditional coefficients
            coef_df = pd.DataFrame({'Feature': X.columns, 'Feature_Importance': model.feature_importances_}).set_index(
                'Feature')

        preds = model.predict(X_test)

        # Metrics Calculation
        cm = confusion_matrix(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True)
        report_df = pd.DataFrame(report).transpose()

        # Display Results
        st.subheader("📊 Model Evaluation Metrics")
        st.write("**Confusion Matrix:**")
        cm_df = pd.DataFrame(cm, columns=['Predicted 0 (Standard)', 'Predicted 1 (Luxury)'],
                             index=['Actual 0', 'Actual 1'])
        st.dataframe(cm_df)

        st.write("**Classification Report:**")
        st.dataframe(report_df)

        # Structure for Excel Sheets
        train_export = pd.concat([X_train, y_train], axis=1)
        test_export = pd.concat([X_test, y_test], axis=1)

        # Flatten metrics cleanly for the Excel evaluation sheet
        eval_df = pd.concat([cm_df, report_df], axis=0)

    # Export Feature Block
    st.subheader("💾 Export Outputs to Excel")
    excel_data = create_excel_workbook(raw_data_export, train_export, test_export, coef_df, eval_df)
    st.download_button(
        label="Download Supervised Model Report (.xlsx)",
        data=excel_data,
        file_name=f"{model_choice.split(' ')[0]}_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

else:
    st.header("🌌 Unsupervised Learning Pipeline")

    # Load unsupervised dataset
    df_unsuper = get_unsupervised_data()
    st.subheader("Dataset Preview: Customer Behavioral Segmentation")
    st.dataframe(df_unsuper.head(), use_container_width=True)

    # Model Selection (3 Options)
    model_choice = st.selectbox(
        "Choose an Unsupervised Model",
        ["K-Means Clustering",
         "Principal Component Analysis (PCA)",
         "Isolation Forest (Anomaly Detection)"]
    )

    # Since unsupervised learning typically works on the full cluster dataset without classic label splitting,
    # we will populate Sheet 2 & 3 dynamically or track assignments to respect the 5-sheet structural requirements.
    raw_data_export = df_unsuper.copy()

    if model_choice == "K-Means Clustering":
        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = model.fit_predict(df_unsuper)

        # Evaluation Metrics
        sil_score = silhouette_score(df_unsuper, clusters)
        inertia = model.inertia_

        st.subheader("📊 Cluster Analytics")
        col1, col2 = st.columns(2)
        col1.metric("Silhouette Score (Cluster Separation)", f"{sil_score:.3f}")
        col2.metric("Inertia (Within-Cluster Sum of Squares)", f"{inertia:,.2f}")

        # Sheet Setup
        labeled_df = df_unsuper.copy()
        labeled_df['Assigned_Cluster'] = clusters

        # Training / Testing set mirror data for structural preservation
        train_export = labeled_df.copy()
        test_export = pd.DataFrame(
            {"Notice": ["Train/Test splits are not natively applied to this unsupervised algorithm."]})

        coef_df = pd.DataFrame(model.cluster_centers_, columns=df_unsuper.columns)
        coef_df.index.name = "Cluster_Center_ID"

        eval_df = pd.DataFrame({'Metric': ['Silhouette Score', 'Inertia'], 'Value': [sil_score, inertia]}).set_index(
            'Metric')

    elif model_choice == "Principal Component Analysis (PCA)":
        model = PCA(n_components=2, random_state=42)
        transformed_data = model.fit_transform(df_unsuper)

        # Evaluation Metrics
        explained_var_ratio = model.explained_variance_ratio_
        total_variance = np.sum(explained_var_ratio)

        st.subheader("📊 Dimensionality Reduction Analytics")
        st.metric("Total Explained Variance (PC1 + PC2)", f"{total_variance * 100:.2f}%")

        # Sheet Setup
        pca_df = pd.DataFrame(transformed_data, columns=['Principal_Component_1', 'Principal_Component_2'])

        train_export = pca_df.copy()
        test_export = pd.DataFrame(
            {"Notice": ["Train/Test splits are not natively applied to this unsupervised algorithm."]})

        # Sheet 4 contains components loadings mapping features to components
        coef_df = pd.DataFrame(model.components_, columns=df_unsuper.columns, index=['PC1_Loadings', 'PC2_Loadings'])

        eval_df = pd.DataFrame({
            'Component': ['PC1', 'PC2', 'Combined Total'],
            'Explained Variance Ratio': [explained_var_ratio[0], explained_var_ratio[1], total_variance]
        }).set_index('Component')

    elif model_choice == "Isolation Forest (Anomaly Detection)":
        model = IsolationForest(contamination=0.1, random_state=42)
        # -1 represents an anomaly, 1 represents normal data
        anomalies = model.fit_predict(df_unsuper)
        scores = model.decision_function(df_unsuper)

        # Sheet Setup
        anomaly_df = df_unsuper.copy()
        anomaly_df['Anomaly_Flag'] = anomalies
        anomaly_df['Anomaly_Score'] = scores

        # Evaluation metrics summaries
        num_anomalies = int((anomalies == -1).sum())
        st.subheader("📊 Outlier Assessment")
        st.metric("Detected Anomalies (Out of 150 instances)", f"{num_anomalies}")
        st.dataframe(anomaly_df[anomaly_df['Anomaly_Flag'] == -1], use_container_width=True)

        train_export = anomaly_df.copy()
        test_export = pd.DataFrame(
            {"Notice": ["Train/Test splits are not natively applied to this unsupervised algorithm."]})

        coef_df = pd.DataFrame(
            {"Model Parameters": ["Contamination Rate", "Estimated Threshold"], "Value": [0.10, "Dynamic"]}).set_index(
            "Model Parameters")
        eval_df = pd.DataFrame({"Metric": ["Total Anomalies Detected", "Normal Anomalies Detected"],
                                "Count": [num_anomalies, int((anomalies == 1).sum())]}).set_index("Metric")

    # Export Feature Block
    st.subheader("💾 Export Outputs to Excel")
    excel_data = create_excel_workbook(raw_data_export, train_export, test_export, coef_df, eval_df)
    st.download_button(
        label="Download Unsupervised Model Report (.xlsx)",
        data=excel_data,
        file_name=f"{model_choice.split(' ')[0]}_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )