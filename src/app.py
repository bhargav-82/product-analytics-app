import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from wordcloud import WordCloud
from db import get_data_as_dataframe
from ingestion import fetch_products, save_products
from model import train_model, MODEL_PATH

# Page Config
st.set_page_config(
    page_title="Product Analytics Mini-App",
    page_icon="📊",
    layout="wide"
)

# --- Main Functions ---
@st.cache_data
def load_data():
    df = get_data_as_dataframe()
    if not df.empty:
        # Normalize nested if needed, similar to model.py
        df = pd.json_normalize(df.to_dict(orient='records'))
    return df

@st.cache_resource
def load_model():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        return None

def main():
    st.title("🛍️ Product Analytics Dashboard")
    st.markdown("Explore product data and predict ratings using Machine Learning.")

    # --- Sidebar ---
    st.sidebar.title("Controls")
    
    if st.sidebar.button("Refresh Data (API)"):
        with st.spinner("Fetching data from API..."):
            products = fetch_products()
            if products:
                save_products(products)
                st.success(f"Data refreshed! Fetched {len(products)} items.")
                st.balloons()
            else:
                st.error("Failed to fetch data. Please check logs/console for error details.")
    
    if st.sidebar.button("Retrain Model"):
        with st.spinner("Training model..."):
            train_model()
        load_model.clear() # Clear cache to reload new model
        st.success("Model retrained and saved! Please reload the page if changes don't appear immediately.")

    tabs = st.tabs(["📊 EDA", "🤖 Prediction"])

    df = load_data()
    if df.empty:
        st.warning("No data found! Please click 'Refresh Data' in the sidebar.")
        return

    # --- Tab 1: EDA ---
    with tabs[0]:
        st.header("Exploratory Data Analysis")
        
        with st.expander("View Raw Data", expanded=False):
            st.dataframe(df)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist() # simplistic, some might be strings
        if 'category' in df.columns and 'category' not in categorical_cols: categorical_cols.append('category')

        # Univariate Analysis
        st.subheader("Univariate Analysis")
        uni_col = st.selectbox("Select Numeric Column for Histogram", options=numeric_cols, index=numeric_cols.index('price') if 'price' in numeric_cols else 0)
        
        fig, ax = plt.subplots()
        sns.histplot(df[uni_col], kde=True, ax=ax, color='skyblue')
        st.pyplot(fig)
        
        if categorical_cols:
            st.markdown("#### Categorical Counts")
            cat_col = st.selectbox("Select Categorical Column", options=categorical_cols, index=0)
            st.bar_chart(df[cat_col].value_counts())

            # WordCloud
            st.markdown("#### Word Cloud")
            text = " ".join(df[cat_col].astype(str).tolist())
            if text.strip():
                wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
                fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
                ax_wc.imshow(wordcloud, interpolation='bilinear')
                ax_wc.axis("off")
                st.pyplot(fig_wc)

        # Bivariate Analysis
        st.subheader("Bivariate Analysis")
        col_x = st.selectbox("Select X Axis (Numeric)", options=numeric_cols, index=numeric_cols.index('price') if 'price' in numeric_cols else 0)
        col_y = st.selectbox("Select Y Axis (Numeric)", options=numeric_cols, index=numeric_cols.index('rating') if 'rating' in numeric_cols else 1)
        
        hue_opt = st.selectbox("Select Color Hue (Optional)", options=['None'] + categorical_cols)
        hue = None if hue_opt == 'None' else hue_opt

        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x=col_x, y=col_y, hue=hue, alpha=0.7, ax=ax)
        if hue:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)
        st.pyplot(fig)
            
        # Multivariate / Heatmap
        st.subheader("Multivariate Analysis")
        multi_cols = st.multiselect("Select Columns for Correlation Heatmap", options=numeric_cols, default=numeric_cols[:5])
        
        if multi_cols:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(df[multi_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
            st.pyplot(fig)
        else:
            st.info("Select at least 2 columns to view correlation.")

        if 'target_label' not in df.columns:
            df['target_label'] = df['rating'].apply(lambda x: 'High Rated' if x >= 4.0 else 'Low Rated')
            
        st.subheader("Boxplot Analysis")
        bp_y = st.selectbox("Select Value for Boxplot", options=numeric_cols, index=numeric_cols.index('price') if 'price' in numeric_cols else 0)
        bp_x = st.selectbox("Select Group for Boxplot", options=categorical_cols + ['target_label'], index=len(categorical_cols)) # default to target_label if there
        
        fig, ax = plt.subplots()
        sns.boxplot(x=bp_x, y=bp_y, data=df, ax=ax, palette="Set2")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    # --- Tab 2: Prediction ---
    with tabs[1]:
        st.header("Rating Prediction")
        st.markdown("Predict if a product will be **High Rated (>= 4.0)** based on its features.")
        
        model = load_model()
        if model is None:
            st.error("Model not found! Please click 'Retrain Model' in the sidebar.")
        else:
            # Input Form
            with st.form("prediction_form"):
                col_a, col_b = st.columns(2)
                
                with col_a:
                    price = st.number_input("Price ($)", min_value=0.0, value=50.0)
                    discount = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=10.0)
                    stock = st.number_input("Stock", min_value=0, value=10)
                    
                with col_b:
                    weight = st.number_input("Weight (kg)", min_value=0.0, value=1.0)
                    min_order = st.number_input("Min Order Qty", min_value=1, value=1)
                    
                    # Dimensions inputs for volume calculation
                    width = st.number_input("Width (cm)", value=10.0)
                    height = st.number_input("Height (cm)", value=10.0)
                    depth = st.number_input("Depth (cm)", value=10.0)

                # Category selection
                all_categories = df['category'].unique().tolist() if 'category' in df.columns else ['Other']
                category = st.selectbox("Category", options=all_categories)
                
                # Brand selection (mimicking Top 10 + Other logic)
                all_brands = df['brand'].unique().tolist() if 'brand' in df.columns else ['Other']
                brand = st.selectbox("Brand", options=all_brands)
                
                # New Features
                all_policies = df['returnPolicy'].unique().tolist() if 'returnPolicy' in df.columns else ['Unknown']
                return_policy = st.selectbox("Return Policy", options=all_policies)

                all_shipping = df['shippingInformation'].unique().tolist() if 'shippingInformation' in df.columns else ['Unknown']
                shipping = st.selectbox("Shipping Information", options=all_shipping)

                all_availability = df['availabilityStatus'].unique().tolist() if 'availabilityStatus' in df.columns else ['Unknown']
                availability = st.selectbox("Availability Status", options=all_availability)
                
                submit = st.form_submit_button("Predict Rating")
                
            if submit:
                # Prepare Input DataFrame
                # Must match the schema expected by the pipeline
                input_data = {
                    'price': [price],
                    'discountPercentage': [discount],
                    'stock': [stock],
                    'weight': [weight],
                    'minimumOrderQuantity': [min_order],
                    'dimensions.width': [width],
                    'dimensions.height': [height],
                    'dimensions.depth': [depth],
                    'category': [category],
                    'brand': [brand],
                    'returnPolicy': [return_policy],
                    'shippingInformation': [shipping],
                    'availabilityStatus': [availability]
                }
                
                input_df = pd.DataFrame(input_data)
                
                from model import feature_engineering
                input_df = feature_engineering(input_df)
                
                # Filter to features used in model
                numeric_features = ['price', 'discountPercentage', 'stock', 'weight', 'minimumOrderQuantity', 'volume', 'is_deep_discount', 'brand_encoded']
                categorical_features = ['category', 'returnPolicy', 'shippingInformation', 'availabilityStatus']
                input_df = input_df[numeric_features + categorical_features]
                
                # Predict
                try:
                    prediction = model.predict(input_df)[0]
                    probability = model.predict_proba(input_df)[0][1]
                    
                    st.write("---")
                    col_res1, col_res2 = st.columns(2)
                    with col_res1:
                        if prediction == 1:
                            st.success("### Prediction: High Rated (>= 4.0) 🌟")
                        else:
                            st.error("### Prediction: Low Rated (< 4.0) 📉")
                            
                    with col_res2:
                        st.metric("Confidence Score", f"{probability:.2%}")
                        
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

if __name__ == "__main__":
    main()
