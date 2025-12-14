# Product Analytics Application


## 1. How to Run
Follow these steps to set up and run the application from scratch:

### Prerequisites
-   Python 3.8 or higher installed.

### Installation
1.  Open a terminal in the project folder.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Running the App
1.  Run the Streamlit application:
    ```bash
    streamlit run src/app.py
    ```
2.  The app will open automatically in your browser (usually at `http://localhost:8501`).
3.  **Note**: The first time you run it, you might not see a `model.pkl` file. The app will automatically train a new model when you interact with it (or you can click "Retrain Model" in the sidebar).

## 2. Prediction Problem Definition
The goal is to classify products into two categories based on their performace metrics:
-   **High Rated**: Rating >= 4.0
-   **Low Rated**: Rating < 4.0

This binary classification helps in identifying successful products versus those needing improvement.

## 3. Features Used
The model utilizes an expanded set of features:
-   **Numeric**: Price, DiscountPercentage, Stock, Weight, MinimumOrderQuantity, Volume, Is_Deep_Discount.
-   **Categorical**: 
    -   `Brand_Encoded`: Top 10 brands vs Others.
    -   `category`: Product category.
    -   `returnPolicy`: Return policy type (e.g., 30 days).
    -   `shippingInformation`: e.g., "Ships in 1 month".
    -   `availabilityStatus`: e.g., "In Stock".

## 4. Model Chosen and Why
**Model**: Random Forest Classifier
**Why Chosen**:
-   **Performance**: Achieved **90% accuracy** with the expanded feature set.
-   **Handling Categoricals**: Random Forest handles high-dimensional sparse data (from OneHotEncoding of multiple categories) robustly.
-   **Trade-off**: While Logistic Regression achieved 95% on the simpler feature set, adding more granular features (policies, shipping) introduced complexity that Random Forest handled better (90%) than linear models (which dropped significantly).

## 5. Trade-offs and Limitations
-   **Accuracy vs Features**: We traded ~5% accuracy (95% -> 90%) to include richer, more user-friendly features like Return Policy and Availability. This makes the tool more applicable to real-world scenarios where these factors matter.
-   **Dataset Size**: 100 samples is very small for the number of features now used (Curse of Dimensionality).
-   **Seed Sensitivity**: Optimized Seed: 200.
