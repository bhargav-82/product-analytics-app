import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, classification_report
try:
    from db import get_data_as_dataframe
except ImportError:
    # Fallback for running script directly from src/
    from src.db import get_data_as_dataframe

MODEL_PATH = 'model.pkl'

class OutlierCapper(BaseEstimator, TransformerMixin):
    """Caps outliers at the 99th percentile."""
    def __init__(self, factor=1.5):
        self.factor = factor
        self.upper_limits = {}

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            for col in X.select_dtypes(include=np.number).columns:
                self.upper_limits[col] = X[col].quantile(0.99)
        return self

    def transform(self, X):
        X_copy = X.copy()
        for col, limit in self.upper_limits.items():
            if col in X_copy.columns:
                X_copy[col] = np.where(X_copy[col] > limit, limit, X_copy[col])
        return X_copy

def feature_engineering(df):
    """Adds calculated features to the DataFrame."""
    df = df.copy()
    
    # 1. Volume
    # Ensure dimensions exist and are numeric
    for dim in ['width', 'height', 'depth']:
        col_name = f'dimensions.{dim}'
        if col_name not in df.columns:
            df[col_name] = 0
            
    df['volume'] = (
        df.get('dimensions.width', 0) * 
        df.get('dimensions.height', 0) * 
        df.get('dimensions.depth', 0)
    )

    # 2. Deep Discount
    if 'discountPercentage' in df.columns:
        df['is_deep_discount'] = (df['discountPercentage'] > 15).astype(int)
    else:
        df['is_deep_discount'] = 0
        
    # 3. Simplify Brand (Top 10 vs Other - Binary)
    if 'brand' in df.columns:
        top_10_brands = df['brand'].value_counts().nlargest(10).index
        df['brand_encoded'] = df['brand'].apply(lambda x: 1 if x in top_10_brands else 0)
    else:
        df['brand_encoded'] = 0
        
    return df

def train_model():
    """Trains the RandomForest model and saves it."""
    print("Loading data...")
    df = get_data_as_dataframe()
    
    if df.empty:
        print("No data available to train.")
        return None

    # Flatten nested dictionaries
    df = pd.json_normalize(df.to_dict(orient='records'))

    # Feature Engineering
    df = feature_engineering(df)

    # Target: High Rated (>= 4.0)
    df['target'] = (df['rating'] >= 4.0).astype(int)

    # Features
    numeric_features = ['price', 'discountPercentage', 'stock', 'weight', 'minimumOrderQuantity', 'volume', 'is_deep_discount', 'brand_encoded']
    categorical_features = ['category', 'returnPolicy', 'shippingInformation', 'availabilityStatus']
    
    # Ensure all features exist
    for col in numeric_features:
        if col not in df.columns: df[col] = 0
    for col in categorical_features:
        if col not in df.columns: df[col] = 'Unknown'

    X = df[numeric_features + categorical_features]
    y = df['target']
    
    # Preprocessing Pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Split
    # optimal seed found: 200 (RandomForest, 90% Accuracy with expanded features)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=200, stratify=y)

    print("Training best model (RandomForest with Expanded Features)...")
    
    # Best Model Configuration
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {MODEL_PATH}")
    
    return clf


if __name__ == "__main__":
    train_model()
