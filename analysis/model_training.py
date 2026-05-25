from src.utils import load_data, save_model
from src.preprocess import preprocess_data
from analysis.feature_engineering import create_features
from src.train import train_decision_tree, train_random_forest
from src.evaluate import evaluate_model
from src.visualize import feature_importance, model_comparison

from sklearn.model_selection import train_test_split

# Load dataset
df = load_data('data/hour.csv')

# Preprocess data
df = preprocess_data(df)

# Feature engineering
df = create_features(df)

# Features and target
X = df.drop(['cnt', 'casual', 'registered'], axis=1)
y = df['cnt']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train models
decision_tree = train_decision_tree(X_train, y_train)

random_forest = train_random_forest(X_train, y_train)

# Evaluate Decision Tree
dt_mae, dt_rmse, dt_r2 = evaluate_model(
    decision_tree,
    X_test,
    y_test
)

# Evaluate Random Forest
rf_mae, rf_rmse, rf_r2 = evaluate_model(
    random_forest,
    X_test,
    y_test
)

# Print results
print('\\nDecision Tree Results')
print('MAE:', dt_mae)
print('RMSE:', dt_rmse)
print('R2 Score:', dt_r2)

print('\\nRandom Forest Results')
print('MAE:', rf_mae)
print('RMSE:', rf_rmse)
print('R2 Score:', rf_r2)

# Save models
save_model(decision_tree, 'models/decision_tree_model.pkl')
save_model(random_forest, 'models/random_forest_model.pkl')

# Generate visualizations
feature_importance(random_forest, X.columns)
model_comparison(dt_rmse, rf_rmse)

print('\\nModel training completed successfully.')