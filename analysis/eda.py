from src.utils import load_data
from src.visualize import rentals_by_hour
from src.visualize import weather_impact
from src.visualize import rush_hour_analysis
from analysis.feature_engineering import create_features

# Load dataset
df = load_data('data/hour.csv')

# Create features
df = create_features(df)

# Print dataset info
print(df.head())
print(df.info())
print(df.describe())

# Generate graphs
rentals_by_hour(df)
weather_impact(df)
rush_hour_analysis(df)

print("EDA completed successfully.")