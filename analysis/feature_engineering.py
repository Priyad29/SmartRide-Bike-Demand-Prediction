import pandas as pd

def create_features(df):

    df['is_rush_hour'] = df['hr'].apply(
        lambda x: 1 if x in [7, 8, 9, 17, 18, 19] else 0)

    df['is_weekend'] = df['weekday'].apply(
        lambda x: 1 if x in [0, 6] else 0)

    def time_of_day(hour):
        if 5 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 17:
            return 'Afternoon'
        elif 17 <= hour < 21:
            return 'Evening'
        else:
            return 'Night'

    df['time_of_day'] = df['hr'].apply(time_of_day)

    df = pd.get_dummies(df, columns=['time_of_day'], drop_first=True)

    return df