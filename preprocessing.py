import pandas as pd

def load_data(path='data/marketing_touchpoints.csv'):
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    df.dropna(subset=['user_id', 'channel'], inplace=True)
    print(f"Data loaded: {len(df)} rows, {df['user_id'].nunique()} users")
    return df

def get_converted_users(df):
    return df[df['converted'] == 1]['user_id'].unique()

def get_user_journey(df, user_id):
    return df[df['user_id'] == user_id].sort_values('timestamp')
