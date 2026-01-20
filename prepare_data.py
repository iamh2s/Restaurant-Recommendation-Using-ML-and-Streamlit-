import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.cluster import KMeans

os.makedirs("models", exist_ok=True)
#Load original dataset
path = r'C:\Users\admin\OneDrive\문서\AIML\AIML PROJECT-4\swiggy.csv'
df = pd.read_csv(path)

# Drop unwanted columns
df.drop(['id','lic_no','link','menu'], axis=1, inplace=True)


# Cleaning missing & invalid values

df['name'] = df['name'].fillna('unknown')

# Clean rating
df['rating'] = df['rating'].replace(['NEW','-','—','',' '], np.nan)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
df['rating'] = df['rating'].fillna(df['rating'].median())

# Clean rating_count
df['rating_count'] = df['rating_count'].replace(['—','-','0 reviews','',' '], np.nan)
df['rating_count'] = df['rating_count'].astype(str).str.replace('[^0-9]', '', regex=True)
df['rating_count'] = pd.to_numeric(df['rating_count'], errors='coerce')
df['rating_count'] = df['rating_count'].fillna(df['rating_count'].median())

# Clean cost
df['cost'] = df['cost'].astype(str).str.replace('[^0-9]', '', regex=True)
df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
df['cost'] = df.groupby('city')['cost'].transform(lambda x: x.fillna(x.median()))

# Clean cuisine
df['cuisine'] = df['cuisine'].fillna("unknown").str.lower().str.strip()

# Clean address
df['address'] = df['address'].fillna("unknown")

df.reset_index(drop=True, inplace=True)

# Save cleaned data
cleaned_path = r'C:\Users\admin\OneDrive\문서\AIML\AIML PROJECT-4\swiggy_cleaned_data.csv'
df.to_csv(cleaned_path, index=False)


# Feature Extraction

features = df[['rating','rating_count','cost','city','cuisine']].copy()

# City Encoding (One Hot)

city_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
city_encoded = city_encoder.fit_transform(features[['city']])

city_df = pd.DataFrame(city_encoded, columns=city_encoder.get_feature_names_out(['city']))

pickle.dump(city_encoder, open("Models/encoder_city.pkl", "wb"))

# Cuisine Encoding (Multi Hot)

features['cuisine_list'] = features['cuisine'].str.split(',').apply(lambda x: [c.strip() for c in x])

cuisine_encoder = MultiLabelBinarizer()
cuisine_encoded = cuisine_encoder.fit_transform(features['cuisine_list'])

cuisine_df = pd.DataFrame(cuisine_encoded, columns=[f'cuisine_{c}' for c in cuisine_encoder.classes_])

pickle.dump(cuisine_encoder, open("Models/encoder_cuisine.pkl", "wb"))

# Numerical Scaling

numeric_df = features[['rating', 'rating_count', 'cost']]

scaler = StandardScaler()
scaled_numeric = scaler.fit_transform(numeric_df)

scaled_df = pd.DataFrame(scaled_numeric, columns=numeric_df.columns)

pickle.dump(scaler, open("Models/scaler.pkl", "wb"))


# Final Encoded Dataset
encoded_final_path = r'C:\Users\admin\OneDrive\문서\AIML\AIML PROJECT-4\swiggy_encoded_final_data.csv'
encoded_final = pd.concat([scaled_df, city_df, cuisine_df], axis=1)
encoded_final.to_csv(encoded_final_path, index=False)

# Train KMeans

k = 20
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(encoded_final)

pickle.dump(kmeans, open("Models/kmeans.pkl", "wb"))

df['cluster'] = clusters
df.to_csv(cleaned_path, index=False)

print("Data Preparation Complete!")
print("Cleaned, Encoded & Models Saved Successfully.")
