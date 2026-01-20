## 📌 Project Overview

This project is a **restaurant recommendation system** inspired by Swiggy.  
It analyzes restaurant metadata such as **city, cuisine, rating, cost**, and more.

The system uses:

- **Data Cleaning + Feature Engineering**
- **One-Hot Encoding (City)**
- **Multi-Hot Encoding (Cuisine)**
- **StandardScaler for numerical features**
- **K-Means Clustering (Grouping similar restaurants)**
- **Cosine Similarity (Ranking closest matches)**
- **Hybrid Recommendation Algorithm (Cluster + Similarity)**  
- **Streamlit Web App interface**

---

## 🎯 Features
✔ Clean and preprocess restaurant dataset  
✔ Encode categorical features for ML use  
✔ Train KMeans clustering model  
✔ Generate personalized restaurant recommendations  
✔ Hybrid ML algorithm ensures accuracy + performance  
✔ Simple and interactive Streamlit UI  
✔ Ready for deployment  

---

## 📁 Project Structure

project/
│
├── prepare_data.py # Data Cleaning + Encoding + Model Training
├── app.py # Streamlit Application
│
├── swiggy.csv # Raw Dataset
├── cleaned_data.csv # Cleaned Data
├── encoded_data.csv # ML-ready Encoded Data
│
├── models/
│ ├── encoder_city.pkl
│ ├── encoder_cuisine.pkl
│ ├── scaler.pkl
│ └── kmeans.pkl
│
└── README.md

yaml
Copy code

---

## 🚀 Getting Started

### ✔ Install Dependencies
```bash
pip install -r requirements.txt
Create a requirements.txt with:

nginx
Copy code
pandas
numpy
scikit-learn
streamlit
🔄 Step 1: Prepare Data
Run preprocessing + training:

bash
Copy code
python prepare_data.py
This will generate:

cleaned_data.csv

encoded_data.csv

models/kmeans.pkl

models/encoder_city.pkl

models/encoder_cuisine.pkl

models/scaler.pkl

🖥️ Step 2: Run the Streamlit App
bash
Copy code
streamlit run app.py
You will see:

✔ City dropdown
✔ Cuisine text input
✔ Rating slider
✔ Cost slider
✔ Recommended restaurants displayed beautifully

🔍 Recommendation Logic (Hybrid Model)
Encode user input

Scale numeric values

Predict nearest KMeans cluster

Compute Cosine Similarity within that cluster

Return Top N recommended restaurants

This ensures fast + accurate suggestions.



🤝 Contributing
Pull requests are welcome!
For major changes, open an issue first to discuss what you'd like to change.

📜 License
This project is licensed under the MIT License.

👨‍💻 Author
Hari
ML Developer|AI Enthusiast