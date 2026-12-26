# 🎬 CineMatch – Movie Recommendation System

CineMatch is a Machine Learning-powered Movie Recommendation System that helps users discover movies based on their interests and preferences.

It combines Content-Based Filtering, Collaborative Filtering, and Hybrid Recommendation techniques to provide personalized movie suggestions.

🌐 **Live Demo:** [Try CineMatch](https://cinematch-sgineuvybaklfa92bjpqxq.streamlit.app/)

💻 **GitHub Repository:** [CineMatch](https://github.com/Vishal-Vetri-Vignesh/CineMatch)

## 🚀 Features

- **Explore Movies:** Browse and search movies from the dataset.
- **Similar Movies:** Discover movies similar to a selected title.
- **Personalized Recommendations:** Get movie recommendations based on user rating patterns.
- **Hybrid Recommendations:** Combines collaborative predictions with content-based similarity.
- **New User Recommendations:** Suggests popular movies to users without rating history.
- **Movie Posters:** Displays movie posters using the OMDb API.
- **Interactive UI:** Built using Streamlit.

## 📸 Application Screenshots

### Home Page
![CineMatch Home](screenshots/home.png)

### Explore Movies
![Explore Movies](screenshots/explore_movies.png)

### Similar Movies
![Similar Movies](screenshots/similar_movies.png)

### Hybrid Recommendations
![Hybrid Recommendations](screenshots/hybrid_recommendations.png)

## 🧠 Machine Learning Techniques

### 1. Content-Based Filtering
- Uses movie genres, title information, and release decades.
- Uses TF-IDF and cosine similarity to identify similar movies.

### 2. Collaborative Filtering
- Uses Singular Value Decomposition (SVD).
- Learns patterns from user-movie ratings.
- Predicts ratings for movies a user has not rated.

### 3. Hybrid Recommendation
- Combines collaborative filtering and content-based recommendations.
- Uses a weighted scoring approach:
  - 70% Collaborative Filtering
  - 30% Content-Based Filtering

### 4. Popularity-Based Recommendation
- Helps new users discover popular movies.
- Uses average ratings and rating counts to rank movies.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Scikit-Surprise
- Streamlit
- Joblib
- OMDb API

## 📂 Project Structure

```text
Movie-Recommendation-System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── movie_features.csv
│
├── models/
│   ├── svd_model.pkl
│   ├── similarity_matrix.pkl
│   └── enhanced_similarity_matrix.pkl
│
└── .streamlit/
    └── secrets.toml
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Movie-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the OMDb API key

Create a folder named `.streamlit` in the project root.

Inside it, create `secrets.toml`:

```toml
OMDB_API_KEY = "YOUR_OMDB_API_KEY"
```

Replace the placeholder with your own OMDb API key.

**Never upload your API key or `secrets.toml` to GitHub.**

### 7. Run the application

```bash
streamlit run app.py
```

The CineMatch application will open in your browser.

## 📊 Dataset

This project uses the MovieLens 100K dataset.

- 100,000 ratings
- 943 users
- 1,682 movies

## 🎯 Project Objectives

- Understand and implement different recommendation algorithms.
- Apply Machine Learning techniques to real-world data.
- Build an interactive recommendation application.
- Integrate an external movie poster API.
- Develop an end-to-end Machine Learning project.

## 👨‍💻 Author

**Vishal Vetri Vignesh K**

B.Tech – Artificial Intelligence and Data Science

## ⭐ Acknowledgements

- MovieLens – GroupLens Research
- OMDb API
- Streamlit
