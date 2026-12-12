# 🛡️ FraudGuard AI
### AI-Powered Credit Card Fraud Detection Platform

An intelligent fraud detection platform that uses **Deep Learning and Unsupervised Machine Learning** to identify unusual credit card transaction patterns using Autoencoders.

FraudGuard AI provides a web-based dashboard with secure user authentication, real-time anomaly detection, model evaluation, transaction analytics, and detection history.

---

## 🚀 Project Overview

Credit card fraud is a major challenge in digital financial transactions. Traditional rule-based systems often struggle to identify complex and evolving fraud patterns.

FraudGuard AI addresses this challenge using a PyTorch-based Autoencoder model to identify anomalous transaction patterns and flag potentially suspicious transactions.

The platform allows users to register, log in, analyze transactions, visualize detection results, and maintain individual detection reports.

## ✨ Key Features

- **User Authentication:** Secure user registration and login.
- **Fraud Detection:** AI-powered anomaly detection using Autoencoders.
- **Interactive Dashboard:** Displays transaction statistics and analytics.
- **Model Evaluation:** Precision, Recall, F1-score, Accuracy, and Confusion Matrix.
- **Detection History:** Stores previous detection runs for each user.
- **Transaction Analytics:** Visualizes normal and suspicious transaction patterns.
- **Report Generation:** Filter detection reports and download history as CSV.
- **User Profile:** Personalized user dashboard and account information.

## 🧠 Machine Learning Approach

**Model:** Autoencoder Neural Network

**Learning Type:** Unsupervised Anomaly Detection

**Framework:** PyTorch

The model learns normal transaction patterns during training. Transactions with reconstruction errors exceeding the configured threshold are flagged as anomalies.

### Dataset Information

The project uses the Credit Card Fraud Detection dataset.

| Dataset Metric | Value |
|---|---:|
| Total Transactions | 284,807 |
| Normal Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Total Features | 30 |

### Model Performance

The following are the evaluation results from the current model run:

| Metric | Score |
|---|---:|
| Accuracy | 99.38% |
| Precision | 16.58% |
| Recall | 65.31% |
| F1-Score | 26.45% |

*Note: Due to the highly imbalanced dataset, accuracy alone is not a sufficient measure of fraud detection performance. Anomaly flags indicate unusual patterns and do not confirm actual fraud.*

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | PyTorch |
| Data Processing | Pandas, NumPy |
| Model Evaluation | Scikit-learn |
| Data Visualization | Plotly |
| Database | SQLite |
| Authentication | bcrypt |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
FraudGuard-AI/
│
├── assets/
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── autoencoder.pth
│   ├── scaler.pkl
│   ├── config.json
│   └── train_model.py
│
├── pages/
│
├── utils/
│   └── detection.py
│
├── app.py
├── auth.py
├── database.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nethanreddyp/FraudGuard-AI.git
```

### 2. Navigate to the Project

```bash
cd FraudGuard-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset

Download the Credit Card Fraud Detection dataset and place `creditcard.csv` inside the `data/` directory.

### 6. Train the Model

```bash
python models/train_model.py
```

Ensure the generated model artifacts are available in the `models/` directory.

### 7. Initialize the Database

```bash
python database.py
```

### 8. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access FraudGuard AI.

## 📊 Dashboard and Analytics

The platform includes:

- Transaction monitoring dashboard.
- Fraud and anomaly distribution charts.
- Model performance evaluation.
- Confusion matrix visualization.
- Suspicious transaction analysis.
- Historical detection reports.

## 🔐 Security and Data Management

- Password hashing using bcrypt.
- User-specific detection history.
- SQLite database integration.
- Environment and generated-file exclusions through `.gitignore`.

Never commit real user credentials, database files, or sensitive information to the public repository.

## 🔮 Future Enhancements

- Real-time transaction monitoring.
- Advanced fraud detection algorithms.
- REST API integration using FastAPI.
- Cloud deployment and scalability.
- Email notifications for suspicious transactions.
- Advanced analytics and automated reporting.

## 👨‍💻 Author

**Nethan Reddy P**

AI/ML Developer | Backend Developer

GitHub: https://github.com/nethanreddyp

---

⭐ If you find this project interesting, consider giving the repository a star!

**FraudGuard AI — Making Digital Transactions Safer with Artificial Intelligence.**
