# 🏠 House Price Predictor

A machine learning web app that predicts house sale prices based on key features like living area, quality, and year built.
| Test metric | Score |
|---|---|
| R² | 0.887 |
| RMSE (log price) | 0.1355 |
| MAE | $17,345 |

**Live App: (https://huggingface.co/spaces/Naviie/House_Price_Predictor_adv)**

---

## 📊 Model Performance

| Model | RMSE |
|---|---|
| Linear Regression | $0.09 |
| Ridge Regression | $0.13 |
| Lasso Regression | $0.14 |

---

## 📸 Screenshots

**Feature Importance:** <img width="1500" height="900" alt="Feature_importance" src="https://github.com/user-attachments/assets/b5e20211-a279-4f40-bcc6-190292ab9ae0" />


---

## 🛠️ How It Works

1. Trained on the [Ames Housing Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) (~1,460 houses)
2. Features engineered: TotalSF, log-transformed skewed columns, one-hot encoded categoricals
3. Model selected via 5-fold cross-validation
4. Deployed as a Streamlit app on Hugging Face Spaces

## 📁 Project Structure

house-price-predictor/
├── app.py              
├── model.pkl        
├── Feature_importance.png
├── Model_metrics.txt
└── HousePricePredictor.ipynb

## 🧰 Tech Stack
Python, NumPy, Pandas, Matplotlib, Streamlit
