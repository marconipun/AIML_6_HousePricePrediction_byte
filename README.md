
# HousePredict - House Price Prediction using Machine Learning

A machine learning project developed as part of the Arithmatrix Virtual Internship Program 2026 (AI/ML Engineering).

HousePredict uses Linear Regression to estimate median house values based on housing and location information. The project covers data exploration, model training, evaluation, and deployment through a Streamlit web application.

## Live Demo

**Try the application:** https://housepredict-ml.streamlit.app

## Technologies Used

- Python
- Scikit-learn
- Pandas and NumPy
- Matplotlib
- Joblib
- Streamlit

## Dataset

The project uses the California Housing dataset available through Scikit-learn.

Dataset source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

The dataset contains 20,640 records with eight input features:

- MedInc - Median household income
- HouseAge - Median age of houses
- AveRooms - Average rooms per household
- AveBedrms - Average bedrooms per household
- Population - Population of the area
- AveOccup - Average household occupancy
- Latitude - Geographical latitude
- Longitude - Geographical longitude

The target variable is MedHouseVal, representing historical median house values in units of $100,000.

## Project Workflow

1. Loaded the California Housing dataset.
2. Explored the data and checked for missing values.
3. Analysed feature correlations and distributions.
4. Split the dataset into 80% training and 20% testing.
5. Trained a Multiple Linear Regression model.
6. Evaluated the model using MAE, RMSE, and R2.
7. Generated evaluation plots and sample predictions.
8. Saved the trained model using Joblib.
9. Built and deployed an interactive Streamlit application.

The dataset contained no missing values. All eight numerical features were used without additional feature scaling.

## Model Performance

The model was evaluated on 4,128 test records.

| Metric | Result |
|---|---|
| Mean Absolute Error (MAE) | $53,320.01 |
| Root Mean Squared Error (RMSE) | $74,558.14 |
| R2 Score | 0.5758 |

The model explains approximately 57.6% of the variation in the test data.

The results provide a baseline for house value prediction, although there is still considerable prediction error.

## Evaluation Results

### Residual Plot

![Residual Plot](plots/residual_plot.png)

The residual plot shows the difference between actual and predicted house values. It helps identify prediction errors and patterns in the model's performance.

### Actual vs Predicted Values

![Actual vs Predicted](plots/actual_vs_predicted.png)

This chart compares predicted values with actual house values from the test dataset.

The `reports` folder also contains sample predictions, evaluation metrics, and model coefficients.

## Running the Project Locally

Clone the repository:

    git clone https://github.com/marconipun/AIML_6_HousePricePrediction_byte.git

Navigate into the project:

    cd AIML_6_HousePricePrediction_byte

Create a Python virtual environment:

    python -m venv .venv

Activate it on Windows CMD:

    .venv\Scripts\activate.bat

Install dependencies:

    pip install -r requirements.txt

To reproduce model training and evaluation:

    python train_model.py

Launch the Streamlit application:

    python -m streamlit run app.py

The application should open at http://localhost:8501.

The repository includes the saved model, so retraining is not required just to run the application.

## Project Structure

    AIML_6_HousePricePrediction_byte/
    |
    |-- .streamlit/
    |   |-- config.toml
    |
    |-- models/
    |   |-- linear_regression.joblib
    |
    |-- plots/
    |   |-- residual_plot.png
    |   |-- actual_vs_predicted.png
    |   |-- house_value_distribution.png
    |   |-- income_vs_price.png
    |
    |-- reports/
    |   |-- metrics.txt
    |   |-- sample_predictions.csv
    |   |-- model_coefficients.csv
    |
    |-- app.py
    |-- train_model.py
    |-- explore_data.py
    |-- requirements.txt
    |-- README.md
    |-- LICENSE

## Limitations

The California Housing dataset contains historical information from the 1990 US Census.

The model predicts median values for geographical areas rather than individual property prices. It should not be used for current real estate valuations or financial decisions.

Linear Regression also assumes a linear relationship between the input features and target, which may not capture every pattern in housing data.

## Internship

Developed for Task 6 - Linear Regression: House Price Prediction.

Arithmatrix Virtual Internship Program (AVIP 2026)

AI/ML Engineering Track
