# House Price Prediction
A machine learning project that predicts California house values using regression models.

## Dataset
The project uses the California Housing dataset.
- Rows: 20,640
- Input Features: 8
- Target Variable: 'MedHouseVal'

## Input Features
- 'MedInc' - Median Income
- 'HouseAge' - House Age
- 'AveRooms' - Average Rooms
- 'AveBedrms' - Average Bedrooma
- 'Population' - Population
- 'AveOccup' - Average Occupancy
- 'Latitude' - Latitude
- 'Longitude' - Longitude

## Target Variable
'MedHouseVal'
The target represents the median house value in units of $100,000.

## Models Used
- Linear Regression
- Polynomial Regression
- Decision tree Rgressor
- Random Forest Regressor

## Model Comparison
| Model                   | Test R^2 |
| Linear Regression       | 0.5758   |
| Polynomaial Regression  | 0.6457   | 
| Decision Tree Regressor | 0.6764   |
| Random Forest Regressor | 0.7927   |

## Final Model
Random Forest Regressor was selected as the final model.

Configuration:

'''python
RandomForestRegressor(
    n_estimators=100,
    max_depth=11,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

Sample input: 
[5.0,20.0,5.0,1.0,3000,2.5,34.0,-118.0]

Predicted house value
: Approximately $379,598.70

The preprocessing object was saved separetely as:
scaler.pkl

The final Random Forest model was saved as:
house_price_model.pkl

Run the project using:
python house_price.py
