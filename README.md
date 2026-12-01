# Perishable grocery demand forecasting and waste reduction

Forecast daily units sold for short shelf-life groceries, then turn the forecast into a suggested order quantity so the store orders enough without throwing stock away.

## How to run
Open the folder that **directly contains** `main.py` in PyCharm (File > Open). If you only see another folder with the same name inside, open that inner one. Then use PyCharm's Terminal tab:

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Check: `dir` (Mac/Linux `ls`) must list `main.py` and `requirements.txt`, and `python -c "import sys; print(sys.prefix)"` must end with this project's `venv` folder.

## Data
`data/raw/grocery_sales.csv` columns: `date`, `store_id`, `product_id`, `shelf_life_days`, `temperature_c`, `units_sold`
Target column: `units_sold`

## Pipeline
1. `src/data_preprocessing.py`  read and clean `data/raw/grocery_sales.csv`
2. `src/feature_engineering.py` calendar features plus shelf life and temperature and train/test split
3. `src/train_model.py`         extra trees regressor
4. `src/evaluate_model.py`      MAE, MSE, R2, MAPE
5. `src/run_inference_future_predict.py` predict `data/inference/future_data.csv`

## Tests
```
pytest
```

## Suggested feature branches (one per task)
- `feature/data-preprocessing` - shelf-life and quantity validation
- `feature/weather-features` - temperature handling in `src/feature_engineering.py`
- `feature/model-tuning` - hyperparameters in `src/train_model.py`
- `feature/waste-calculation` - order quantity and waste logic in the inference step
