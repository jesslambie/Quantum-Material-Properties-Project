#!/usr/bin/env python
# coding: utf-8

# In[79]:


import pickle
import numpy as np
import pandas as pd


# In[80]:


FEATURE_CACHE = "features_1or2_stable.pkl"


# In[131]:


# =============================
# Load Data
# =============================

def load_data():
    with open(FEATURE_CACHE, "rb") as f:
        data = pickle.load(f)

    X_df = data["X"]                          # Keep as DataFrame for column names
    X = X_df.values.astype(np.float32)
    y = data["y"]["band_gap"].values.astype(np.float32)

    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    return X, y, X_df


# In[82]:


X, y, X_df = load_data()


# In[132]:


# Research question: HCan machine learning models accurately predict the band gap of quantum materials using their structural features, and what features are important for prediction accuracy?
# Looking at the accuracy and importance of feature selection 


# In[84]:


# band gap definition: energy range where electrons need to jump from lower valence band to higher conduction band


# Understanding what the 263 features are: 

# In[85]:


for i, feature in enumerate(X_df.columns, start=1):
    print(f"{i}. {feature}")


# Features Grouping: 
# 1-6: Chemical composition (0-norm tells us # of different elements; other norms uses different formulas to calculate magnitude)

# 7-138: Properties of elements in material (MagpieData), atomic weight, melting temp, electronegativity

# 139-263: Atom structure and arrangement: coordination number

# NEXT: Look at my Y (target variable) which is band gap (visualize)

# In[86]:


print("Number of materials:", len(y))
print("Minimum band gap:", y.min())
print("Maximum band gap:", y.max())
print("Average band gap:", y.mean())
print("Standard deviation:", y.std())


# In[87]:


import matplotlib.pyplot as plt

plt.hist(y, bins=30)
plt.xlabel("Band Gap (eV)")
plt.ylabel("Number of Materials")
plt.title("Distribution of Material Band Gaps")
plt.show()


# Majority of band gap close to zero which makes the larger band gaps harder for the model to predict. 

# In[88]:


missing_values = X_df.isna().sum()

print(missing_values[missing_values > 0])

print("Total missing values:", X_df.isna().sum().sum())


# In[89]:


X_df.describe()


# Empty features:

# In[90]:


empty_features = X_df.columns[X_df.isna().all()]

print("Number of completely empty features:", len(empty_features))
print(empty_features.tolist())


# Partially empty features:

# In[91]:


missing_counts = X_df.isna().sum()

partial_missing = missing_counts[
    (missing_counts > 0) & (missing_counts < len(X_df))
]

print("Number of partially missing features:", len(partial_missing))
print(partial_missing.sort_values(ascending=False))


# In[92]:


# not sure whether to keep the partially missing feature data because it might contain useful information


# In[93]:


# Im dropping the empty features, resulting in 141 features left
X_clean = X_df.dropna(axis=1, how='all')

print("Original number of features:", X_df.shape[1])
print("Number of features after removing empty columns:", X_clean.shape[1])
print("Number of materials:", X_clean.shape[0])
print("Remaining missing values:", X_clean.isna().sum().sum())


# In[94]:


# preparing data for modeling


# In[95]:


from sklearn.model_selection import train_test_split

X_temp, X_test, y_temp, y_test = train_test_split(
    X_clean, y, test_size=0.15, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42
)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# In[96]:


# 70% train, 15% validation, 15% test


# In[97]:


# if i keep the partially missing feature data, I will need to fill in those missing data using the median


# In[98]:


from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# In[99]:


# next steps: linear model and neural network to see how well the two models can predict band gap of a material, whether one can improve
# prediction better than the other
# before that tho, I will use a simple mean baseline to see the predictions before learning the features so I can compare 


# In[100]:


# feature selection: determine whether certain features are more useful for predicting band gap 
# build smaller neural networks by grouping features and increasing the size for each grouping to compare prediction errors to the full 141


# In[101]:


# Professor's notes: 
# tune the neural networks and the small neural networks
# overfitting due to small dataset and using the large nn might learn patterns specific to 
# training rather than patterns that generalize new materials


# In[102]:


# Use simple mean baseline to see the prediction (before learning features)

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_val)

baseline_mae = mean_absolute_error(y_val, baseline_predictions)
baseline_rmse = mean_squared_error(y_val, baseline_predictions) ** 0.5
baseline_r2 = r2_score(y_val, baseline_predictions)

print("Mean Baseline MAE:", baseline_mae)
print("Mean Baseline RMSE:", baseline_rmse)
print("Mean Baseline R2:", baseline_r2)


# In[103]:


# Use linear model to make predictions
from sklearn.linear_model import LinearRegression


# In[104]:


linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_val)


# In[105]:


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

linear_mae = mean_absolute_error(y_val, linear_predictions)

linear_rmse = mean_squared_error(y_val, linear_predictions) ** 0.5

linear_r2 = r2_score(y_val, linear_predictions)

print("Linear Regression MAE:", linear_mae)
print("Linear Regression RMSE:", linear_rmse)
print("Linear Regression R2:", linear_r2)


# In[106]:


# for neural network 

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor 


# In[107]:


# scaling data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# create neural network (small) due to possible overfitting
nn_model = MLPRegressor(
    hidden_layer_sizes = (16, 8), 
    activation = "relu",
    alpha=0.0001,
    max_iter = 1000, 
    random_state = 42
)

# train/predict neural network 
nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

# see predictions 
nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Small Neural Network MAE:", nn_mae)
print("Small Neural Network RMSE:", nn_rmse)
print("Small Neural Network R2:", nn_r2)


# In[108]:


# Tuning three different models (small and large neural networks)


# In[109]:


# very small neural network

nn_model = MLPRegressor(
    hidden_layer_sizes=(8,),
    activation="relu",
    alpha=0.0001,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Very Small NN MAE:", nn_mae)
print("Very Small NN RMSE:", nn_rmse)
print("Very Small NN R2:", nn_r2)


# In[110]:


# large neural network

nn_model = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    alpha=0.0001,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Large NN MAE:", nn_mae)
print("Large NN RMSE:", nn_rmse)
print("Large NN R2:", nn_r2)


# In[111]:


# very large neural network 

nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    alpha=0.0001,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Very large NN MAE:", nn_mae)
print("Very large NN RMSE:", nn_rmse)
print("Very large NN R2:", nn_r2)


# In[112]:


# Results show that the very large NN has the best RMSE and R2

results = [
    ["Mean Baseline", "-", "-", 0.6147, 1.0132, -0.0072],
    ["Linear Regression", "-", "-", 0.4362, 0.7170, 0.4957],
    ["Very Small NN", "(8,)", 0.0001, 0.3131, 0.5663, 0.6854],
    ["Small NN", "(16, 8)", 0.0001, 0.1966, 0.5378, 0.7162],
    ["Large NN", "(32, 16)", 0.0001, 0.2368, 0.5022, 0.7526],
    ["Very Large NN", "(64, 32)", 0.0001, 0.2349, 0.4897, 0.7648]
]

results_df = pd.DataFrame(
    results,
    columns=["Model", "Hidden Layer Size", "Alpha", "MAE", "RMSE", "R2"]
)

results_df


# In[113]:


# Tune regularization, see if stronger regularization improve performance of very large NN
# Increasing my alpha values 

nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    alpha=0.001,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Very large NN MAE:", nn_mae)
print("Very large NN RMSE:", nn_rmse)
print("Very large NN R2:", nn_r2)


# In[114]:


nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    alpha=0.01,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Very large NN MAE:", nn_mae)
print("Very large NN RMSE:", nn_rmse)
print("Very large NN R2:", nn_r2)


# In[115]:


nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    alpha=0.1,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Very large NN MAE:", nn_mae)
print("Very large NN RMSE:", nn_rmse)
print("Very large NN R2:", nn_r2)


# In[116]:


#tuning table comparison

results_df.loc[len(results_df)] = [
    "Very Large NN", "(64, 32)", 0.001, 0.2415, 0.4925, 0.7620
]

results_df.loc[len(results_df)] = [
    "Very Large NN", "(64, 32)", 0.01, 0.2305, 0.4724, 0.7810
]

results_df.loc[len(results_df)] = [
    "Very Large NN", "(64, 32)", 0.1, 0.2368, 0.5072, 0.7476
]

results_df


# In[117]:


# After tuning, I identified that alpha=0.01 was best, (64, 32) best based on RMSE and R2,
# (16, 8) best for validation MAE
# Check for overfitting using (64, 32) and alpha=0.01


# In[118]:


# Best large neural network
best_nn = MLPRegressor(
    hidden_layer_sizes=(64, 32), 
    activation="relu", 
    alpha=0.01, 
    max_iter=1000,
    random_state=42
)

# Train model
best_nn.fit(X_train_scaled, y_train)

# Training and validation predictions
train_predictions = best_nn.predict(X_train_scaled)
val_predictions = best_nn.predict(X_val_scaled)

train_mae = mean_absolute_error(y_train, train_predictions)
val_mae = mean_absolute_error(y_val, val_predictions)

print("Training MAE:", train_mae)
print("Validation MAE:", val_mae)


# The training MAE is much lower than the validation MAE meaning that the model predicted materials it learned more accurately and had larger errors when predicting materias it hadn't seen before. This model is a possible overfit. 

# In[119]:


# test small neural network that had lowest MAE

small_nn = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.0001,
    max_iter=1000,
    random_state=42
)

small_nn.fit(X_train_scaled, y_train)

small_train_predictions = small_nn.predict(X_train_scaled)
small_val_predictions = small_nn.predict(X_val_scaled)

small_train_mae = mean_absolute_error(y_train, small_train_predictions)
small_val_mae = mean_absolute_error(y_val, small_val_predictions)

print("Small NN Training MAE:", small_train_mae)
print("Small NN Validation MAE:", small_val_mae)


# In[120]:


# change regularization for small neural network

small_nn = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.001,
    max_iter=1000,
    random_state=42
)

small_nn.fit(X_train_scaled, y_train)

small_train_predictions = small_nn.predict(X_train_scaled)
small_val_predictions = small_nn.predict(X_val_scaled)

small_train_mae = mean_absolute_error(y_train, small_train_predictions)
small_val_mae = mean_absolute_error(y_val, small_val_predictions)

print("Small NN Training MAE:", small_train_mae)
print("Small NN Validation MAE:", small_val_mae)


# In[121]:


small_nn = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.01,
    max_iter=1000,
    random_state=42
)

small_nn.fit(X_train_scaled, y_train)

small_train_predictions = small_nn.predict(X_train_scaled)
small_val_predictions = small_nn.predict(X_val_scaled)

small_train_mae = mean_absolute_error(y_train, small_train_predictions)
small_val_mae = mean_absolute_error(y_val, small_val_predictions)

print("Small NN Training MAE:", small_train_mae)
print("Small NN Validation MAE:", small_val_mae)


# In[122]:


small_nn = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.1,
    max_iter=1000,
    random_state=42
)

small_nn.fit(X_train_scaled, y_train)

small_train_predictions = small_nn.predict(X_train_scaled)
small_val_predictions = small_nn.predict(X_val_scaled)

small_train_mae = mean_absolute_error(y_train, small_train_predictions)
small_val_mae = mean_absolute_error(y_val, small_val_predictions)

print("Small NN Training MAE:", small_train_mae)
print("Small NN Validation MAE:", small_val_mae)


# Choose alpha=0.001 for best small neural network (smallest validation error) and compare with best large neural network. 

# In[123]:


nn_model = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.001,
    max_iter=1000,
    random_state=42
)

nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_val_scaled)

nn_mae = mean_absolute_error(y_val, nn_predictions)
nn_rmse = mean_squared_error(y_val, nn_predictions) ** 0.5
nn_r2 = r2_score(y_val, nn_predictions)

print("Small NN MAE:", nn_mae)
print("Small NN RMSE:", nn_rmse)
print("Small NN R2:", nn_r2)


# In[133]:


# Table comparison

comparison = pd.DataFrame([
    ["Small NN", "(16, 8)", 0.001, 0.1935, 0.5231, 0.7315],
    ["Very Large NN", "(64, 32)", 0.01, 0.2305, 0.4724, 0.7810]
], columns=["Model", "Hidden Layer Size", "Alpha", "MAE", "RMSE", "R2"])

comparison


# Small NN Training MAE: 0.1225770865999303
# Small NN Validation MAE: 0.1934897807024683
# Difference: 0.0709
# 
# Very large NN Training MAE: 0.09558107183763957
# Very large NN Validation MAE: 0.23051346722897156 
# Difference: 0.1349
# 
# I will choose small neural network because of lower validation MAE due to the concerns of overfitting for the larger network for this small dataset. (Addressed overfitting by tuning)

# In[125]:


# Feature Selection: See if using certain features improves my prediction accuracy.

from sklearn.feature_selection import SelectKBest, f_regression

feature_counts = [141, 100, 50, 20, 10]

results = []

for k in feature_counts:

    # Top k features using training data
    selector = SelectKBest(score_func=f_regression, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)

    linear = LinearRegression()
    linear.fit(X_train_selected, y_train)
    linear_predictions = linear.predict(X_val_selected)

    results.append({
        "Model": "Linear Regression",
        "Number of Features": k,
        "MAE": mean_absolute_error(y_val, linear_predictions),
        "RMSE": mean_squared_error(y_val, linear_predictions) ** 0.5,
        "R2": r2_score(y_val, linear_predictions)
    })

    scaler = StandardScaler()
    X_train_scaled_selected = scaler.fit_transform(X_train_selected)
    X_val_scaled_selected = scaler.transform(X_val_selected)

    small_nn = MLPRegressor(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        alpha=0.001,
        max_iter=1000,
        random_state=42
    )

    small_nn.fit(X_train_scaled_selected, y_train)
    nn_predictions = small_nn.predict(X_val_scaled_selected)

    results.append({
        "Model": "Small NN",
        "Number of Features": k,
        "MAE": mean_absolute_error(y_val, nn_predictions),
        "RMSE": mean_squared_error(y_val, nn_predictions) ** 0.5,
        "R2": r2_score(y_val, nn_predictions)
    })

accuracy_results = pd.DataFrame(results)

accuracy_results.round(4)


# Both linear regression and small neural network performed best with 100 features. 

# In[126]:


# Plot to show visual of the relationship

import matplotlib.pyplot as plt

for model in accuracy_results["Model"].unique():
    subset = accuracy_results[accuracy_results["Model"] == model]
    plt.plot(
        subset["Number of Features"],
        subset["MAE"],
        marker="o",
        label=model
    )

plt.xlabel("Number of Features")
plt.ylabel("Validation MAE")
plt.title("Effect of Feature Selection on MAE")
plt.xticks([10, 20, 50, 100, 141])
plt.legend()
plt.grid(True)
plt.show()

for model in accuracy_results["Model"].unique():
    subset = accuracy_results[accuracy_results["Model"] == model]
    plt.plot(
        subset["Number of Features"],
        subset["R2"],
        marker="o",
        label=model
    )

plt.xlabel("Number of Features")
plt.ylabel("Validation R2")
plt.title("Effect of Feature Selection on R2")
plt.xticks([10, 20, 50, 100, 141])
plt.legend()
plt.grid(True)
plt.show()


# In[127]:


# Now look at the most important features

# Ranking all 141 features
feature_selector = SelectKBest(score_func=f_regression, k="all")
feature_selector.fit(X_train, y_train)

feature_ranking = pd.DataFrame({
    "Feature": X_clean.columns,
    "F-score": feature_selector.scores_
})

feature_ranking = feature_ranking.sort_values(
    by="F-score",
    ascending=False
)

feature_ranking.head(10)


# In[128]:


top_10 = feature_ranking.head(10).sort_values("F-score")

plt.figure(figsize=(10, 8))
plt.barh(top_10["Feature"], top_10["F-score"])

plt.xlabel("F-score")
plt.ylabel("Material Features")
plt.title("Top 10 Features Associated with Band Gap")

plt.tight_layout()
plt.show()


# In[134]:


# test data using the models: choose the 100 features and use small neural network

from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)
X_test_imp = imputer.transform(X_test)

selector = SelectKBest(score_func=f_regression, k=100)

X_train_100 = selector.fit_transform(X_train_imp, y_train)
X_val_100 = selector.transform(X_val_imp)
X_test_100 = selector.transform(X_test_imp)

# evaluate linear regression
linear = LinearRegression()
linear.fit(X_train_100, y_train)

linear_predictions = linear.predict(X_test_100)

print("Linear Regression Test Results")
print("MAE:", mean_absolute_error(y_test, linear_predictions))
print("RMSE:", mean_squared_error(y_test, linear_predictions) ** 0.5)
print("R²:", r2_score(y_test, linear_predictions))

# evaluate small neural network
scaler = StandardScaler()

X_train_100_scaled = scaler.fit_transform(X_train_100)
X_test_100_scaled = scaler.transform(X_test_100)

small_nn = MLPRegressor(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    alpha=0.001,
    max_iter=1000,
    random_state=42
)

small_nn.fit(X_train_100_scaled, y_train)

nn_predictions = small_nn.predict(X_test_100_scaled)

print("Small Neural Network Test Results")
print("MAE:", mean_absolute_error(y_test, nn_predictions))
print("RMSE:", mean_squared_error(y_test, nn_predictions) ** 0.5)
print("R²:", r2_score(y_test, nn_predictions))


# In[136]:


metrics = ["MAE", "RMSE", "R²"]

linear = [0.4648, 0.7717, 0.5727]
neural = [0.2069, 0.4813, 0.8338]

x = np.arange(len(metrics))
width = 0.35

plt.bar(x - width/2, linear, width, label="Linear Regression")
plt.bar(x + width/2, neural, width, label="Small Neural Network")

plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Test Performance Comparison")
plt.legend()
plt.show()


# In[130]:


# Plot predictions against actual values

# Linear Regression
y_pred_lr = linear_model.predict(X_test)

# Small Neural Network
y_pred_nn = nn_model.predict(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Linear Regression
axes[0].scatter(y_test, y_pred_lr, alpha=0.5)
axes[0].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)
axes[0].set_title("Linear Regression")
axes[0].set_xlabel("Actual Band Gap")
axes[0].set_ylabel("Predicted Band Gap")

# Small Neural Network
axes[1].scatter(y_test, y_pred_nn, alpha=0.5)
axes[1].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)
axes[1].set_title("Small Neural Network")
axes[1].set_xlabel("Actual Band Gap")
axes[1].set_ylabel("Predicted Band Gap")

plt.tight_layout()
plt.show()


# Predicted vs. actual band gap shows how closely the model's predictions match the actual band gap values. The linear regression models captures the predictions well for band gaps 0-3 but doesn't do a good job capturing the predictions for band gaps 3 and above. The small neural network captures the predictions more accurately for large band gaps showing that the relationship between features and band gap is more complex that requires a model complex enough to make those predictions.

# In[ ]:




