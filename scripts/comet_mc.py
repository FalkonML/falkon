import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

# Comet MC dataset:
# https://www.openml.org/search?type=data&status=active&id=23397
# Follow https://github.com/pratikrathore8/fast_krr/blob/main/experiments/download_data.py

data, target = fetch_openml(data_id=23397, return_X_y=True)
pd.to_pickle(data, os.path.join(directory, f"{dataset[0]}_data.pkl"))
pd.to_pickle(target, os.path.join(directory, f"{dataset[0]}_target.pkl"))
print(f"Downloaded {dataset} successfully")
