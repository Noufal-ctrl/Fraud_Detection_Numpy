import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=42):
    rng=np.random.default_rng(random_state)
    indices=rng.permutation(len(X))
    #split_index=int(0.8*len(x)) 
    split_index = int(len(X) * (1 - test_size))

    train_indices=indices[:split_index]
    test_indices=indices[split_index:]

    X_train = X[train_indices].copy()
    X_test = X[test_indices].copy()

    y_train = y[train_indices].copy()
    y_test = y[test_indices].copy()

    return X_train,X_test,y_train,y_test

def handle_missing_values(X_train,X_test):
    medians=np.nanmedian(X_train,axis=0)

    train_rows,train_cols=np.where(np.isnan(X_train))
    X_train[train_rows,train_cols]=medians[train_cols]

    test_rows,test_cols=np.where(np.isnan(X_test))
    X_test[test_rows,test_cols]=medians[test_cols]

    return X_train, X_test, medians
    
def standardize(X_train, X_test):
    mean=np.mean(X_train,axis=0)
    std=np.std(X_train,axis=0)
    std[std==0]=1

    X_train_scaled=(X_train-mean)/std
    X_test_scaled=(X_test-mean)/std

    return X_train_scaled,X_test_scaled,mean,std
