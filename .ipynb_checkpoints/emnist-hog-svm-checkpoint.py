import numpy as np
import idx2numpy
import time
import pandas as pd
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
from joblib import Parallel, delayed

def load_idx_images_labels(img_path, lbl_path):
    X = idx2numpy.convert_from_file(img_path)  # (N,28,28)
    y = idx2numpy.convert_from_file(lbl_path)  # (N,)
    return X, y

def sample_balanced_from_arrays(X, y, samples_per_class=500, random_state=42):
    rng = np.random.RandomState(random_state)
    classes = np.unique(y)
    selected_idx = []
    for c in classes:
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=samples_per_class, replace=False)
        selected_idx.extend(chosen.tolist())
    rng.shuffle(selected_idx)
    sel_idx = np.array(selected_idx)
    return X[sel_idx], y[sel_idx]

def compute_hog_single(img, pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9):
    return hog(img, orientations=orientations,
               pixels_per_cell=pixels_per_cell,
               cells_per_block=cells_per_block,
               transform_sqrt=True, feature_vector=True)

def compute_hog_parallel(X_images, hog_params, n_jobs=1):
    func = lambda im: compute_hog_single(im, **hog_params)
    feats = Parallel(n_jobs=n_jobs)(delayed(func)(im) for im in X_images)
    return np.vstack(feats)

def evaluate_and_save(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    print("Accuracy:", acc)
    print(report)
    return cm, acc, report

def run_loocv(X, y, kernel='linear', C=1.0, gamma='scale', max_iter=10000):
    loo = LeaveOneOut()
    n = X.shape[0]
    preds = np.empty(n, dtype=int)
    start = time.time()
    for i, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        scaler = StandardScaler().fit(X_train)
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
        clf = LinearSVC(C=C, max_iter=max_iter) if kernel == 'linear' else SVC(kernel=kernel, C=C, gamma=gamma)
        clf.fit(X_train, y_train)
        preds[test_idx[0]] = clf.predict(X_test)[0]
        if (i+1) % 1000 == 0:
            print(f"{i+1}/{n} samples done ({time.time()-start:.0f}s)")
    print(f"LOOCV total time: {time.time()-start:.1f}s")
    return preds

def run_stratified_kfold(X, y, k=5, kernel='linear', C=1.0, gamma='scale', max_iter=10000):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    preds = np.empty_like(y)
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        scaler = StandardScaler().fit(X_train)
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
        clf = LinearSVC(C=C, max_iter=max_iter) if kernel == 'linear' else SVC(kernel=kernel, C=C, gamma=gamma)
        clf.fit(X_train, y_train)
        preds[test_idx] = clf.predict(X_test)
        print(f"Fold {fold}/{k} done.")
    return preds

data_dir = "dataset"
img_path = f"{data_dir}/emnist-letters-train-images-idx3-ubyte"
lbl_path = f"{data_dir}/emnist-letters-train-labels-idx1-ubyte"

print("Loading dataset...")
X_all, y_all = load_idx_images_labels(img_path, lbl_path)
print("Loaded:", X_all.shape, y_all.shape)

X_sample, y_sample = sample_balanced_from_arrays(X_all, y_all, samples_per_class=500)
print("Sampled:", X_sample.shape)

y_sample = np.array([y-1 for y in y_sample])

hog_params = dict(pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9)
print("Computing HOG features...")
X_hog = compute_hog_parallel(X_sample, hog_params, n_jobs=-1)
print("Feature shape:", X_hog.shape)


fast_mode = True

if fast_mode:
    print("Using StratifiedKFold (5-fold)...")
    y_pred = run_stratified_kfold(X_hog, y_sample, k=5, kernel='linear', C=1.0)
else:
    print("Using LOOCV (slow)...")
    y_pred = run_loocv(X_hog, y_sample, kernel='linear', C=1.0)

# Evaluasi hasil
cm, acc, report = evaluate_and_save(y_sample, y_pred)
