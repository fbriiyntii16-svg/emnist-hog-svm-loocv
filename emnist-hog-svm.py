import os
import argparse
import time
import numpy as np
import idx2numpy
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
from joblib import Parallel, delayed
import pandas as pd

def load_idx_images_labels(img_path, lbl_path):
    X = idx2numpy.convert_from_file(img_path)  # shape (N,28,28)
    y = idx2numpy.convert_from_file(lbl_path)  # shape (N,)
    return X, y

def sample_balanced_from_arrays(X, y, samples_per_class=500, random_state=42):
    rng = np.random.RandomState(random_state)
    classes = np.unique(y)
    selected_idx = []
    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) < samples_per_class:
            raise ValueError(f"Kelas {c} punya {len(idx)} sampel (<{samples_per_class})")
        chosen = rng.choice(idx, size=samples_per_class, replace=False)
        selected_idx.extend(chosen.tolist())
    rng.shuffle(selected_idx)
    sel_idx = np.array(selected_idx)
    return X[sel_idx], y[sel_idx]

def prep_image(img):
    return img.astype('uint8')

def compute_hog_single(img, pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9):
    return hog(img,
               orientations=orientations,
               pixels_per_cell=pixels_per_cell,
               cells_per_block=cells_per_block,
               transform_sqrt=True,
               feature_vector=True)

def compute_hog_parallel(X_images, hog_params, n_jobs=1):
    func = lambda im: compute_hog_single(im, **hog_params)
    if n_jobs == 1:
        feats = [func(im) for im in X_images]
    else:
        feats = Parallel(n_jobs=n_jobs)(delayed(func)(im) for im in X_images)
    return np.vstack(feats)

def run_loocv(X, y, svm_kernel='linear', svm_C=1.0, svm_gamma='scale', scaler_fold=True, max_iter=10000, verbose=True):
    loo = LeaveOneOut()
    n = X.shape[0]
    preds = np.empty(n, dtype=int)
    start = time.time()
    use_linear = (svm_kernel == 'linear')

    i = 0
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        if scaler_fold:
            scaler = StandardScaler().fit(X_train)
            X_train = scaler.transform(X_train)
            X_test = scaler.transform(X_test)
        if use_linear:
            clf = LinearSVC(C=svm_C, max_iter=max_iter)
        else:
            clf = SVC(kernel=svm_kernel, C=svm_C, gamma=svm_gamma)
        clf.fit(X_train, y_train)
        preds[test_idx[0]] = clf.predict(X_test)[0]
        i += 1
        if verbose and i % 1000 == 0:
            print(f"LOOCV processed {i}/{n} - elapsed {time.time()-start:.0f}s")
    if verbose:
        print("LOOCV total time: {:.0f}s".format(time.time() - start))
    return preds

def run_stratified_kfold(X, y, k=5, svm_kernel='linear', svm_C=1.0, svm_gamma='scale', scaler_fold=True, max_iter=10000, verbose=True):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    preds = np.empty_like(y)
    start = time.time()
    use_linear = (svm_kernel == 'linear')
    fold = 0
    for train_idx, test_idx in skf.split(X, y):
        fold += 1
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        if scaler_fold:
            scaler = StandardScaler().fit(X_train)
            X_train = scaler.transform(X_train)
            X_test = scaler.transform(X_test)
        if use_linear:
            clf = LinearSVC(C=svm_C, max_iter=max_iter)
        else:
            clf = SVC(kernel=svm_kernel, C=svm_C, gamma=svm_gamma)
        clf.fit(X_train, y_train)
        preds[test_idx] = clf.predict(X_test)
        if verbose:
            print(f"Completed fold {fold}/{k}")
    if verbose:
        print("StratifiedKFold total time: {:.0f}s".format(time.time() - start))
    return preds

def evaluate_and_save(y_true, y_pred, out_prefix="results"):
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prf = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    # Save
    pd.DataFrame(cm).to_csv(f"{out_prefix}_confusion_matrix.csv", index=False)
    with open(f"{out_prefix}_classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc:.6f}\n\n")
        f.write(report)
    np.save(f"{out_prefix}_y_true.npy", y_true)
    np.save(f"{out_prefix}_y_pred.npy", y_pred)
    print("Saved results to files.")
    print("Accuracy:", acc)
    print(report)
    return cm, acc, prf

def main(args):
    # 1 load
    img_path = os.path.join(args.data_dir, args.images_file)
    lbl_path = os.path.join(args.data_dir, args.labels_file)
    print("Loading images and labels...")
    X_all, y_all = load_idx_images_labels(img_path, lbl_path)
    print("Loaded shapes:", X_all.shape, y_all.shape)

    # 2 sample balanced
    print(f"Sampling {args.samples_per_class} per class...")
    X_sampled, y_sampled = sample_balanced_from_arrays(X_all, y_all, samples_per_class=args.samples_per_class, random_state=args.random_state)
    print("Sampled shapes:", X_sampled.shape, y_sampled.shape)

    # Map labels to 0..25 (in case labels are 1..26)
    unique = np.unique(y_sampled)
    mapping = {lab: i for i, lab in enumerate(sorted(unique))}
    y_mapped = np.array([mapping[v] for v in y_sampled], dtype=int)

    # 3 prep images and HOG
    print("Preparing images and computing HOG features...")
    X_prepared = [prep_image(im) for im in X_sampled]
    hog_params = {"pixels_per_cell": (args.px, args.px), "cells_per_block": (args.cb, args.cb), "orientations": args.orient}
    print("HOG params:", hog_params)
    X_hog = compute_hog_parallel(X_prepared, hog_params, n_jobs=args.n_jobs)
    print("HOG shape:", X_hog.shape)

    # Optional global scaling (we still scale in-fold)
    scaler_global = StandardScaler()
    X_hog = scaler_global.fit_transform(X_hog)

    # 4) Train & Eval
    if args.fast_mode:
        print("Running faster StratifiedKFold k=", args.k_folds)
        y_pred = run_stratified_kfold(X_hog, y_mapped, k=args.k_folds, svm_kernel=args.kernel, svm_C=args.C, svm_gamma=args.gamma, scaler_fold=True, max_iter=args.max_iter, verbose=True)
    else:
        print("Running LOOCV on", X_hog.shape[0], "samples (this will be slow)...")
        y_pred = run_loocv(X_hog, y_mapped, svm_kernel=args.kernel, svm_C=args.C, svm_gamma=args.gamma, scaler_fold=True, max_iter=args.max_iter, verbose=True)

    # 5) Evaluate
    evaluate_and_save(y_mapped, y_pred, out_prefix=args.out_prefix)
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset", help="folder containing idx files")
    parser.add_argument("--images_file", type=str, default="emnist-letters-train-images-idx3-ubyte")
    parser.add_argument("--labels_file", type=str, default="emnist-letters-train-labels-idx1-ubyte")
    parser.add_argument("--samples_per_class", type=int, default=500)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--px", type=int, default=8, help="pixels_per_cell")
    parser.add_argument("--cb", type=int, default=2, help="cells_per_block")
    parser.add_argument("--orient", type=int, default=9, help="orientations")
    parser.add_argument("--n_jobs", type=int, default=1, help="jobs for HOG")
    parser.add_argument("--kernel", type=str, default="linear", choices=["linear","rbf"])
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--gamma", type=str, default="scale")
    parser.add_argument("--max_iter", type=int, default=10000)
    parser.add_argument("--fast_mode", action="store_true", help="use StratifiedKFold (faster) instead of LOOCV")
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--out_prefix", type=str, default="results")
    args = parser.parse_args()
    main(args)
