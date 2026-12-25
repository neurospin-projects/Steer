"""The estimators of eval67.pool in fresh processes (loky) instead of forked ones: the forked pool deadlocked on the 7,680 columns of FactorCL. Same class, same arguments, same data."""
import warnings


def fit(A, y, X, t, c):
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return LogisticRegression(C=c, max_iter=100).fit(A, y[:, t]).predict(X)


def pool(FIT):
    def run(tasks, jobs):
        from joblib import Parallel, delayed
        return Parallel(jobs, backend="loky", max_nbytes="1M", mmap_mode="r")(delayed(fit)(*FIT[k], t, c) for k, t, c in tasks)
    return run
