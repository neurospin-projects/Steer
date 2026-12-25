import numpy as np, torch      # noqa: E401
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import probe67 as P
r = np.random.default_rng(0); X = r.normal(size=(1500, 60)) * np.linspace(.2, 2, 60); w = r.normal(size=(2, 60)); y = ((w @ X.T + 3 * r.normal(size=(2, 1500)) - np.array([[0], [18]])) > 0).astype(int); A = torch.tensor(X).cuda(); W, b = P.logistic(A, torch.tensor(y).cuda(), tol=1e-8); s = (W @ A.T + b[..., None]).cpu().numpy()
print("positives", y.sum(1), "largest difference to scikit-learn (scores), per C:", [max(round(float(np.abs(LogisticRegression(C=c, class_weight="balanced", tol=1e-10, max_iter=5000).fit(X, y[t]).decision_function(X) - s[t, j]).max()), 5) for t in (0, 1)) for j, c in enumerate(P.CS)])
t = torch.tensor(s[:, 2]); print("AP", float(P.ap(torch.tensor(y), t)[1]), average_precision_score(y[1], s[1, 2]), "AUROC", float(P.auroc(torch.tensor(y), t)[1]), roc_auc_score(y[1], s[1, 2]))
