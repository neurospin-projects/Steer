"""Exp94: runs an existing script with DeCUR, FOCAL and FOCALnoTemp added in memory, on top of the patches of Exp79 (CLIP, GMC). No earlier file is modified; every replaced text must occur exactly once.
    python3 patch94.py <script.py> <its arguments>"""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "exp79_clip_gmc")]; a_ = sys.argv[:]; import patch79 as Q      # noqa: E402,E702
NEW = ("DeCUR", "DeCURsep", "DeCUR50", "DeCUR90", "FOCAL", "FOCALnoTemp", "CrossSelf", "CrossSelf2h")
SEQ = '''def sequences(data):
    """runs of 4 consecutive segments of one video, in time order, as the sequences of FOCAL. The identifiers of MOSEI hold video, start, end; same rule of kept samples as the loaders"""
    import pickle
    d = pickle.load(open(D.data_path(data.ds), "rb"))["train"]; T = np.asarray(d["text"]); i = np.asarray(d["id"])[np.flatnonzero(T.reshape(len(T), -1).sum(1) != 0)]; v, t = i[:, 0].astype(str), i[:, 1].astype(float); assert len(v) == len(data.len["train"]) and (v == np.array([str(q) for q in data.group["train"]])).all(); ok = np.zeros(len(v), bool); ok[data.usable["train"]] = True
    return [q[np.argsort(t[q])] for q in (np.flatnonzero(ok & (v == n)) for n in np.unique(v)) if len(q) >= 4]


def sequence_batches(data, seed, epoch):
    """as many updates per epoch as the other methods; the offset of the runs changes with the epoch"""
    V = data.__dict__.get("_seq") or data.__dict__.setdefault("_seq", sequences(data)); g = np.random.default_rng(D.seed_of(seed, epoch, 94)); n, o = D.B // 4, []
    while len(o) < len(data.usable["train"]) // D.B:
        r = [q[s:s + 4] for q in V for s in range(g.integers(len(q) % 4 + 1), len(q) - 3, 4)]; r = [r[j] for j in g.permutation(len(r))]; o += [np.concatenate(r[j:j + n]) for j in range(0, len(r) - n + 1, n)]
    return o[:len(data.usable["train"]) // D.B]


'''
RAW = 'lambda e, v, k: e(v, normalise=False) if "forward" in type(e).__dict__ else e.many(v, torch.ones(1, device=v.device), torch.ones(1, device=v.device), False)[0]'
Q.PATCH["base58"] += [
    ('METHODS = ("CoMM", "FactorCL", "SimCLR", "GMC")', f'METHODS = ("CoMM", "FactorCL", "SimCLR", "GMC") + {NEW!r}; import loss94 as L94'),
    ("class GMCNet(nn.Module):", SEQ + "class GMCNet(nn.Module):"),
    ('    if method == "GMC":\n        return GMCNet', f'    if method in {NEW!r}:\n        return L94.Net(method, encs, N.D, {RAW}).to(dev)\n    if method == "GMC":\n        return GMCNet'),
    ('if method == "GMC" and hasattr(data, "fam"):', f'if method in {("GMC",) + NEW!r} and hasattr(data, "fam"):'),
    ('        elif method == "GMC":\n            q = ', f'        elif method in {NEW!r}:\n            q = net.represent(x); q = {{"h1": q["h1"], "h2": q["h2"], "cat": L94.small(q) if ("avmnist" in D.TASKS or getattr(data, "ds", "") == "mosei_multitask") and method[:5] == "DeCUR" else q["cat"]}}\n        elif method == "GMC":\n            q = '),
    ('if a.method in ("SimCLR", "GMC") else []', f'if a.method in {("SimCLR", "GMC") + NEW!r} else []'),
    ('for k in Z["train"]}', 'for k in Z["train"] if not (k == "cat" and a.method[:5] == "DeCUR")}'),      # monitoring only: 16,384 columns do not fit on AV-MNIST
    ('D.batches(data, a.sampling, a.seed, ep)[:', '(sequence_batches(data, a.seed, ep) if a.method == "FOCAL" else D.batches(data, a.sampling, a.seed, ep))[:'),
    ('            elif a.method == "GMC":\n', f'            elif a.method in {NEW!r}:\n                l_ = net.loss([x[1], x[2]])\n            elif a.method == "GMC":\n')]      # no clipping for DeCUR and FOCAL: the optimiser of the pipeline otherwise
Q.PATCH["train72"] = [(a, b.replace('"GMC")', '"GMC") + %r' % (NEW,))) for a, b in Q.PATCH["train72"]]
E = Q.PATCH["eval67"]; E[0] = (E[0][0], E[0][1].replace('if name == "GMC":', f'if name in {("GMC",) + NEW!r}:').replace('B.build("GMC", D, 0, dev)', "B.build(name, D, 0, dev)").replace('f"GMC_s{seed}"', 'f"{name}_s{seed}"').replace('lambda x, y: dict(zip(("h1", "h2", "cat"), net([x, y])))', 'lambda x, y: {k: v for k, v in net.represent([x, y]).items() if k in ("h1", "h2", "cat")} if hasattr(net, "represent") else dict(zip(("h1", "h2", "cat"), net([x, y])))'))
E[1] = (E[1][0], "".join(f'"{n}": dict(enc=("h1", "h2"), h1=("h1",), h2=("h2",), cat=("cat",)), ' for n in NEW) + E[1][1]); E[2] = (E[2][0], E[2][1].replace('name == "GMC"', f'name in {("GMC",) + NEW!r}'))
add = lambda key, i, old, f: Q.PATCH[key].__setitem__(i, (Q.PATCH[key][i][0], Q.PATCH[key][i][1].replace(old, "".join(f(n) for n in NEW) + old)))      # noqa: E731
add("mm75", 0, '"GMC": ((', lambda n: f'"{n}": (("h1", "h2"), ("cat",)), '); add("scores69mm", 0, 'GMC=("enc"', lambda n: f'{n}=("enc", "cat"), '); add("av75", 0, '"GMC": (', lambda n: f'"{n}": ("h1", "h2", "cat"), '); Q.PATCH["rep75"] = [(a, b.replace('("FactorCL", "GMC")', repr(("FactorCL", "GMC") + NEW))) for a, b in Q.PATCH["rep75"]]
# InfMasking: the path of CoMM everywhere (same blocks: each modality alone, joint output; same optimiser of the released configuration)
I = '("CoMM", "InfMasking")'
Q.PATCH["base58"] += [
    (f'METHODS = ("CoMM", "FactorCL", "SimCLR", "GMC") + {NEW!r}; import loss94 as L94', f'METHODS = ("CoMM", "FactorCL", "SimCLR", "GMC", "InfMasking") + {NEW!r}; import loss94 as L94; import inf94 as I94'),
    ('    if method == "CoMM":\n        return CoMMNet', '    if method == "InfMasking":\n        return I94.build(encs, N.D, "avmnist" if "avmnist" in D.TASKS else data.ds, getattr(sys.modules.get("pipe72"), "norm", None)).to(dev)\n    if method == "CoMM":\n        return CoMMNet'),
    ('        if method == "CoMM":\n            q = ', f'        if method in {I}:\n            q = '),
    ('(1e-3, 1e-2) if a.method == "CoMM" else', f'(1e-3, 1e-2) if a.method in {I} else'),
    ('            elif a.method == "FactorCL":\n                x4 = ', '            elif a.method == "InfMasking":\n                l_ = net.loss(*v, ep, EP)\n            elif a.method == "FactorCL":\n                x4 = ')]
Q.PATCH["train72"] = [(a, b.replace('"GMC")', '"GMC", "InfMasking")', 1)) for a, b in Q.PATCH["train72"]]
Q.PATCH["rep75"] += [('if a.family != "own" and m in ("CoMM", "FactorCL"):', 'if a.family != "own" and m in ("CoMM", "FactorCL", "InfMasking"):'), ("""f"{'comm' if m == 'CoMM' else 'factorcl_ssl'}_s{sd}\")""", """f"{dict(CoMM='comm', InfMasking='infmasking').get(m, 'factorcl_ssl')}_s{sd}\")"""), ('    if m == "CoMM":\n        w = ', f'    if m in {I}:\n        w = '), ('f"CoMM_s{sd}"', 'f"{m}_s{sd}"')]
Q.PATCH["eval69nn"] = [('OFF = {"F": ("FactorCL", "factorcl_ssl"), "C": ("CoMM", "comm")}.get(a.family)', 'OFF = {"F": ("FactorCL", "factorcl_ssl"), "C": ("InfMasking", "infmasking") if any(m[:3] == "Inf" for m in a.models or ()) else ("CoMM", "comm")}.get(a.family)')]
Q.PATCH["official_cells"] = [('"CoMM"; o = ', '"InfMasking"; o = '), ("""'comm'}_s{seed}""", """'infmasking'}_s{seed}"""), ('f"official__{name}@{seed}.npz"', 'f"exp58__{name}@{seed}.npz"'), ("for seed in (42, 43, 44):", 'for seed in (int(os.environ["SEED"]),):')]
# scikit-learn 1.6.1 keeps two copies of the data after each fit until the garbage collector runs: 24 GB per worker with the 16,384 columns of DeCUR, workers killed, pool waiting for ever. Same estimator, same predictions
Q.PATCH["eval67"] += [('return LogisticRegression(C=q[2], max_iter=100).fit(A, y[:, q[1]]).predict(E)', 'o = LogisticRegression(C=q[2], max_iter=100).fit(A, y[:, q[1]]).predict(E); import gc; gc.collect(); return o')]
# MM-IMDb: the released InfMasking entry point in the place of CoMM's (OFFICIAL_CODE holds its copy), command of run_scripts/MM_IMDb_run.sh
Q.PATCH["comm67"] = [('"+model=comm"', '"+model=infmasking", "optim.lr=1e-3", "model.model.loss_kwargs.temperature=0.2", "model.model.loss_kwargs.mask_lambda=0.5", "+model.model.encoder.mask_ratio=0.8", "+model.model.encoder.num_mask=4", "+model.model.loss_kwargs.weights=[1,1,1,1,5]"'), ('"comm", f"comm_s{a.seed}"', '"infmasking", f"infmasking_s{a.seed}"')]
Q.PATCH["eval67"] += [('os.path.join(a.root, "comm", f"comm_s{seed}", f"fusion_ep{epoch:03d}.pth"), map_location=dev, weights_only=True))', 'os.path.join(a.root, name.lower(), f"{name.lower()}_s{seed}", f"fusion_ep{epoch:03d}.pth"), map_location=dev, weights_only=True), strict=name == "comm") if name == "comm" else g.load_state_dict({k: v for k, v in torch.load(os.path.join(a.root, "infmasking", f"infmasking_s{seed}", f"fusion_ep{epoch:03d}.pth"), map_location=dev, weights_only=True).items() if k != "mask_tokens"})'),
    ('    if name == "comm":\n        yield 0, comm(max(int(f[9:12]) for f in os.listdir(os.path.join(a.root, "comm", f"comm_s{seed}"))', '    if name in ("comm", "InfMasking"):\n        yield 0, comm(max(int(f[9:12]) for f in os.listdir(os.path.join(a.root, name.lower(), f"{name.lower()}_s{seed}"))'),
    ('"comm": dict(fused=("fused",), h1=', '"InfMasking": dict(cat=("fused",), h1=("h1",), h2=("h2",), all=("fused", "h1", "h2")), "comm": dict(fused=("fused",), h1='),
    ('    if name == "comm":\n        last = ', '    if name == "InfMasking":      # the last epoch is the result; the others only show the choice of the released code (best validation macro-F1)\n        E_ = sorted(int(f[9:12]) for f in os.listdir(os.path.join(a.root, "infmasking", f"infmasking_s{seed}")) if f.startswith("fusion_ep"))\n        for e in [e for e in E_ if e == E_[-1] or e % 5 == 0 and not a.quick]:\n            put(f"{\'cat\' if e == E_[-1] else \'curve\'}|{e}", T(comm(e), ("fused",), True))\n    elif name == "comm":\n        last = '),
    ('main = "fused" if name == "comm" else', 'main = "fused" if name == "comm" else "cat" if name == "InfMasking" else')]
add1 = lambda key, i, old, new: Q.PATCH[key].__setitem__(i, (Q.PATCH[key][i][0], Q.PATCH[key][i][1].replace(old, new + old, 1)))      # noqa: E731
add1("mm75", 0, '"GMC": ((', '"InfMasking": (("fused",), ("p",)), '); add1("scores69mm", 0, 'GMC=("enc"', 'InfMasking=("cat",), ')
Q.PATCH["mm75"] += [('    if n == "comm":', '    if n in ("comm", "InfMasking"):'), ('os.path.join(a.root, "comm", f"comm_s{sd}", "head.pth")', 'os.path.join(a.root, n.lower(), f"{n.lower()}_s{sd}", "head.pth")')]
if __name__ == "__main__":
    f = os.path.abspath(a_[1]); sys.meta_path.insert(0, Q.Finder); sys.argv = [f] + a_[2:]; sys.path.insert(0, os.path.dirname(f)); g = globals(); code = compile(Q.source(os.path.basename(f)[:-3], f), f, "exec"); g.update(__file__=f); exec(code, g)
