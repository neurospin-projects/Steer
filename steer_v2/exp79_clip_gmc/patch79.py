"""Runs an existing script with GMC (and the trained heads of CLIP = `shared`) added in memory; the files of the earlier experiments are not modified. Every replaced text must occur exactly once.
    python3 patch79.py <script.py> <its arguments>"""
import importlib.machinery as mach
import os
import sys

GMC = '''class GMCNet(nn.Module):
    """GMC, V1 form: joint embedding = L2-normalised linear map of the two normalised encoder outputs"""
    def __init__(self, encs, d):
        super().__init__(); self.e = nn.ModuleList(encs); self.fusion = nn.Linear(2 * d, d)

    def forward(self, x):
        o = torch.ones(1, device=x[0].device); h = [e(v) if "forward" in type(e).__dict__ else e.many(v, o, o)[0] for e, v in zip(self.e, x)]      # MM-IMDb encoder: only `many`; plain, so the adapter weights o are ignored
        return h[0], h[1], nn.functional.normalize(self.fusion(torch.cat(h, 1)), dim=-1)


'''
PATCH = {
    "base58": [
        ('METHODS = ("CoMM", "FactorCL", "SimCLR")', 'METHODS = ("CoMM", "FactorCL", "SimCLR", "GMC")'),
        ("def build(method, data, seed, dev):", GMC + "def build(method, data, seed, dev):"),
        ("    return nn.ModuleDict({k: m[k] for k in (", '    if method == "GMC":\n        return GMCNet(encs, N.D).to(dev)\n    return nn.ModuleDict({k: m[k] for k in ('),
        ("    for a in range(0, len(o), bs):", '    if method == "GMC" and hasattr(data, "fam"):      # pipelines F and C: the padding depends on the batch, same batches as pipe64.features\n        o = np.arange(len(o)); back, bs = torch.as_tensor(o, device=data.dev), data.B\n    for a in range(0, len(o), bs):'),
        ('        elif method == "FactorCL":\n            h = ', '        elif method == "GMC":\n            q = dict(zip(("h1", "h2", "cat"), net(x)))\n        elif method == "FactorCL":\n            h = '),
        ('if a.method == "SimCLR" else []', 'if a.method in ("SimCLR", "GMC") else []'),
        ('            if a.method == "SimCLR":\n', '            if a.method in ("SimCLR", "GMC"):\n'),
        ('            else:\n                l_ = sum(O.l_u(net[f"proj_u', '            elif a.method == "GMC":\n                from pareto_ssl.losses import gmc_loss; z = net(v[0]); l_ = gmc_loss(list(z[:2]), z[2], 0.1)\n            else:\n                l_ = sum(O.l_u(net[f"proj_u')],
    "train72": [('if c in ("CoMM", "FactorCL"):', 'if c in ("CoMM", "FactorCL", "GMC"):')],
    "eval67": [
        ('    import pipe67 as K\n    if name == "factorcl":', '''    import pipe67 as K
    if name == "GMC":
        import sys; K.install(a.root); sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp58_realdata_steer")); import base58 as B; net = B.build("GMC", D, 0, dev); net.load_state_dict(torch.load(os.path.join(a.root, "exp58", "runs", "mmimdb", f"GMC_s{seed}", "net.pth"), map_location=dev, weights_only=True)); net.eval()
        yield 0, run(lambda x, y: dict(zip(("h1", "h2", "cat"), net([x, y])))); return
    if name == "factorcl":'''),
        ('"factorcl": dict(enc=', '"GMC": dict(enc=("h1", "h2"), h1=("h1",), h2=("h2",), cat=("cat",), all=("h1", "h2", "cat")), "factorcl": dict(enc='),
        ('else ("enc", "heads")):', 'else ("enc", "cat") if name == "GMC" else ("enc", "heads")):')],
    "mm75": [('"SimCLR": (("h1", "h2"), ("u1", "u2"))}', '"SimCLR": (("h1", "h2"), ("u1", "u2")), "shared": (("h1", "h2"), ("r1", "r2")), "GMC": (("h1", "h2"), ("cat",))}')],
    "scores69mm": [('shared=("enc",)', 'shared=("enc",), GMC=("enc", "cat")')],
    "rep75": [('    if m == "FactorCL":\n        return R,', '    if m == "shared":\n        return R, ("h1", "h2"), ("r1", "r2"), ("H", "EH")\n    if m in ("FactorCL", "GMC"):\n        return R,')],
    "av75": [('B = {"FactorCL":', 'B = {"GMC": ("h1", "h2", "cat"), "shared": ("h1", "h2", "r1", "r2"), "FactorCL":')],
}


def source(name, path):
    s = open(path).read()
    for a, b in PATCH.get(name, ()):
        assert s.count(a) == 1, f"{name}: {s.count(a)} times: {a}"; s = s.replace(a, b)
    return s


class Loader(mach.SourceFileLoader):
    def get_code(self, name): return compile(source(name, self.path), self.path, "exec")


class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name not in PATCH: return None      # noqa: E701
        s = mach.PathFinder.find_spec(name, path)
        if s is not None: s.loader = Loader(name, s.origin)      # noqa: E701
        return s


if __name__ == "__main__":
    f = os.path.abspath(sys.argv[1]); sys.meta_path.insert(0, Finder); sys.argv = [f] + sys.argv[2:]; sys.path[0] = os.path.dirname(f); g = globals(); code = compile(source(os.path.basename(f)[:-3], f), f, "exec"); g.update(__file__=f); exec(code, g)
