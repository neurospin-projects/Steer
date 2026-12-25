"""equality with the released code: encoder = CoMM's FusionTransformer on one modality; learning rate = the released schedule; adapters in one pass = one preference at a time; decay groups"""
import torch, warnings      # noqa: E401
import pipe67 as P
P.M.official(); from models.mmfusion import FusionTransformer; from utils import LinearWarmupCosineAnnealingLR      # noqa: E402,E702
torch.manual_seed(0); f = FusionTransformer(768, 8, 1).cuda().eval(); e = P.Encoder().cuda().eval(); b = f.resblocks[0]; iw, ib = b.attn.in_proj_weight.chunk(3), b.attn.in_proj_bias.chunk(3)
with torch.no_grad():
    print("spread of the starting weights, ours / released:", [(n, round(float(getattr(e, n).linear.weight.std()), 4), round(float(w.std()), 4)) for n, w in zip(P.MAPS, (*iw, b.attn.out_proj.weight, b.mlp.c_fc.weight, b.mlp.c_proj.weight))], "class token", round(float(e.cls.std()), 2), round(float(f.cls_token.std()), 2), "bias o", float(b.attn.out_proj.bias.abs().max()), float(b.attn.in_proj_bias.abs().max()))
    [getattr(e, n).linear.weight.copy_(w) for n, w in zip("qkv", iw)]; [getattr(e, n).linear.bias.copy_(w) for n, w in zip("qkv", ib)]; e.cls.copy_(f.cls_token)
    for n, l in dict(o=b.attn.out_proj, fc=b.mlp.c_fc, proj=b.mlp.c_proj).items(): getattr(e, n).linear.load_state_dict(l.state_dict())      # noqa: E701
    for n, l in dict(ln1=b.ln_1, ln2=b.ln_2, norm=f.norm).items(): getattr(e, n).load_state_dict(l.state_dict())      # noqa: E701
    x = torch.randn(16, 40, 768).cuda(); m = torch.arange(40).cuda()[None] < torch.randint(3, 41, (16, 1)).cuda(); z = P.M.with_mask(x, m); one = torch.ones(1).cuda(); r = f([x], key_padding_mask=[~m]); print("largest difference to the released block", float((e.many(z, one, one, False)[0] - r).abs().max()), "scale", float(r.abs().mean()))
    for n in P.MAPS: q = getattr(e, n); q.A_r.normal_(0, .02); q.A_u.normal_(0, .02); q.B_r.normal_(0, .05); q.B_u.normal_(0, .05)      # noqa: E701,E702
    L = [(1, 0, 0), (0, 1, 0), (.5, .25, .25), (1 / 3, 1 / 3, 1 / 3)]; a = P.encode_many({"enc_m1": e}, 1, z, L); ref = []
    for l in L:                                                      # merged weights in the released class
        g = FusionTransformer(768, 8, 1).cuda().eval(); g.load_state_dict(f.state_dict()); c = g.resblocks[0]; d = {n: getattr(e, n).scale * (l[0] * getattr(e, n).A_r @ getattr(e, n).B_r + l[1] * getattr(e, n).A_u @ getattr(e, n).B_u) for n in P.MAPS}; c.attn.in_proj_weight += torch.cat([d["q"], d["k"], d["v"]]); c.attn.out_proj.weight += d["o"]; c.mlp.c_fc.weight += d["fc"]; c.mlp.c_proj.weight += d["proj"]; ref.append(torch.nn.functional.normalize(g([x], key_padding_mask=[~m]), dim=-1))
    print("four preferences in one pass against merged weights: largest difference", float((a - torch.stack(ref)).abs().max()), "| the preferences differ by", float((a[0] - a[1]).norm(dim=-1).mean()))
p = torch.nn.Parameter(torch.zeros(2, 2)); o = torch.optim.SGD([p], lr=1e-4); warnings.simplefilter("ignore"); s = LinearWarmupCosineAnnealingLR(o, warmup_epochs=10, max_epochs=100, warmup_start_lr=1e-6, eta_min=1e-6); d = 0
for k in range(100): d = max(d, abs(o.param_groups[0]["lr"] - P.lr_at(k))); o.step(); s.step()      # noqa: E701,E702
print("largest difference of the learning rate over 100 epochs", d); n = lambda q: sum(v.numel() for v in q.parameters() if v.requires_grad); H = P.N.ProjectionHead(768, 128)      # noqa: E731
print("trainable parameters: one encoder, plain", n(P.Encoder(plain=True)), "with adapters", n(P.Encoder()), "| one head", n(H), "| P", 2 * n(P.Encoder(plain=True)) + 4 * n(H), "| A1, 54E", 2 * n(P.Encoder()) + 4 * n(H), "| CoMM fusion", n(f), "+ projection", 768 * 512 + 512 + 512 * 512 + 512 + 512 * 256 + 256 + 4 * 512)
