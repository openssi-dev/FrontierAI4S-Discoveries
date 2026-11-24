"""Train the Wyckoff-sequence model from random initialisation on MP-20 train."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import dataset as D  # noqa: E402
import tokens as T  # noqa: E402
from model import WyckoffLM, type_mask_table  # noqa: E402


def batch_loss(model, batch, tmask, sigma_coord, sigma_lat, hard=False, want_props=False):
    toks, types, smooth = batch["toks"], batch["types"], batch["smooth"]
    inp, tgt = toks[:, :-1], toks[:, 1:]
    in_types, tgt_types, tgt_smooth = types[:, :-1], types[:, 1:], smooth[:, 1:]
    if want_props:
        # feed the complete sequence; the hidden state at the last real token carries the property head
        nxt = torch.cat([types[:, 1:], torch.full_like(types[:, :1], T.T_NONE)], dim=1)
        logits, h = model(toks, types, nxt, batch["sg"], return_hidden=True)
        logits = logits[:, :-1].float()
        last = (batch["length"] - 1).clamp(max=toks.shape[1] - 1)
        h_last = h[torch.arange(toks.shape[0], device=toks.device), last]
        batch["_prop_raw"] = model.prop(h_last).float()
    else:
        logits = model(inp, in_types, tgt_types, batch["sg"]).float()
    logits = logits + tmask[tgt_types]
    logp = F.log_softmax(logits, dim=-1)
    valid = tgt_types != T.T_NONE
    if hard:
        nll = -logp.gather(-1, tgt[..., None])[..., 0]
    else:
        idx, w = D.soft_targets(tgt, tgt_types, tgt_smooth, sigma_coord, sigma_lat)
        lp = logp.gather(-1, idx)
        nll = -(w * torch.where(w > 0, lp, torch.zeros_like(lp))).sum(-1)
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    return nll, valid, tgt_types


@torch.no_grad()
def evaluate(model, data, tmask, device, bs=1024):
    model.eval()
    total = 0.0
    per_type = torch.zeros(T.N_TYPES, device=device)
    cnt_type = torch.zeros(T.N_TYPES, device=device)
    prop_abs = torch.zeros(max(1, getattr(model, "n_prop", 0)), device=device)
    n = data["toks"].shape[0]
    for i in range(0, n, bs):
        batch = {k: v[i : i + bs].to(device) for k, v in data.items()}
        want = bool(getattr(model, "n_prop", 0)) and "props" in batch
        if want:
            maxlen = int(batch["length"].max())
            for k in ("toks", "types", "smooth"):
                batch[k] = batch[k][:, :maxlen]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            nll, valid, tt = batch_loss(model, batch, tmask, 0, 0, hard=True, want_props=want)
        if want:
            pred = batch["_prop_raw"] * model.prop_std + model.prop_mean
            prop_abs += (pred - batch["props"]).abs().sum(0)
        total += nll.sum().item()
        per_type.index_add_(0, tt.reshape(-1), nll.reshape(-1))
        cnt_type.index_add_(0, tt.reshape(-1), valid.reshape(-1).float())
    model.train()
    evaluate.prop_mae = (prop_abs / n).tolist()
    return total / n, (per_type / cnt_type.clamp_min(1)).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="/workspace/research/data/train_wy.pkl")
    p.add_argument("--val", default="/workspace/research/data/val_wy.pkl")
    p.add_argument("--out", required=True)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--sigma-coord", type=float, default=0.75)
    p.add_argument("--sigma-lat", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--elem-feat", type=int, default=0)
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--jit-coord", type=float, default=0.0)
    p.add_argument("--jit-len", type=float, default=0.0)
    p.add_argument("--jit-scale", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--prop-weight", type=float, default=0.0, help="weight of the property-regression loss")
    p.add_argument("--train-csv", default="/workspace/data/mp20/train.csv")
    p.add_argument("--nel-weights", default="", help='sampling weight by number of elements, e.g. "4:2,5:6,6:6"')
    p.add_argument("--hi-nel", type=int, default=5, help="also track val NLL of structures with >= this many elements")
    p.add_argument("--val-csv", default="/workspace/data/mp20/val.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    use_props = args.prop_weight > 0
    train = D.build(D.load(args.train), props=D.load_props(args.train_csv) if use_props else None)
    val = D.build(D.load(args.val), props=D.load_props(args.val_csv) if use_props else None)
    sg_hall = {}
    for rec in D.load(args.train):
        sg_hall[int(rec["sg"])] = int(rec["hall"])
    elements = sorted({int(o[1]) for rec in D.load(args.train) for o in rec["orbits"]})
    model = WyckoffLM(args.d_model, args.n_layer, args.n_head, args.dropout, bool(args.elem_feat),
                      n_prop=len(D.PROP_COLUMNS) if use_props else 0)
    if use_props:
        model.prop_mean.copy_(train["props"].mean(0))
        model.prop_std.copy_(train["props"].std(0))
    model = model.to(device)
    ema = None
    if args.ema > 0:
        import copy

        ema = copy.deepcopy(model)
        for q in ema.parameters():
            q.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params/1e6:.2f}M, train {train['toks'].shape[0]}, val {val['toks'].shape[0]}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "tok" not in n and "pos" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "tok" not in n and "pos" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98),
    )
    tmask = type_mask_table(device)
    n = train["toks"].shape[0]
    steps_per_epoch = n // args.bs
    total_steps = args.max_steps or args.epochs * steps_per_epoch
    train_dev = {k: v.to(device) for k, v in train.items()}
    meta = dict(
        model=model.config, sg_hall=sg_hall, elements=elements, args=vars(args), n_params=n_params,
    )
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    from safetensors.torch import save_file

    nel_train = (train["types"] == T.T_CN).sum(1)
    sample_w = None
    if args.nel_weights:
        table = {int(k): float(v) for k, v in (kv.split(":") for kv in args.nel_weights.split(","))}
        sample_w = torch.tensor([table.get(int(k), 1.0) for k in nel_train.tolist()], device=device)
        print("sampling weights by number of elements:", table, flush=True)
    hi = (val["types"] == T.T_CN).sum(1) >= args.hi_nel
    val_hi = {k: v[hi] for k, v in val.items()}
    best_hi = float("inf")
    step, best, t0 = 0, float("inf"), time.time()
    log = open(out / "log.jsonl", "a")
    done = False
    epoch = 0
    while not done:
        if sample_w is None:
            perm = torch.randperm(n, device=device)
        else:  # weighted draw with replacement (data sampling only; every example is still a train.csv structure)
            perm = torch.multinomial(sample_w, n, replacement=True)
        for i in range(steps_per_epoch):
            idx = perm[i * args.bs : (i + 1) * args.bs]
            batch = {k: v[idx] for k, v in train_dev.items()}
            maxlen = int(batch["length"].max())
            batch["toks"], batch["types"], batch["smooth"] = (
                batch["toks"][:, :maxlen], batch["types"][:, :maxlen], batch["smooth"][:, :maxlen],
            )
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * (
                0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))
            )
            for g in opt.param_groups:
                g["lr"] = lr
            if args.jit_coord > 0 or args.jit_len > 0 or args.jit_scale > 0:
                batch["toks"] = D.jitter(batch["toks"], batch["types"], batch["smooth"],
                                         args.jit_coord, args.jit_len, args.jit_scale)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                nll, valid, _ = batch_loss(model, batch, tmask, args.sigma_coord, args.sigma_lat,
                                           want_props=use_props)
            loss = nll.sum() / valid.sum()
            if use_props:
                target = (batch["props"] - model.prop_mean) / model.prop_std
                loss = loss + args.prop_weight * F.smooth_l1_loss(batch["_prop_raw"], target, beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if ema is not None:
                decay = min(args.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for q, w in zip(ema.parameters(), model.parameters()):
                        q.mul_(decay).add_(w.detach(), alpha=1 - decay)
            if step >= total_steps:
                done = True
                break
        epoch += 1
        if epoch % args.eval_every == 0 or done:
            vnll, per_type = evaluate(model, val, tmask, device)
            rec = dict(epoch=epoch, step=step, train_loss=loss.item(), val_nll=vnll, per_type=per_type,
                       time=time.time() - t0)
            msg = f"ep {epoch} step {step} loss {loss.item():.4f} val_nll {vnll:.3f}"
            if use_props:
                rec["prop_mae"] = evaluate.prop_mae
                msg += f" mae_ef {evaluate.prop_mae[0]:.4f}"
            if vnll < best:
                best = vnll
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                          str(out / "best.safetensors"))
            if ema is not None:
                enll, eper = evaluate(ema, val, tmask, device)
                rec.update(ema_val_nll=enll, ema_per_type=eper)
                msg += f" ema {enll:.3f}"
                if use_props:
                    rec["ema_prop_mae"] = evaluate.prop_mae
                    msg += f" ema_mae_ef {evaluate.prop_mae[0]:.4f}"
                if enll < best:
                    best = enll
                    save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()},
                              str(out / "best.safetensors"))
                hnll, _ = evaluate(ema, val_hi, tmask, device)
                rec.update(ema_val_nll_hi=hnll)
                msg += f" ema_hi {hnll:.2f}"
                if hnll < best_hi:
                    best_hi = hnll
                    save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()},
                              str(out / "best_hi.safetensors"))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(msg + f" t {time.time()-t0:.0f}s", flush=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                      str(out / "last.safetensors"))
    print(f"best val nll {best:.3f}")


if __name__ == "__main__":
    main()
