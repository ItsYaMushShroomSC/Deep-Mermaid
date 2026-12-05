"""Hungarian matching and losses for Part 1 (docs/plans/structured/005-part1-predictor.md, "Training").

Per decoder layer: match slots to gold entities, then existence, kind, attr,
label-cosine, relation and graph-attr losses. The label decoder (labels,
relation labels, free text) runs on the last layer only. Total loss = last
layer + ``aux_weight`` x each earlier layer + text + type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from deep_mermaid.config import Part1Config
from deep_mermaid.contracts import IGNORE_INDEX

# Every loss part the criterion can report. Some are absent from a batch (no matched slots or no
# labels), so averages are taken per part over the batches that had it.
PART_KEYS = ("exist", "kind", "attr", "has_label", "label_cos", "label_nce", "rel", "rel_attr", "rel_label_nce",
             "graph_attr", "text", "type")
SAME_LABEL_COS = 1 - 1e-4  # gold embeddings this close are the same label (they come from one table row)


def label_nce(pred: torch.Tensor, gold: torch.Tensor, tau: float) -> torch.Tensor:
    """Contrastive label loss: each row of ``pred`` must pick its own row of ``gold`` out of all rows.

    pred, gold: (E, H) L2-normalized, row i of pred matched to row i of gold. Rows of gold with the
    same label (repeated labels in a batch) all count as the right answer, so a label that appears
    twice is never pushed away from itself. Mean of -log p(own label).

    Computed in float32 with autocast off: under bf16 a label's similarity with itself can round
    below SAME_LABEL_COS, which would leave a row with no right answer and an infinite loss. Rows
    whose gold embedding is zero (label missing from the cache) are left out.
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred, gold = pred.float(), gold.float()
        ok = gold.norm(dim=-1) > 0.5
        if not bool(ok.any()):
            return pred.sum() * 0.0
        pred, gold = pred[ok], gold[ok]
        logits = pred @ gold.T / tau  # (E, E)
        pos = (gold @ gold.T) >= SAME_LABEL_COS
        pos |= torch.eye(len(gold), dtype=torch.bool, device=gold.device)  # always its own right answer
        return (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~pos, float("-inf")), -1)).mean()


@dataclass
class Match:
    """Slot <-> gold entity assignment for one layer, flattened over the batch."""

    batch: torch.Tensor  # (E,) example of each gold entity
    slot: torch.Tensor  # (E,) slot matched to each gold entity, in global gold-entity order


def match_cost(exist: torch.Tensor, kind_probs: torch.Tensor, cos: torch.Tensor | None,
               has_label: torch.Tensor, cfg: Part1Config) -> torch.Tensor:
    """(N, n) cost for one example. exist (N,) logits; kind_probs (N, n) = p(gold kind_j | slot i);
    cos (N, n) or None; has_label (n,) bool."""
    c = -cfg.cost_exist * torch.sigmoid(exist)[:, None] - cfg.cost_kind * kind_probs
    if cos is not None:
        c = c + cfg.cost_label * (1 - cos) * has_label[None].float()
    return c


@torch.no_grad()
def hungarian(so, batch, cfg: Part1Config) -> Match:
    counts = batch.ent_counts
    probs = so.kind.softmax(-1)  # (B, N, K)
    blocks, start = [], 0
    N = so.exist.shape[1]
    for b, n in enumerate(counts):
        if n > N:
            raise ValueError(f"example {b} has {n} entities but the model has only {N} slots")
        if n == 0:
            continue
        gold = slice(start, start + n)
        kp = probs[b][:, batch.ent_kind[gold]]  # (N, n)
        cos = None
        if batch.ent_label_emb is not None:
            cos = so.label_emb[b] @ batch.ent_label_emb[gold].to(so.label_emb).T
        blocks.append(match_cost(so.exist[b], kp, cos, batch.ent_has_label[gold], cfg).flatten())
        start += n
    flat = torch.cat(blocks).float().cpu().numpy() if blocks else np.zeros(0)
    slots, ex, pos = [], [], 0
    for b, n in enumerate(counts):
        if n == 0:
            continue
        cost = flat[pos: pos + N * n].reshape(N, n)
        pos += N * n
        rows, cols = linear_sum_assignment(cost)
        slot_of = np.empty(n, dtype=np.int64)
        slot_of[cols] = rows
        slots.append(slot_of)
        ex.append(np.full(n, b, dtype=np.int64))
    dev = so.exist.device
    if not slots:
        return Match(torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev))
    return Match(torch.from_numpy(np.concatenate(ex)).to(dev), torch.from_numpy(np.concatenate(slots)).to(dev))


def _ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
    """Mean CE over targets that aren't IGNORE_INDEX; None when there are none."""
    keep = target != IGNORE_INDEX
    if not bool(keep.any()):
        return None
    return F.cross_entropy(logits[keep], target[keep])


class Part1Criterion:
    def __init__(self, cfg: Part1Config):
        self.cfg = cfg

    def __call__(self, model, out, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        total = out.type_logits.new_zeros(())
        last = len(out.layers) - 1
        for l, so in enumerate(out.layers):
            m = hungarian(so, batch, cfg)
            parts, pair_vecs = self.slot_losses(model, so, batch, m)
            total = total + (1.0 if l == last else cfg.aux_weight) * sum(parts.values())
        text = self.text_loss(model, out, batch, m, pair_vecs)
        typ = F.cross_entropy(out.type_logits, batch.type_ids)
        total = total + cfg.w_text * text + cfg.w_type * typ
        # detached tensors, not floats: no CPU-GPU sync per step (the loop calls .item() at log time)
        logged = {k: v.detach() for k, v in parts.items()}
        logged.update(text=text.detach(), type=typ.detach())
        if "label_nce" in parts:  # still report the cosine (logged only, not in the loss) so runs compare
            sel = batch.ent_has_label
            pred = so.label_emb[m.batch[sel], m.slot[sel]].detach()
            logged["label_cos"] = (1 - (pred * batch.ent_label_emb[sel].to(pred)).sum(-1)).mean()
        return total, logged

    # ---------------------------------------------------------------- per layer

    def slot_losses(self, model, so, batch, m: Match) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Weighted slot losses for one layer, and the pair vectors of the gold relations."""
        cfg = self.cfg
        B, N = so.exist.shape
        zero = so.exist.new_zeros(())
        parts: dict[str, torch.Tensor] = {}

        # existence: matched slots are 1, the rest "no object"
        target = torch.zeros_like(so.exist)
        target[m.batch, m.slot] = 1.0
        w = torch.where(target > 0, 1.0, cfg.no_object_weight)
        parts["exist"] = cfg.w_exist * (F.binary_cross_entropy_with_logits(so.exist, target, weight=w,
                                                                           reduction="sum") / w.sum())

        if len(m.slot):
            parts["kind"] = cfg.w_kind * F.cross_entropy(so.kind[m.batch, m.slot], batch.ent_kind)
            attr = [x for n, lg in so.ent_attrs.items()
                    if (x := _ce(lg[m.batch, m.slot], batch.ent_attrs[n])) is not None]
            parts["attr"] = cfg.w_attr * sum(attr, zero)
            parts["has_label"] = cfg.w_has_label * F.binary_cross_entropy_with_logits(
                so.has_label[m.batch, m.slot], batch.ent_has_label.float())
            if batch.ent_label_emb is not None and bool(batch.ent_has_label.any()):
                sel = batch.ent_has_label
                pred = so.label_emb[m.batch[sel], m.slot[sel]]
                gold = batch.ent_label_emb[sel].to(pred)
                if cfg.label_loss == "nce":
                    parts["label_nce"] = cfg.w_label_cos * label_nce(pred, gold, cfg.label_tau)
                else:
                    parts["label_cos"] = cfg.w_label_cos * (1 - (pred * gold).sum(-1)).mean()

        if cfg.predict_relations:
            rel, rel_attr, rel_label, pair_vecs = self.relation_losses(model, so, batch, m)
            parts["rel"] = cfg.w_rel * rel
            parts["rel_attr"] = cfg.w_rel_attr * rel_attr
            if model.rel_label_emb_head is not None and batch.rel_label_emb is not None \
                    and bool(batch.rel_has_label.any()):
                sel = batch.rel_has_label
                pred = F.normalize(model.rel_label_emb_head(pair_vecs[sel]).float(), dim=-1)
                parts["rel_label_nce"] = cfg.w_rel_label * label_nce(pred, batch.rel_label_emb[sel], cfg.label_tau)
            parts["has_label"] = parts.get("has_label", zero) + cfg.w_has_label * rel_label
        else:  # ablation A3 (plan 008): entities only, no relation losses
            pair_vecs = so.q.new_zeros((0, so.q.shape[-1]))
        g = [x for n, lg in so.graph_attrs.items() if (x := _ce(lg, batch.graph_attrs[n])) is not None]
        parts["graph_attr"] = cfg.w_graph_attr * sum(g, zero)
        return parts, pair_vecs

    def relation_losses(self, model, so, batch, m: Match):
        """CE over every ordered pair of matched slots (diagonal included), none down-weighted.

        Pairs with an unmatched slot get no loss: at test those slots are dropped first.
        """
        dev = so.exist.device
        pb, pi, pj, tgt, rel_pos = [], [], [], [], []
        start, n_pairs = 0, 0
        rel_start = 0
        counts = batch.ent_counts
        none = 0
        for b, n in enumerate(counts):
            if n == 0:
                continue
            slot_of = m.slot[start: start + n]
            a = torch.arange(n, device=dev)
            src, dst = a.repeat_interleave(n), a.repeat(n)  # pair k = src*n + dst
            pb.append(torch.full((n * n,), b, device=dev))
            pi.append(slot_of[src])
            pj.append(slot_of[dst])
            t = torch.full((n * n,), none, dtype=torch.long, device=dev)
            r = (batch.rel_batch == b).nonzero().squeeze(-1)
            k = batch.rel_src[r] * n + batch.rel_tgt[r]
            t[k] = batch.rel_kind[r]
            tgt.append(t)
            rel_pos.append((r, n_pairs + k))
            start += n
            n_pairs += n * n
        zero = so.exist.new_zeros(())
        D = so.q.shape[-1]
        if not pb:
            return zero, zero, zero, so.q.new_zeros((0, D))
        pb, pi, pj, tgt = torch.cat(pb), torch.cat(pi), torch.cat(pj), torch.cat(tgt)
        pv = model.pair_vectors(so.q[pb, pi], so.q[pb, pj])
        logits = model.rel_kind_logits(pv, batch.type_ids[pb])
        w = torch.where(tgt == none, self.cfg.none_weight, 1.0)
        rel = (F.cross_entropy(logits, tgt, reduction="none") * w).sum() / w.sum()

        # gold relations, in global relation order
        R = batch.rel_kind.shape[0]
        order = torch.zeros(R, dtype=torch.long, device=dev)
        for r, pos in rel_pos:
            order[r] = pos
        rel_pv = pv[order]
        rel_attr, rel_label = zero, zero
        if R:
            for n, lg in model.rel_attr_logits(rel_pv, batch.type_ids[batch.rel_batch]).items():
                x = _ce(lg, batch.rel_attrs[n])
                if x is not None:
                    rel_attr = rel_attr + x
            rel_label = F.binary_cross_entropy_with_logits(model.rel_has_label_logits(rel_pv),
                                                           batch.rel_has_label.float())
        return rel, rel_attr, rel_label, rel_pv

    # ------------------------------------------------------------ last layer only

    def text_loss(self, model, out, batch, m: Match, rel_pv: torch.Tensor) -> torch.Tensor:
        """Token CE of every label and free-text field, averaged over all their tokens."""
        so, dec = out.final, model.label_decoder
        total, n_tok = so.exist.new_zeros(()), 0
        groups = []
        et = batch.ent_text
        if len(et):
            groups.append((so.q[m.batch[et.owner], m.slot[et.owner]], m.batch[et.owner], et))
        rt = batch.rel_text
        if len(rt) and self.cfg.predict_relations:
            groups.append((rel_pv[rt.owner], batch.rel_batch[rt.owner], rt))
        gt = batch.graph_text
        if len(gt):
            groups.append((so.graph_vec[gt.owner], gt.owner, gt))
        # Each row cross-attends to its own example's memory, so the decoder sees a (rows, 1+S, D)
        # copy. Chunks are checkpointed while training: only one chunk's activations (memory copy,
        # attention, vocab logits) exist at a time, and backward recomputes them.
        C = self.cfg.text_chunk
        for prefix, ex, tb in groups:
            for a in range(0, len(tb), C):
                sl = slice(a, a + C)
                args = (prefix[sl], tb.field[sl], tb.tokens_in[sl], tb.labels[sl], ex[sl])

                def chunk_loss(p, f, ti, lb, e):
                    return dec.token_loss_sum(p, f, ti, lb, out.memory[e], out.memory_mask[e])[0]

                if torch.is_grad_enabled() and model.training:
                    s = checkpoint(chunk_loss, *args, use_reentrant=False)
                else:
                    s = chunk_loss(*args)
                total, n_tok = total + s, n_tok + int((tb.labels[sl] != IGNORE_INDEX).sum())
        return total / max(n_tok, 1)
