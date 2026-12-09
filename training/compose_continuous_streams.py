"""
Continuous Co-Articulation Stream Composer for SETU-Graph v3.

Builds unified CTC vocabulary (no Hindi Vowels, zero colliding dynamic exclusions)
and composes leak-free continuous multi-sign streams joining static letters, numerals,
dynamic words, real fingerspelling videos, and real no-sign resting clips using
quintic minimum-jerk trajectories and real-dt velocities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    GRAPH_V3_GLOBAL_DIM,
    GRAPH_V3_NODE_DIM,
    GRAPH_V3_NUM_NODES,
    fill_sequence_velocities,
    legacy_126d_to_graph_v3,
    legacy_seq_to_graph_v3,
    pack_graph_v3_flat,
    unpack_graph_v3_flat,
)

STATIC_ALPHA_26: Tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(26))
STATIC_NUM_10: Tuple[str, ...] = tuple(str(d) for d in range(10))

# Canonical Amrita 49 dynamic words (all 17 previously excluded colliding classes restored)
DEFAULT_DYNAMIC_49: Tuple[str, ...] = (
    "afternoon", "angry", "bad", "bird", "black", "boy", "brother", "cat", "cow",
    "dog", "drinking", "eat", "evening", "father", "fish", "friend", "girl", "good",
    "good_morning", "grey", "hand", "hello", "help", "monsoon", "mother", "music",
    "name", "night", "nose", "power", "ring", "sit", "sleep", "sorry", "stand",
    "stop", "student", "study", "teacher", "teeth", "thank_you", "today", "tomorrow",
    "umbrella", "welcome", "work", "write", "yesterday", "you_are_perfect",
)

# Boundary auxiliary head classes: 0 = Rest/Transition/NoSign, 1 = StaticHold, 2 = DynamicStroke
STATE_REST_TRANSITION: int = 0
STATE_STATIC_HOLD: int = 1
STATE_DYNAMIC_STROKE: int = 2

GRAPH_V3_DIR = Path("data/processed/archive/graph_v3")


def build_unified_vocab(extra_dynamic_words: Sequence[str] = ()) -> Tuple[Tuple[str, ...], Dict[str, int]]:
    """
    Constructs canonical CTC vocabulary starting with `<blank>` at index 0:
    0: <blank>, 1..26: A-Z, 27..36: 0-9, 37..: sorted dynamic words (`no_sign` -> `<blank>`).
    """
    dyn_set = set(DEFAULT_DYNAMIC_49) | {w.strip().lower() for w in extra_dynamic_words if w.strip()}
    dyn_set.discard("no_sign")
    dyn_set.discard("<blank>")
    vocab = ("<blank>",) + STATIC_ALPHA_26 + STATIC_NUM_10 + tuple(sorted(dyn_set))
    return vocab, {tok: idx for idx, tok in enumerate(vocab)}


def min_jerk_transition(frame_a: np.ndarray, frame_b: np.ndarray, n_steps: int) -> np.ndarray:
    """
    Synthesizes smooth `n_steps` co-articulation transition frames between two flat (648,) states
    using quintic minimum-jerk curve s(t) = 10t^3 - 15t^4 + 6t^5.
    """
    if n_steps <= 0:
        return np.zeros((0, GRAPH_V3_FLAT_DIM), dtype=np.float32)

    na, ga = unpack_graph_v3_flat(frame_a)
    nb, gb = unpack_graph_v3_flat(frame_b)

    tau = np.linspace(1.0 / (n_steps + 1), n_steps / (n_steps + 1), n_steps, dtype=np.float32)
    s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)  # (K,)

    # Interpolate node coords (pos_torso, pos_local, bone_dir); velocity filled after stitch
    nodes_t = (1.0 - s[:, None, None]) * na[None, :, :] + s[:, None, None] * nb[None, :, :]
    g_t = (1.0 - s[:, None]) * ga[None, :] + s[:, None] * gb[None, :]

    # Keep binary flags clean during blend
    g_t[:, 68:72] = np.where((ga[68:72][None, :] > 0.5) | (gb[68:72][None, :] > 0.5), 1.0, 0.0)
    # Re-normalize SO(3) palm basis vectors when present
    for sl in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(15, 18)):
        norms = np.linalg.norm(g_t[:, sl], axis=-1, keepdims=True)
        valid = norms[:, 0] > 1e-3
        g_t[valid, sl] = g_t[valid, sl] / norms[valid]

    return pack_graph_v3_flat(nodes_t, g_t)


def temporal_resample_flat(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resamples a `(T, 648)` sequence to `target_len` while keeping flags discrete."""
    T = len(seq)
    if T == 0 or target_len <= 0:
        return np.zeros((max(0, target_len), GRAPH_V3_FLAT_DIM), dtype=np.float32)
    if T == 1:
        return np.repeat(seq, target_len, axis=0)
    if T == target_len:
        return seq.copy()

    nodes, gvec = unpack_graph_v3_flat(seq)
    idx_f = np.linspace(0.0, float(T - 1), target_len)
    lo = np.floor(idx_f).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (idx_f - lo).astype(np.float32)

    nodes_out = (1.0 - w[:, None, None]) * nodes[lo] + w[:, None, None] * nodes[hi]
    g_out = (1.0 - w[:, None]) * gvec[lo] + w[:, None] * gvec[hi]
    g_out[:, 68:72] = np.where(gvec[np.round(idx_f).astype(np.int64), 68:72] > 0.5, 1.0, 0.0)
    return pack_graph_v3_flat(nodes_out, g_out)


@dataclass
class SignClipPool:
    static_by_split_tok: Dict[str, Dict[str, np.ndarray]]     # split -> tok -> (N, 648)
    dynamic_by_split_tok: Dict[str, Dict[str, List[Tuple[np.ndarray, float]]]]  # split -> tok -> [(T, 648), dt]
    no_sign_by_split: Dict[str, List[Tuple[np.ndarray, float]]]
    fs_by_split: Dict[str, List[Tuple[np.ndarray, float, str]]]  # continuous fingerspelling clips
    vocab: Tuple[str, ...]
    token_to_id: Dict[str, int]


def _canonicalize_split(sp: str) -> str:
    s = str(sp).strip().lower()
    if s.startswith("tr"):
        return "train"
    if s.startswith("va"):
        return "val"
    if s.startswith("te"):
        return "test"
    return "train"


def load_unified_clip_pool(
    graph_dir: Path = GRAPH_V3_DIR,
    legacy_dir: Path = Path("data/processed"),
    include_legacy_static: bool = True,
) -> SignClipPool:
    """Loads unrotated Graph v3 caches and optional legacy caches cleanly segmented by split."""
    static_pool: Dict[str, Dict[str, List[np.ndarray]]] = {"train": {}, "val": {}, "test": {}}
    dyn_pool: Dict[str, Dict[str, List[Tuple[np.ndarray, float]]]] = {"train": {}, "val": {}, "test": {}}
    no_sign_pool: Dict[str, List[Tuple[np.ndarray, float]]] = {"train": [], "val": [], "test": []}
    fs_pool: Dict[str, List[Tuple[np.ndarray, float, str]]] = {"train": [], "val": [], "test": []}
    extra_dyn_words: List[str] = []

    def _add_static_npz(path: Path) -> None:
        if not path.exists():
            return
        d = np.load(path, allow_pickle=True)
        classes = [str(c).upper() for c in d["classes"].tolist()]
        flat = pack_graph_v3_flat(d["nodes"], d["gvec"])
        ys = d["y"].tolist()
        sps = [_canonicalize_split(s) for s in d["splits"].tolist()]
        for sp in ("train", "val", "test"):
            sp_mask = np.asarray([x == sp for x in sps], dtype=bool)
            for yi, cls in enumerate(classes):
                m = sp_mask & (np.asarray(ys) == yi)
                if np.any(m):
                    static_pool[sp].setdefault(cls, []).append(flat[m])

    _add_static_npz(graph_dir / "static_unrotated_36class.npz")
    _add_static_npz(graph_dir / "realsign_unrotated_26class.npz")
    _add_static_npz(graph_dir / "setu_custom_graph_v3.npz")

    if include_legacy_static:
        for fname in ("static/hf_isl_alphabet_126d.npz", "static/realsign_126d.npz"):
            p = legacy_dir / fname
            if not p.exists():
                continue
            d = np.load(p, allow_pickle=True)
            classes = [str(c).upper() for c in d["classes"].tolist()]
            n126, g126 = legacy_126d_to_graph_v3(d["X"])
            flat = pack_graph_v3_flat(n126, g126)
            ys = d["y"].tolist()
            sps = np.asarray([_canonicalize_split(s) for s in d["splits"].tolist()])
            for sp in ("train", "val", "test"):
                for yi, cls in enumerate(classes):
                    m = (sps == sp) & (np.asarray(ys) == yi)
                    if np.any(m):
                        # Keep balanced slice of legacy rotated samples so unrotated samples dominate
                        arr = flat[m]
                        if len(arr) > 400:
                            arr = arr[:: max(1, len(arr) // 400)][:400]
                        static_pool[sp].setdefault(cls, []).append(arr)

    # Dynamic raw Amrita + real_no_sign
    amr_path = graph_dir / "amrita_raw_49class_graph_v3.npz"
    if amr_path.exists():
        d = np.load(amr_path, allow_pickle=True)
        classes = [str(c).lower() for c in d["classes"].tolist()]
        flat_all = d["flat"]
        offsets = d["offsets"]
        dts = d["dt"]
        ys = d["y"].tolist()
        sps = [_canonicalize_split(s) for s in d["splits"].tolist()]
        for i in range(len(ys)):
            seg = flat_all[offsets[i] : offsets[i + 1]]
            cname = classes[ys[i]]
            sp = sps[i]
            if cname == "no_sign":
                no_sign_pool[sp].append((seg, float(dts[i])))
            else:
                extra_dyn_words.append(cname)
                dyn_pool[sp].setdefault(cname, []).append((seg, float(dts[i])))

    # Legacy no_sign / custom / include sequences (158/164-D) -> converted cleanly to Graph v3
    for p in sorted(legacy_dir.glob("*no_sign*.npz")):
        d = np.load(p, allow_pickle=True)
        feat = d["features"] if "features" in d.files else d["X"]
        ns, gs = legacy_seq_to_graph_v3(feat)
        sp = "val" if "02_" in p.name or "lap_resting" in p.name else ("test" if "03_" in p.name or "face_touch" in p.name else "train")
        no_sign_pool[sp].append((pack_graph_v3_flat(ns, gs), 1.0 / 30.0))

    for p in sorted(legacy_dir.glob("custom_*.npz")) + sorted(legacy_dir.glob("include_*.npz")):
        d = np.load(p, allow_pickle=True)
        feat = d["features"] if "features" in d.files else d["X"]
        lbl = str(d["label"].item()).lower() if "label" in d.files else p.stem.split("_")[1]
        if lbl in ("good",):
            lbl = "good_morning"
        elif lbl in ("thank",):
            lbl = "thank_you"
        ns, gs = legacy_seq_to_graph_v3(feat)
        sp = "val" if ("s02" in p.name or "s05" in p.name or "s08" in p.name or "s11" in p.name or "s14" in p.name) else (
            "test" if ("s03" in p.name or "s06" in p.name or "s09" in p.name or "s12" in p.name or "s15" in p.name) else "train"
        )
        extra_dyn_words.append(lbl)
        dyn_pool[sp].setdefault(lbl, []).append((pack_graph_v3_flat(ns, gs), 1.0 / 30.0))

    # Continuous ISL-Fingerspelling clips
    fs_path = graph_dir / "isl_fingerspelling_graph_v3.npz"
    if fs_path.exists():
        d = np.load(fs_path, allow_pickle=True)
        flat_all = d["flat"]
        offsets = d["offsets"]
        dts = d["dt"]
        txs = d["transcripts"].tolist()
        sps = [_canonicalize_split(s) for s in d["splits"].tolist()]
        for i, tx in enumerate(txs):
            fs_pool[sps[i]].append((flat_all[offsets[i] : offsets[i + 1]], float(dts[i]), str(tx)))

    static_final: Dict[str, Dict[str, np.ndarray]] = {
        sp: {tok: np.concatenate(chunks, axis=0) for tok, chunks in toks.items()}
        for sp, toks in static_pool.items()
    }
    vocab, token_to_id = build_unified_vocab(extra_dyn_words)
    return SignClipPool(
        static_by_split_tok=static_final,
        dynamic_by_split_tok=dyn_pool,
        no_sign_by_split=no_sign_pool,
        fs_by_split=fs_pool,
        vocab=vocab,
        token_to_id=token_to_id,
    )


def compose_mixed_stream(
    pool: SignClipPool,
    split: str,
    rng: np.random.Generator,
    min_signs: int = 2,
    max_signs: int = 5,
    add_rest_bookends: bool = True,
    return_frame_tokens: bool = False,
) -> Tuple[Any, ...]:
    """
    Composes one continuous co-articulated stream returning:
    - `flat_seq`: `(T, 648)` float32 with recomputed real-dt velocities across transitions
    - `frame_states`: `(T,)` int64 (`0=Rest/Trans`, `1=StaticHold`, `2=DynamicStroke`)
    - `ctc_targets`: List[int] (non-blank token IDs)
    - `dt`: effective frame interval in seconds
    - optionally `frame_tokens`: `(T,)` int64 sparse supervision (`0=<blank>` in rest, `tok_id` at center, `-100` ignore)
    """
    static_toks = [t for t in (STATIC_ALPHA_26 + STATIC_NUM_10) if t in pool.static_by_split_tok.get(split, {})]
    dyn_toks = list(pool.dynamic_by_split_tok.get(split, {}).keys())
    no_signs = pool.no_sign_by_split.get(split, [])
    dt = float(rng.choice([1.0 / 30.0, 1.0 / 24.0, 1.0 / 20.0]))

    def _pick_rest(k: int) -> np.ndarray:
        if no_signs:
            clip, _ = no_signs[int(rng.integers(0, len(no_signs)))]
            return temporal_resample_flat(clip, k)
        return np.zeros((k, GRAPH_V3_FLAT_DIM), dtype=np.float32)

    segments: List[np.ndarray] = []
    states: List[np.ndarray] = []
    frame_toks: List[np.ndarray] = []
    targets: List[int] = []

    if add_rest_bookends:
        k_lead = int(rng.integers(4, 10))
        segments.append(_pick_rest(k_lead))
        states.append(np.full(k_lead, STATE_REST_TRANSITION, dtype=np.int64))
        ft_lead = np.full(k_lead, -100, dtype=np.int64)
        ft_lead[: max(1, k_lead - 1)] = 0
        frame_toks.append(ft_lead)

    n_items = int(rng.integers(min_signs, max_signs + 1))
    # Ensure balanced coverage across static letters, numerals, and dynamic words
    prev_tok: Optional[str] = None
    for step_idx in range(n_items):
        if dyn_toks and (not static_toks or rng.random() < 0.45):
            tok = dyn_toks[int(rng.integers(0, len(dyn_toks)))]
            choices = pool.dynamic_by_split_tok[split][tok]
            raw_clip, _ = choices[int(rng.integers(0, len(choices)))]
            speed = float(rng.uniform(0.75, 1.35))
            tgt_len = int(np.clip(round(len(raw_clip) / speed), 14, 100))
            seg = temporal_resample_flat(raw_clip, tgt_len)
            st = np.full(len(seg), STATE_DYNAMIC_STROKE, dtype=np.int64)
        else:
            # 35% numeral bias when available so numerals get dense mixed context
            nums = [t for t in STATIC_NUM_10 if t in static_toks]
            lets = [t for t in STATIC_ALPHA_26 if t in static_toks]
            if nums and (not lets or rng.random() < 0.35):
                tok = nums[int(rng.integers(0, len(nums)))]
            else:
                tok = lets[int(rng.integers(0, len(lets)))]
            # Avoid accidental consecutive identical static letters (which collapse in CTC unless blank gap added)
            if tok == prev_tok and len(static_toks) > 1:
                alts = [t for t in static_toks if t != prev_tok]
                tok = alts[int(rng.integers(0, len(alts)))]
            arr = pool.static_by_split_tok[split][tok]
            frame = arr[int(rng.integers(0, len(arr)))]
            hold_len = int(rng.integers(10, 22))
            seg = np.repeat(frame[None, :], hold_len, axis=0)
            # Subtle natural micro-tremor during hold
            seg_n, seg_g = unpack_graph_v3_flat(seg)
            seg_n[:, :, 0:3] += rng.normal(0.0, 0.004, size=seg_n[:, :, 0:3].shape).astype(np.float32)
            seg = pack_graph_v3_flat(seg_n, seg_g)
            st = np.full(hold_len, STATE_STATIC_HOLD, dtype=np.int64)

        if segments:
            k_trans = int(rng.integers(4, 9))
            trans = min_jerk_transition(segments[-1][-1], seg[0], k_trans)
            segments.append(trans)
            states.append(np.full(k_trans, STATE_REST_TRANSITION, dtype=np.int64))
            ft_tr = np.full(k_trans, -100, dtype=np.int64)
            if k_trans >= 4:
                ft_tr[1:-1] = 0
            frame_toks.append(ft_tr)

        segments.append(seg)
        states.append(st)
        tok_id = pool.token_to_id[tok]
        ft_seg = np.full(len(seg), -100, dtype=np.int64)
        lo_c, hi_c = max(0, len(seg) // 4), min(len(seg), (3 * len(seg)) // 4 + 1)
        ft_seg[lo_c:hi_c] = tok_id
        frame_toks.append(ft_seg)
        targets.append(tok_id)
        prev_tok = tok

    if add_rest_bookends:
        k_tail = int(rng.integers(4, 10))
        tail = _pick_rest(k_tail)
        k_trans = int(rng.integers(4, 8))
        segments.append(min_jerk_transition(segments[-1][-1], tail[0], k_trans))
        states.append(np.full(k_trans, STATE_REST_TRANSITION, dtype=np.int64))
        frame_toks.append(np.full(k_trans, -100, dtype=np.int64))
        segments.append(tail)
        states.append(np.full(k_tail, STATE_REST_TRANSITION, dtype=np.int64))
        ft_tail = np.full(k_tail, -100, dtype=np.int64)
        ft_tail[1:] = 0
        frame_toks.append(ft_tail)

    full_flat = np.concatenate(segments, axis=0)
    full_states = np.concatenate(states, axis=0)
    nodes, gvec = unpack_graph_v3_flat(full_flat)
    nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
    packed = pack_graph_v3_flat(nodes, gvec)
    if return_frame_tokens:
        return packed, full_states, targets, dt, np.concatenate(frame_toks, axis=0)
    return packed, full_states, targets, dt


class ContinuousStreamDataset(Dataset):
    """
    PyTorch Dataset yielding `(flat_seq (T, 648), state_seq (T,), target_ids (L,))`
    combining real isolated/fingerspelling sequences and synthesized co-articulated streams.
    """

    def __init__(
        self,
        pool: SignClipPool,
        split: str,
        epoch_size: int = 2048,
        seed: int = 42,
        real_fs_prob: float = 0.20,
        isolated_prob: float = 0.30,
        no_sign_prob: float = 0.08,
        include_frame_tokens: bool = False,
    ) -> None:
        self.pool = pool
        self.split = split
        self.epoch_size = epoch_size
        self.seed = seed
        self.real_fs_prob = real_fs_prob
        self.isolated_prob = isolated_prob
        self.no_sign_prob = no_sign_prob
        self.include_frame_tokens = include_frame_tokens
        self.dyn_toks: List[str] = sorted(pool.dynamic_by_split_tok.get(split, {}).keys())
        self.dyn_items: List[Tuple[str, np.ndarray, float]] = [
            (tok, clip, dt)
            for tok in self.dyn_toks
            for clip, dt in pool.dynamic_by_split_tok[split][tok]
        ]
        self.fs_items = pool.fs_by_split.get(split, [])
        self.no_sign_items = pool.no_sign_by_split.get(split, [])
        self.static_toks = sorted(pool.static_by_split_tok.get(split, {}).keys())

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        rng = np.random.default_rng(self.seed + idx if self.split != "train" else None)
        p = rng.random()
        if self.no_sign_items and p < self.no_sign_prob:
            clip, dt = self.no_sign_items[int(rng.integers(0, len(self.no_sign_items)))]
            nodes, gvec = unpack_graph_v3_flat(clip[:60])
            nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
            flat = pack_graph_v3_flat(nodes, gvec)
            states = np.full(len(flat), STATE_REST_TRANSITION, dtype=np.int64)
            targets: List[int] = []
            if self.include_frame_tokens:
                ft = np.zeros(len(flat), dtype=np.int64)
                return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long), torch.from_numpy(ft)
            return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long)

        if self.fs_items and p < self.no_sign_prob + self.real_fs_prob:
            clip, dt, tx = self.fs_items[int(rng.integers(0, len(self.fs_items)))]
            targets = [self.pool.token_to_id[ch] for ch in tx if ch in self.pool.token_to_id]
            if targets:
                nodes, gvec = unpack_graph_v3_flat(clip)
                nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
                flat = pack_graph_v3_flat(nodes, gvec)
                states = np.full(len(flat), STATE_STATIC_HOLD, dtype=np.int64)
                if self.include_frame_tokens:
                    ft = np.full(len(flat), -100, dtype=np.int64)
                    return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long), torch.from_numpy(ft)
                return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long)

        if self.dyn_items and p < self.no_sign_prob + self.real_fs_prob + self.isolated_prob:
            if self.split == "train" and self.dyn_toks:
                # Uniformly balance across dynamic word classes so low-count classes get equal updates
                tok = self.dyn_toks[int(rng.integers(0, len(self.dyn_toks)))]
                tok_clips = self.pool.dynamic_by_split_tok[self.split][tok]
                clip, dt = tok_clips[int(rng.integers(0, len(tok_clips)))]
                speed = float(rng.uniform(0.70, 1.40))
                clip = temporal_resample_flat(clip, int(np.clip(round(len(clip) / speed), 12, 120)))
            else:
                tok, clip, dt = self.dyn_items[int(rng.integers(0, len(self.dyn_items)))]
            nodes, gvec = unpack_graph_v3_flat(clip)
            nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
            flat = pack_graph_v3_flat(nodes, gvec)
            states = np.full(len(flat), STATE_DYNAMIC_STROKE, dtype=np.int64)
            tok_id = self.pool.token_to_id[tok]
            targets = [tok_id]
            if self.include_frame_tokens:
                ft = np.full(len(flat), -100, dtype=np.int64)
                ft[max(0, len(flat) // 4) : min(len(flat), (3 * len(flat)) // 4 + 1)] = tok_id
                return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long), torch.from_numpy(ft)
            return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long)

        if self.include_frame_tokens:
            flat, states, targets, _, ft = compose_mixed_stream(self.pool, self.split, rng, return_frame_tokens=True)
            return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long), torch.from_numpy(ft)
        flat, states, targets, _ = compose_mixed_stream(self.pool, self.split, rng)
        return torch.from_numpy(flat), torch.from_numpy(states), torch.tensor(targets, dtype=torch.long)
