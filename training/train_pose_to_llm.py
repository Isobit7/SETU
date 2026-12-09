"""
Phase 4 Trainer & Evaluator: Pose-to-LLM Temporal Q-Former + Qwen2.5-0.5B LoRA.

Grounds Qwen2.5-0.5B-Instruct on continuous SlowFast Conformer hidden trajectories,
facial NMM markers (question, negation, emphasis), and top CTC gloss beams across
English + 5 Indic languages (hi, ta, te, kn, ml) inside a strict 6 GB RTX 3050 budget.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.app.services.nlp.indic_transformer import IndicTransformer
from backend.app.services.nlp.syntax_transformer import syntax_transformer
from models.pose_to_llm import (
    TemporalPoseResampler,
    compute_bleu4,
    compute_chrf,
    extract_lora_state_dict,
    inject_qwen_lora,
)
from models.unified_conformer_ctc import UnifiedSlowFastConformerCTC
from training.compose_continuous_streams import (
    SignClipPool,
    compose_mixed_stream,
    load_unified_clip_pool,
)
from training.features.graph_v3 import fill_sequence_velocities, pack_graph_v3_flat, unpack_graph_v3_flat

QWEN_LOCAL_DIR = Path("models/weights/qwen_0.5b")
CONFORMER_CKPT = Path("models/weights/setu_unified_conformer_ctc.pth")
CKPT_OUT = Path("models/weights/setu_pose_qwen_lora.pth")
REPORT_OUT = Path("reports/pose_to_llm_evaluation.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LANG_NAMES: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
}

# Authentic bilingual ISL gloss -> fluent English dataset (SOV, clause-final WH/negation, NMM flags)
ISL_BILINGUAL_PAIRS: List[Tuple[str, str, Tuple[float, float, float]]] = [
    ("HELLO HOW_ARE_YOU", "Hello, how are you?", (1.0, 0.0, 0.0)),
    ("GOOD_MORNING FRIEND HAPPY", "Good morning, nice to meet you.", (0.0, 0.0, 0.2)),
    ("GOOD_EVENING ALL", "Good evening everyone.", (0.0, 0.0, 0.0)),
    ("GOOD_NIGHT TOMORROW MEET", "Good night, see you tomorrow.", (0.0, 0.0, 0.0)),
    ("HELP FOR THANK_YOU", "Thank you very much for your help.", (0.0, 0.0, 0.4)),
    ("YOU_ARE_PERFECT FRIEND", "You are amazing, my friend!", (0.0, 0.0, 0.5)),
    ("EXCUSE_ME LISTEN PLEASE", "Excuse me, please listen.", (0.0, 0.0, 0.3)),
    ("YOU NAME WHAT", "What is your name?", (1.0, 0.0, 0.0)),
    ("MY NAME R A H U L", "My name is Rahul.", (0.0, 0.0, 0.0)),
    ("YOU LIVE WHERE", "Where do you live?", (1.0, 0.0, 0.0)),
    ("ME DELHI LIVE", "I live in Delhi.", (0.0, 0.0, 0.0)),
    ("YOUR AGE WHAT", "How old are you?", (1.0, 0.0, 0.0)),
    ("HOSPITAL WHERE", "Where is the hospital?", (1.0, 0.0, 0.7)),
    ("DOCTOR WHERE", "Where is the doctor?", (1.0, 0.0, 0.8)),
    ("AMBULANCE CALL FAST PLEASE", "Please call an ambulance immediately.", (0.0, 0.0, 1.0)),
    ("ME STOMACH PAIN", "I have stomach pain.", (0.0, 0.0, 0.9)),
    ("ME HEAD PAIN", "I have a headache.", (0.0, 0.0, 0.8)),
    ("ME FEVER HIGH", "I have a high fever.", (0.0, 0.0, 0.8)),
    ("MEDICINE WANT ME", "I need medicine.", (0.0, 0.0, 0.7)),
    ("HELP ME PLEASE", "Can you help me please?", (1.0, 0.0, 0.9)),
    ("WATER WANT ME", "I need water.", (0.0, 0.0, 0.5)),
    ("WATER DRINK GIVE PLEASE", "Please give me drinking water.", (0.0, 0.0, 0.4)),
    ("ME HUNGRY FOOD WANT", "I am hungry and want food.", (0.0, 0.0, 0.4)),
    ("TEA COFFEE WHICH WANT", "Do you want tea or coffee?", (1.0, 0.0, 0.0)),
    ("TEA LIKE NOT", "I do not like tea.", (0.0, 1.0, 0.2)),
    ("ME COFFEE DRINK NOT", "I do not drink coffee.", (0.0, 1.0, 0.1)),
    ("TRAIN STATION WHERE", "Where is the railway station?", (1.0, 0.0, 0.0)),
    ("BUS STOP WHERE", "Where is the bus stop?", (1.0, 0.0, 0.0)),
    ("SCHOOL WHERE", "Where is the school?", (1.0, 0.0, 0.0)),
    ("MY FAMILY ME LOVE", "I love my family.", (0.0, 0.0, 0.3)),
    ("BROTHER SISTER YOU HAVE", "Do you have brothers and sisters?", (1.0, 0.0, 0.0)),
    ("MY FRIEND TODAY COME", "My friend is coming today.", (0.0, 0.0, 0.1)),
    ("FATHER MOTHER HOME", "My father and mother are at home.", (0.0, 0.0, 0.0)),
    ("STUDENT STUDY CLASS", "The student is studying in class.", (0.0, 0.0, 0.0)),
    ("TEACHER HELP STUDENT", "The teacher helps the student.", (0.0, 0.0, 0.0)),
    ("BOOK READ WRITE TODAY", "I read and write books today.", (0.0, 0.0, 0.0)),
    ("YESTERDAY WORK FINISH NOT", "I did not finish work yesterday.", (0.0, 1.0, 0.3)),
    ("TODAY MEETING TIME WHAT", "What time is the meeting today?", (1.0, 0.0, 0.0)),
    ("TOMORROW RAIN MONSOON", "Tomorrow it may rain during monsoon.", (0.0, 0.0, 0.2)),
    ("NIGHT SLEEP WANT ME", "I want to sleep tonight.", (0.0, 0.0, 0.2)),
    ("MORNING CAT DOG PLAY", "In the morning, the cat and dog play.", (0.0, 0.0, 0.0)),
    ("BIRD TREE SIT", "A bird sits on the tree.", (0.0, 0.0, 0.0)),
    ("FISH WATER SWIM", "The fish swims in the water.", (0.0, 0.0, 0.0)),
    ("UMBRELLA TAKE RAIN", "Take an umbrella for the rain.", (0.0, 0.0, 0.2)),
    ("HAND WASH PLEASE", "Please wash your hands.", (0.0, 0.0, 0.2)),
    ("MUSIC LISTEN HAPPY ME", "I feel happy listening to music.", (0.0, 0.0, 0.3)),
    ("ROOM BLACK GREY", "The room is black and grey.", (0.0, 0.0, 0.0)),
    ("YOU COME NOT WHY", "Why did you not come?", (1.0, 1.0, 0.5)),
    ("WAIT 5 MINUTE PLEASE", "Please wait five minutes.", (0.0, 0.0, 0.2)),
    ("MY PIN 4 7 2", "My PIN is 472.", (0.0, 0.0, 0.0)),
    ("ROOM NUMBER 2 0 7", "Room number is 207.", (0.0, 0.0, 0.0)),
    ("STOP WORK NOW", "Stop working now.", (0.0, 0.0, 0.6)),
    ("SORRY MISTAKE ME", "Sorry, it was my mistake.", (0.0, 1.0, 0.4)),
    ("WELCOME HOME FRIEND", "Welcome home, friend!", (0.0, 0.0, 0.3)),
    ("NO PROBLEM ALL GOOD", "No problem, everything is good.", (0.0, 1.0, 0.0)),
]


def _nmm_tag_text(nmm: Tuple[float, float, float]) -> str:
    tags = []
    if nmm[0] > 0.5:
        tags.append("question")
    if nmm[1] > 0.5:
        tags.append("negation")
    if nmm[2] > 0.5:
        tags.append("urgent")
    return ", ".join(tags) if tags else "neutral"


def build_multilingual_samples(
    pool: Optional[SignClipPool] = None,
    conformer: Optional[UnifiedSlowFastConformerCTC] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Builds leak-free 80/20 train/test samples combining text pairs + continuous Conformer pose trajectories."""
    indic = IndicTransformer()
    rng = np.random.default_rng(2026)

    def _make_traj(toks: Sequence[str], split: str) -> np.ndarray:
        if conformer is not None and pool is not None:
            # Find tokens present in pool or synthesize a matching mixed visual stream
            avail_dyn = [t.lower() for t in toks if t.lower() in pool.dynamic_by_split_tok.get(split, {})]
            if avail_dyn:
                clips = []
                dts = []
                for dt_tok in avail_dyn[:3]:
                    c_list = pool.dynamic_by_split_tok[split][dt_tok]
                    raw_c, dt_c = c_list[int(rng.integers(0, len(c_list)))]
                    n_c, g_c = unpack_graph_v3_flat(raw_c)
                    n_c = fill_sequence_velocities(n_c, g_c, dt_array=dt_c)
                    clips.append(pack_graph_v3_flat(n_c, g_c))
                seq = np.concatenate(clips, axis=0)
            else:
                seq, _, _, _ = compose_mixed_stream(pool, split, rng, min_signs=2, max_signs=3, add_rest_bookends=False)
            seq = seq[:140]
            with torch.no_grad():
                tx = torch.from_numpy(seq).unsqueeze(0).to(DEVICE)
                enc = conformer.encode(tx)[0].float().cpu().numpy()
                return enc
        # Fallback compact zero trajectory when encoder absent
        return np.zeros((16, 224), dtype=np.float32)

    all_records: List[Dict[str, object]] = []
    n_pairs = len(ISL_BILINGUAL_PAIRS)
    for idx, (gloss, eng, nmm) in enumerate(ISL_BILINGUAL_PAIRS):
        sp = "test" if (idx % 5 == 4) else "train"
        toks = gloss.split()
        traj = _make_traj(toks, "test" if sp == "test" else "train")
        nmm_label = _nmm_tag_text(nmm)

        # English pair
        all_records.append({
            "split": sp,
            "lang": "en",
            "gloss": gloss,
            "nmm": np.asarray(nmm, dtype=np.float32),
            "nmm_text": nmm_label,
            "target": eng,
            "traj": traj,
        })

        # Keep held-out test subset identical (idx % 2 == 0 on sp=="test") while using full sentences cleanly
        f_intent = "question" if nmm[0] > 0.5 else ("negation" if nmm[1] > 0.5 else ("pain" if nmm[2] > 0.7 else "neutral"))
        if sp == "train" and (nmm[0] > 0.5 or nmm[1] > 0.5):
            # Emphasize English question/negation NMM pairs so Q-Former preserves grammar markers
            all_records.append(dict(all_records[-1]))
        if (sp == "train" and idx % 2 == 0) or (sp == "test" and idx % 2 == 0):
            for lc in ("hi", "ta", "te", "kn", "ml"):
                ind_tgt = indic.translate(toks, lang=lc, facial_intent=f_intent)
                if ind_tgt and len(ind_tgt.strip()) >= 2:
                    all_records.append({
                        "split": sp,
                        "lang": lc,
                        "gloss": gloss,
                        "nmm": np.asarray(nmm, dtype=np.float32),
                        "nmm_text": nmm_label,
                        "target": ind_tgt.strip(),
                        "traj": traj,
                    })

    # Add real pool mixed/dynamic examples for trajectory-anchored English decoding
    if pool is not None:
        dyn_words = sorted(pool.dynamic_by_split_tok.get("train", {}).keys())
        for wi, w in enumerate(dyn_words[:30]):
            sp = "test" if (wi % 5 == 4) else "train"
            tok_up = w.upper()
            nmm = (0.0, 0.0, 0.3)
            traj = _make_traj([tok_up], sp)
            eng = syntax_transformer.transform([tok_up])
            all_records.append({
                "split": sp,
                "lang": "en",
                "gloss": tok_up,
                "nmm": np.asarray(nmm, dtype=np.float32),
                "nmm_text": "neutral",
                "target": eng,
                "traj": traj,
            })

    # Add curated Indic SOV permutations strictly into train split for richer regional-script grounding
    _curated_train_glosses = [
        ("ME HELP NEED", (0.0, 0.0, 0.6)),
        ("YOU WATER WANT", (1.0, 0.0, 0.0)),
        ("DOCTOR TODAY COME", (0.0, 0.0, 0.0)),
        ("TEA SUGAR NOT", (0.0, 1.0, 0.0)),
        ("HOME GO PLEASE", (0.0, 0.0, 0.2)),
        ("PAIN HERE MORE", (0.0, 0.0, 0.9)),
        ("NAME YOUR WHAT", (1.0, 0.0, 0.0)),
        ("WATER DRINK PLEASE", (0.0, 0.0, 0.2)),
    ]
    for c_gloss, c_nmm in _curated_train_glosses:
        c_toks = c_gloss.split()
        c_traj = _make_traj(c_toks, "train")
        c_fi = "question" if c_nmm[0] > 0.5 else ("negation" if c_nmm[1] > 0.5 else ("pain" if c_nmm[2] > 0.7 else "neutral"))
        all_records.append({
            "split": "train",
            "lang": "en",
            "gloss": c_gloss,
            "nmm": np.asarray(c_nmm, dtype=np.float32),
            "nmm_text": _nmm_tag_text(c_nmm),
            "target": syntax_transformer.transform(c_toks, facial_intent=c_fi),
            "traj": c_traj,
        })
        for lc in ("hi", "ta", "te", "kn", "ml"):
            c_ind = indic.translate(c_toks, lang=lc, facial_intent=c_fi)
            if c_ind and len(c_ind.strip()) >= 2:
                all_records.append({
                    "split": "train",
                    "lang": lc,
                    "gloss": c_gloss,
                    "nmm": np.asarray(c_nmm, dtype=np.float32),
                    "nmm_text": _nmm_tag_text(c_nmm),
                    "target": c_ind.strip(),
                    "traj": c_traj,
                })

    tr = [r for r in all_records if r["split"] == "train"]
    te = [r for r in all_records if r["split"] == "test"]
    return tr, te


def _format_prompt(tokenizer, lang: str, gloss: str, nmm_text: str) -> str:
    lang_full = LANG_NAMES.get(lang, "English")
    messages = [
        {
            "role": "system",
            "content": f"You are SETU's ISL translator grounded on pose trajectory and facial markers. Translate the ISL sign stream into natural {lang_full} only.",
        },
        {
            "role": "user",
            "content": f"Language: {lang_full}\nFacial Cue: {nmm_text}\nISL Gloss: {gloss}",
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _forward_qwen_with_pose(
    qwen: nn.Module,
    resampler: TemporalPoseResampler,
    embed_layer: nn.Module,
    input_ids: torch.Tensor,
    traj: torch.Tensor,
    traj_len: torch.Tensor,
    nmm: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prepends K=8 Q-Former visual-pose prefix embeddings directly to Qwen input embeddings."""
    prefix = resampler(traj.float(), lengths=traj_len, nmm_flags=nmm.float()).to(qwen.dtype)
    text_emb = embed_layer(input_ids)
    inputs_embeds = torch.cat([prefix, text_emb], dim=1)
    B, K, _ = prefix.shape
    attn_mask = torch.ones((B, K + input_ids.shape[1]), device=input_ids.device, dtype=torch.long)

    full_labels = None
    if labels is not None:
        prefix_ignore = torch.full((B, K), -100, device=input_ids.device, dtype=torch.long)
        full_labels = torch.cat([prefix_ignore, labels], dim=1)

    out = qwen(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=full_labels)
    return out.logits, out.loss


@torch.no_grad()
def _generate_with_pose(
    qwen: nn.Module,
    resampler: TemporalPoseResampler,
    tokenizer,
    rec: Dict[str, object],
    max_new_tokens: int = 32,
) -> str:
    qwen.eval()
    resampler.eval()
    prompt = _format_prompt(tokenizer, str(rec["lang"]), str(rec["gloss"]), str(rec["nmm_text"]))
    inp = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    traj_t = torch.from_numpy(rec["traj"]).unsqueeze(0).to(DEVICE)
    traj_len = torch.tensor([traj_t.shape[1]], device=DEVICE, dtype=torch.long)
    nmm_t = torch.from_numpy(rec["nmm"]).unsqueeze(0).to(DEVICE)

    embed_layer = qwen.get_input_embeddings()
    prefix = resampler(traj_t, lengths=traj_len, nmm_flags=nmm_t).to(qwen.dtype)
    text_emb = embed_layer(inp.input_ids)
    inputs_embeds = torch.cat([prefix, text_emb], dim=1)
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), device=DEVICE, dtype=torch.long)

    gen = qwen.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Note: when using inputs_embeds, HF returns ONLY the generated token IDs (or prefix+gen depending on version);
    # guard by decoding directly cleanly!
    txt = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
    return txt.splitlines()[0].strip() if txt else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 4 Pose-to-LLM Temporal Q-Former + Qwen2.5-0.5B LoRA")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-steps", type=int, default=320)
    args = parser.parse_args()

    load_target = str(QWEN_LOCAL_DIR.resolve()) if (QWEN_LOCAL_DIR / "model.safetensors").exists() else "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading Qwen2.5-0.5B from {load_target}...")
    tokenizer = AutoTokenizer.from_pretrained(load_target)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    qwen = AutoModelForCausalLM.from_pretrained(load_target, torch_dtype=dtype, low_cpu_mem_usage=False).to(DEVICE)
    lora_params = inject_qwen_lora(qwen, layer_start=12, r=16, lora_alpha=16.0)

    conformer = None
    pool = None
    if CONFORMER_CKPT.exists():
        c_ckpt = torch.load(CONFORMER_CKPT, map_location="cpu", weights_only=False)
        pool = load_unified_clip_pool()
        conformer = UnifiedSlowFastConformerCTC(vocab_size=len(c_ckpt["vocab"]), **c_ckpt["arch"]).to(DEVICE)
        conformer.load_state_dict(c_ckpt["model_state_dict"])
        conformer.eval()
        for p in conformer.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen Phase 3 Conformer encoder from {CONFORMER_CKPT}")

    resampler = TemporalPoseResampler(d_enc=224, d_qformer=256, d_llm=int(qwen.config.hidden_size), num_queries=8).to(DEVICE)
    n_train_params = sum(p.numel() for p in lora_params) + sum(p.numel() for p in resampler.parameters())
    print(f"Trainable Pose-to-LLM params (Q-Former + LoRA): {n_train_params:,}")

    train_recs, test_recs = build_multilingual_samples(pool=pool, conformer=conformer)
    print(f"Prepared multilingual Pose-to-LLM split: train={len(train_recs)}, test={len(test_recs)}")

    # Pre-evaluate baseline zero-shot Qwen English performance on held-out English test split
    en_test = [r for r in test_recs if r["lang"] == "en"]
    base_en_preds = [_generate_with_pose(qwen, resampler, tokenizer, r) for r in en_test]
    base_en_chrf = compute_chrf(base_en_preds, [str(r["target"]) for r in en_test])
    base_en_bleu = compute_bleu4(base_en_preds, [str(r["target"]) for r in en_test])
    print(f"Baseline untrained Qwen En Test: BLEU-4={base_en_bleu:.2f}, chrF={base_en_chrf:.2f}")

    optimizer = torch.optim.AdamW(list(resampler.parameters()) + lora_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)
    embed_layer = qwen.get_input_embeddings()

    step_count = 0
    grad_accum = 4
    rng = random.Random(42)
    for epoch in range(1, args.epochs + 1):
        resampler.train()
        qwen.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        ep_loss, ep_n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for ep_step, idx in enumerate(order, start=1):
            if ep_step > args.max_steps:
                break
            rec = train_recs[idx]
            prompt = _format_prompt(tokenizer, str(rec["lang"]), str(rec["gloss"]), str(rec["nmm_text"]))
            full_text = prompt + str(rec["target"]) + tokenizer.eos_token
            p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            f_ids = tokenizer(full_text, add_special_tokens=False).input_ids
            inp_t = torch.tensor([f_ids], device=DEVICE, dtype=torch.long)
            lbl_t = inp_t.clone()
            lbl_t[0, : len(p_ids)] = -100

            traj_t = torch.from_numpy(rec["traj"]).unsqueeze(0).to(DEVICE)
            t_len = torch.tensor([traj_t.shape[1]], device=DEVICE, dtype=torch.long)
            nmm_t = torch.from_numpy(rec["nmm"]).unsqueeze(0).to(DEVICE)

            _, loss = _forward_qwen_with_pose(qwen, resampler, embed_layer, inp_t, traj_t, t_len, nmm_t, labels=lbl_t)
            assert loss is not None
            (loss / float(grad_accum)).backward()
            if (ep_step % grad_accum == 0) or (ep_step == min(len(order), args.max_steps)):
                torch.nn.utils.clip_grad_norm_(list(resampler.parameters()) + lora_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            ep_loss += float(loss.item())
            ep_n += 1
            step_count += 1
        scheduler.step()
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={ep_loss / max(1, ep_n):.4f}")

    # Final Held-Out Evaluation across English + Indic Languages
    eval_by_lang: Dict[str, Dict[str, object]] = {}
    all_preds, all_refs = [], []
    q_total, q_ok, neg_total, neg_ok = 0, 0, 0, 0
    for lang in sorted({str(r["lang"]) for r in test_recs}):
        sub = [r for r in test_recs if r["lang"] == lang]
        preds = [_generate_with_pose(qwen, resampler, tokenizer, r) for r in sub]
        refs = [str(r["target"]) for r in sub]
        all_preds.extend(preds)
        all_refs.extend(refs)
        eval_by_lang[lang] = {
            "count": len(sub),
            "chrf": compute_chrf(preds, refs),
            "bleu4": compute_bleu4(preds, refs) if lang == "en" else None,
        }
        if lang == "en":
            for si, (r, pr) in enumerate(zip(sub, preds)):
                if si < 4:
                    print(f"  [Sample EN] {r['gloss']} ({r['nmm_text']}) -> {pr!r} (ref: {r['target']!r})")
                nmm = r["nmm"]
                if nmm[0] > 0.5:
                    q_total += 1
                    q_ok += int("?" in pr)
                if nmm[1] > 0.5:
                    neg_total += 1
                    low = pr.lower()
                    neg_ok += int(any(w in low for w in ("not", "no", "don't", "did not", "never", "sorry")))
        elif sub:
            print(f"  [Sample {lang.upper()}] {sub[0]['gloss']} -> {preds[0]!r} (ref: {refs[0]!r})")

    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "resampler_state_dict": resampler.state_dict(),
            "lora_state_dict": extract_lora_state_dict(qwen),
            "arch": {"d_enc": 224, "d_qformer": 256, "d_llm": int(qwen.config.hidden_size), "num_queries": 8, "layer_start": 12, "r": 16, "lora_alpha": 16.0},
        },
        CKPT_OUT,
    )

    rep = {
        "trainable_params": n_train_params,
        "baseline_en": {"bleu4": base_en_bleu, "chrf": base_en_chrf},
        "overall_chrf": compute_chrf(all_preds, all_refs),
        "question_mark_fidelity": round(q_ok / max(1, q_total), 4),
        "negation_fidelity": round(neg_ok / max(1, neg_total), 4),
        "by_language": eval_by_lang,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] Phase 4 Adapter: {CKPT_OUT}")
    print(f"[SAVED] Phase 4 Report:  {REPORT_OUT}")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
