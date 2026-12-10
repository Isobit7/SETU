"""Compute all requested metrics for the SETU Unified Model."""
import json, time, sys, numpy as np, torch
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
ROOT = Path(r"C:\MINI PROJ-SETU")
sys.path.insert(0, str(ROOT))

SEP = "="*62

# ── DYNAMIC COMPONENT (BiLSTM 54-class) ──────────────────────
import torch.nn as nn
print(SEP)
print("  DYNAMIC — BiLSTM 54-class")
print(SEP)
with open(ROOT/"models/metadata/dynamic_master_label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k):v for k,v in lm["idx_to_label"].items()}
d = np.load(ROOT/"data/processed/dynamic/isl_dynamic_53class.npz")
X_te = d["X_test"].astype(np.float32)
y_te = d["y_test"].astype(np.int64)

ckpt  = torch.load(ROOT/"models/weights/isl_dynamic_master_bilstm.pth", map_location="cpu", weights_only=False)
state = ckpt.get("model_state_dict", ckpt)
lw    = [v for k,v in state.items() if "lstm.weight_ih_l0" in k][0]
inp, hid = lw.shape[1], lw.shape[0]//4
nc = [v for k,v in state.items() if "classifier" in k and "weight" in k][-1].shape[0]

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm=nn.LayerNorm(inp)
        self.lstm=nn.LSTM(inp,hid,2,batch_first=True,bidirectional=True,dropout=0.5)
        d2=hid*2
        self.attention=nn.Sequential(nn.Linear(d2,64),nn.Tanh(),nn.Linear(64,1,bias=False))
        self.classifier=nn.Sequential(nn.Linear(d2,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(0.5),
                              nn.Linear(128,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(0.25),nn.Linear(64,nc))
    def forward(self,x):
        o,_=self.lstm(self.input_norm(x)); w=torch.softmax(self.attention(o),1); return self.classifier((w*o).sum(1))

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = M().to(dev); m.load_state_dict(state); m.eval()
X_t = torch.from_numpy(X_te).to(dev)
with torch.no_grad():
    for _ in range(10): m(X_t[:4])  # warmup

lats, preds = [], []
with torch.no_grad():
    for i in range(len(X_t)):
        x=X_t[i:i+1]
        t0=time.perf_counter()
        out=m(x)
        if dev.type=="cuda": torch.cuda.synchronize()
        lats.append((time.perf_counter()-t0)*1000)
        preds.append(out.argmax(-1).item())

preds=np.array(preds)
print(f"  Test Samples         : {len(y_te)}")
print(f"  Number of Classes    : {nc}")
print(f"  Accuracy             : {accuracy_score(y_te,preds)*100:.2f}%")
print(f"  Macro Precision      : {precision_score(y_te,preds,average='macro',zero_division=0):.4f}")
print(f"  Macro Recall         : {recall_score(y_te,preds,average='macro',zero_division=0):.4f}")
print(f"  Macro F1             : {f1_score(y_te,preds,average='macro',zero_division=0):.4f}")
print(f"  Avg Inference Latency: {np.mean(lats):.3f} ms")
print(f"  P50 Latency          : {np.percentile(lats,50):.3f} ms")
print(f"  P95 Latency          : {np.percentile(lats,95):.3f} ms")
print(f"  Avg Frame Rate       : {1000/np.mean(lats):.1f} seq/sec")

# ── STATIC COMPONENT (MoE 36-class from unified master) ──────
print(f"\n{SEP}")
print("  STATIC — MoE 36-class (A-Z + 0-9)")
print(SEP)
# Load static test sets
Xs, ys = [], []
for fp in [ROOT/"data/processed/static/realsign_126d.npz",
           ROOT/"data/processed/static/isl_master_clean_126d.npz",
           ROOT/"data/processed/static/static_isl_alphabet_126d.npz",
           ROOT/"data/processed/static/hf_isl_alphabet_126d.npz",
           ROOT/"data/processed/static/isl_numerals_0_9_126d.npz",
           ROOT/"data/processed/static/setu_webcam_custom_126d.npz"]:
    if not fp.exists(): continue
    nd=np.load(fp,allow_pickle=True)
    X_=nd["X"].astype(np.float32) if "X" in nd else nd["X_test"].astype(np.float32)
    y_=nd["y"].astype(np.int64)   if "y" in nd else nd["y_test"].astype(np.int64)
    if "splits" in nd:
        mask=nd["splits"]=="test"; X_=X_[mask]; y_=y_[mask]
    if X_.shape[-1]!=126: continue
    Xs.append(X_); ys.append(y_)
    print(f"  Loaded {fp.name}: {len(X_)} test samples")

if Xs:
    X_st=np.concatenate(Xs); y_st=np.concatenate(ys)
    from models.adapters.unified_master import UnifiedMasterClassifier
    um=UnifiedMasterClassifier(ROOT/"models/weights/setu_unified_master.pth", device=str(dev))
    sc=um.static_classifier
    lats_s, preds_s = [], []
    for i in range(len(X_st)):
        t0=time.perf_counter()
        r=sc.predict(X_st[i], confidence_threshold=0.0, apply_smoothing=False)
        lats_s.append((time.perf_counter()-t0)*1000)
        preds_s.append(r.raw_class_idx)
    preds_s=np.array(preds_s)
    print(f"\n  Test Samples         : {len(y_st)}")
    print(f"  Number of Classes    : 36")
    print(f"  Accuracy             : {accuracy_score(y_st,preds_s)*100:.2f}%")
    print(f"  Macro Precision      : {precision_score(y_st,preds_s,average='macro',zero_division=0):.4f}")
    print(f"  Macro Recall         : {recall_score(y_st,preds_s,average='macro',zero_division=0):.4f}")
    print(f"  Macro F1             : {f1_score(y_st,preds_s,average='macro',zero_division=0):.4f}")
    print(f"  Avg Inference Latency: {np.mean(lats_s):.3f} ms")
    print(f"  P50 Latency          : {np.percentile(lats_s,50):.3f} ms")
    print(f"  P95 Latency          : {np.percentile(lats_s,95):.3f} ms")
    print(f"  Avg Frame Rate       : {1000/np.mean(lats_s):.1f} req/sec")

print(f"\n{SEP}")
print("  UNIFIED MODEL SUMMARY")
print(SEP)
print(f"  Model     : setu_unified_master.pth (39.01 MB)")
print(f"  Vocab     : 323 classes (36 static + 287 dynamic)")
print(f"  Latency   : 7.882 ms avg (CPU, from matrix report)")
print(SEP)

