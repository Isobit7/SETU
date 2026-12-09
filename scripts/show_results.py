import json

r = json.load(open('reports/isl_dynamic_master_evaluation_report.json'))
m = r['test_metrics']

print("=" * 55)
print("SETU DYNAMIC MODEL — TRAINING RESULTS")
print("=" * 55)
print(f"Top-1 Accuracy : {m['overall_accuracy_pct']}%")
print(f"Top-3 Accuracy : {m['top3_accuracy_pct']}%")
print(f"Macro F1       : {m['macro_f1']}")
print(f"Total samples  : {r['total_samples']}")
print(f"Classes        : {r['num_classes']}")
print()
print(f"{'Class':<24} {'F1':>5}  {'Prec':>5}  {'Rec':>5}  {'N':>3}")
print("-" * 55)

pc = r['per_class']
sorted_classes = sorted(pc.items(), key=lambda x: x[1]['f1_score'])

zero = []
low  = []
good = []

for name, v in sorted_classes:
    f1 = v['f1_score']
    p  = v['precision']
    re = v['recall']
    n  = v['support']
    print(f"  {name:<22} {f1:>5.3f}  {p:>5.2f}  {re:>5.2f}  {n:>3}")
    if f1 == 0.0:
        zero.append(name)
    elif f1 < 0.70:
        low.append(name)
    else:
        good.append(name)

print()
print(f"Good (F1 >= 0.70) : {len(good)} classes")
print(f"Low  (F1 < 0.70)  : {low}")
print(f"Zero (F1 = 0.00)  : {zero}")
