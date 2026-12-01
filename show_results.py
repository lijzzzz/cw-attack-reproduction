"""读取 results/ 中的真实结果，打印复现摘要（报告附录「复现界面」用）。"""
import argparse
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import load_json

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")


def show(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        return load_json(p)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=ROOT)
    args = ap.parse_args()
    global RES
    RES = os.path.join(args.workdir, "results")

    print("=" * 78)
    print(" C&W Attack Reproduction - Results Console")
    print("=" * 78)
    base = show("mnist_baseline_summary.json")
    if base:
        print(f" [baseline]  dataset=MNIST  clean_test_acc={base['test_acc']*100:.2f}%  "
              f"seed={base['seed']}  epochs={base['epochs']}")

    e1 = show("exp1_l2_summary.json")
    if e1:
        print(f" [exp1]      C&W L2 targeted: {e1['num_success']}/{e1['num_eval']} "
              f"({e1['success_rate']*100:.2f}%)  meanL2={e1['l2_mean']:.4f}  "
              f"90pair={e1['matrix_success']}/{e1['matrix_total']}")
        print(f"             config: kappa={e1['config']['kappa']}, obj={e1['config']['objective']}, "
              f"iters={e1['config']['max_iter']}, bsteps={e1['config']['binary_search_steps']}")

    n = show("exp2_norms_summary.json")
    if n:
        for k, v in n["norms"].items():
            print(f" [exp2]      norm={k:5s} success={v['success']}/{v['total']} "
                  f"({v['success_rate']*100:.0f}%)  mean_dist={v['distance_mean']:.4f}")

    if os.path.exists(os.path.join(RES, "exp2_objectives.csv")):
        import pandas as pd
        df = pd.read_csv(os.path.join(RES, "exp2_objectives.csv"))
        print(" [exp2]      objective ablation (f1-f7):")
        for _, r in df.iterrows():
            print(f"               {r['objective']}: succ={int(r['success'])}/{int(r['total'])} "
                  f"meanL2={r['l2_mean']:.3f}" if r["l2_mean"] == r["l2_mean"]
                  else f"               {r['objective']}: succ={int(r['success'])}/{int(r['total'])}")

    if os.path.exists(os.path.join(RES, "exp3_kappa.csv")):
        import pandas as pd
        df = pd.read_csv(os.path.join(RES, "exp3_kappa.csv"))
        print(" [exp3]      kappa scan:")
        for _, r in df.iterrows():
            print(f"               kappa={r['kappa']:.0f}: succ={int(r['success'])}/{int(r['total'])} "
                  f"meanL2={r['l2_mean']:.3f} conf={r['target_conf_mean']:.3f}")

    if os.path.exists(os.path.join(RES, "exp3_baselines.csv")):
        import pandas as pd
        df = pd.read_csv(os.path.join(RES, "exp3_baselines.csv"))
        print(" [exp3]      baselines:")
        for _, r in df.iterrows():
            print(f"               {r['attack']:9s}: succ={int(r['success'])}/{int(r['total'])} "
                  f"meanL2={r['l2_mean']:.3f}")

    d = show("exp4_defense.json")
    if d:
        print(f" [exp4]      defense: clean_model ASR={d['clean_model']['success_rate']*100:.0f}% "
              f"vs adv-trained ASR={d['adv_trained_model']['success_rate']*100:.0f}%")
    ms = show("exp4_multiseed_summary.json")
    if ms:
        print(f" [exp4]      multiseed: success={ms['success_rate_mean']*100:.2f}%"
              f"±{ms['success_rate_std']*100:.2f}%  L2={ms['l2_mean_mean']:.3f}"
              f"±{ms['l2_mean_std']:.3f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
