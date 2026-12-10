"""
Unified statistical summary & plotting utilities for Emotion Representation Geometry AutoResearch.
"""
import glob
import json
import os
import numpy as np
import pandas as pd


def load_exp_table(root_dir: str, pattern: str = "*/results.json") -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(root_dir, pattern))):
        name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            d = json.load(f)
        m = d.get("metrics", {})
        pca = d.get("pca_curve", {})
        sub = d.get("subspace_summary", {})
        go = d.get("goemotions", {})
        mix = go.get("mixed_emotions", {})
        row = {
            "run": name,
            "model": d["args"]["model_name"],
            "obj": d["args"]["objective"],
            "head": d["args"]["head_type"],
            "alpha": d["args"].get("alpha", None),
            "scheme": d["args"].get("angle_scheme", "ecm"),
            "subset": d["args"].get("label_subset", 12),
            "spc": d["args"].get("samples_per_class", 500),
            "VM": m.get("v_measure"),
            "CD_r": m.get("cd_r_off"),
            "CD_all": m.get("cd_r_all"),
            "Ang_r": m.get("angle_r_off"),
            "Val_r": m.get("valence_r_off"),
            "WinPol_r": m.get("within_pol_angle_r"),
            "VAD_r": m.get("vad_r_off"),
            "Proc_R2": m.get("procrustes_r2"),
            "CycTau": m.get("cyclic_kendall_tau"),
            "CircAlign": m.get("circ_alignment"),
            "PR_c": m.get("pr_centroids"),
            "PCA2_var": m.get("pca2_var"),
            "cPCA2_var": m.get("centroid_pca2_var"),
            "LP_acc": m.get("lp_acc"),
            "NC_acc": m.get("nc_acc"),
            "Conf_CD_r": m.get("conf_cd_r"),
            "Conf_Ang_r": m.get("conf_angle_r"),
            "Conf_WinPol": m.get("conf_within_pol_r"),
            "Err_Ang": m.get("err_mean_angle"),
            "Err_Adj30": m.get("err_adj30_rate"),
            "Err_Opp150": m.get("err_opp150_rate"),
            "PCA2_VM": pca.get("2"),
            "PCA4_VM": pca.get("4"),
            "PCA8_VM": pca.get("8"),
            "PCA16_VM": pca.get("16"),
            "Top2_CD_r": sub.get("top2_cd_r_off"),
            "Top2_LP": sub.get("top2_lp_acc"),
            "Res_CD_r": sub.get("res_cd_r_off"),
            "Res_LP": sub.get("res_lp_acc"),
            "Go28_VM": go.get("all28_v_measure"),
            "Go28_PCA2": go.get("all28_pca2_v_measure"),
            "GoSeen9_CD": go.get("seen9_cd_r_off"),
            "GoSeen9_LP": go.get("seen9_lp_acc"),
            "GoUnseen_VM": go.get("unseen_v_measure"),
            "GoUnseen_P2": go.get("unseen_pca2_v_measure"),
            "MixAdj_Top2": mix.get("adjacent_30_60", {}).get("both_in_top2"),
            "MixAdj_Spur": mix.get("adjacent_30_60", {}).get("spurious_top1_rate"),
            "MixOpp_Top2": mix.get("opposite_150_180", {}).get("both_in_top2"),
            "MixOpp_Top3": mix.get("opposite_150_180", {}).get("both_in_top3"),
            "MixOpp_Spur": mix.get("opposite_150_180", {}).get("spurious_top1_rate"),
            "MixOpp_BothPos": mix.get("opposite_150_180", {}).get("both_positive_rate"),
            "MixOpp_MinCos": mix.get("opposite_150_180", {}).get("min_pair_cos"),
            "Tgt_Ang_r": m.get("target_angle_r_off"),
            "Tgt_Circ": m.get("target_circ_alignment"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp01_repro"
    df = load_exp_table(root)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 220)
    cols = ["run", "VM", "CD_r", "CD_all", "Ang_r", "WinPol_r", "LP_acc", "Conf_CD_r", "Err_Adj30", "PCA2_VM", "PR_c", "GoUnseen_VM", "MixOpp_Spur", "MixOpp_Top2"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
