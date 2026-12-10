"""Print exact verified summary tables for all Round-3 experiments (Exp 09, 10, 10b, 11, 12)."""
import json
import os

ROOT = r"e:\0_antigravity_projects\paper_con5\results\round3"


def show_exp10():
    print("\n================ EXP 10: ASYMMETRY & SVF ================")
    for tag in ["base_L34", "inst_L34", "inst_L30"]:
        d = json.load(open(os.path.join(ROOT, "exp10", f"{tag}.json")))
        print(f"\n--- {tag} ({d['model_name']} L{d['layer']}) ---")
        for k, v in d["asymmetry_decomposition"].items():
            if isinstance(v, dict) and "asym" in v:
                print(f"  {k:24s}: asym={v['asym']:.3f} cd_r={v['cd_r']:.3f} sym_cd_r={v['sym_cd_r']:.3f} P->N={v['pos_to_neg']:+.3f} N->P={v['neg_to_pos']:+.3f}")
            elif not isinstance(v, dict):
                print(f"  {k:24s}: {v}")
        fc = d["field_curvature"]
        print(f"  Field Curvature: cross_ctx={fc['mean_cross_context_grad_cos']:.3f} (adj={fc['grad_cos_adj_ctx']:.3f}, orth={fc['grad_cos_orth_ctx']:.3f}, opp={fc['grad_cos_opp_ctx']:.3f}) | grad_vs_static={fc['mean_grad_vs_static_cos']:.3f}")
        for m, mv in d["svf_comparison"].items():
            print(f"  SVF[{m:13s}]: ALL flip={mv['all']['flip_rate']:.3f} boost={mv['all']['mean_boost']:+.2f} bf={mv['all']['backfire_rate']:.3f} | ADJ={mv['adj_30_60']['flip_rate']:.3f} ORTH={mv['orth_90_120']['flip_rate']:.3f} OPP={mv['opp_150_180']['flip_rate']:.3f}")

    print("\n--- EXP 10b: PRIMAL-DUAL CONTROL ---")
    d10b = json.load(open(os.path.join(ROOT, "exp10", "exp10b_primal_dual_control.json")))
    for cfg, sub in d10b.items():
        print(f"  [{cfg}]")
        for m, r in sub.items():
            print(f"    {m:17s}: cos_g={r['cos_with_grad_ctx']:.3f} flip={r['flip_all']:.3f} (opp={r['flip_opp']:.3f}) boost={r['boost_all']:+.2f} | CD-r={r['transfer_cd_r']:.3f} (sym={r['transfer_cd_r_sym']:.3f}) asym={r['transfer_asym']:.3f}")


def show_exp11():
    print("\n================ EXP 11: MULTI-VECTOR & SPARSE MIXED EMOTIONS ================")
    for tag in ["mE5", "mxbai"]:
        d = json.load(open(os.path.join(ROOT, "exp11", f"{tag}.json")))
        print(f"\n--- {tag} ---")
        for m, r in d.items():
            mx = r["mixed"]
            print(
                f"  {m:24s}: VM={r['vm']:.3f} LP={r['lp_acc']:.3f} CD={r['cd_r']:+.3f} PCA2={r['pca2_vm']:.3f} PR={r['pr_c']:4.2f} "
                f"| AdjT2={mx['adjacent_30_60']['both_in_top2']:.3f} OrthT2={mx['orthogonal_90_120']['both_in_top2']:.3f} "
                f"| OppT2={mx['opposite_150_180']['both_in_top2']:.3f} OppT3={mx['opposite_150_180']['both_in_top3']:.3f} "
                f"BothPos={mx['opposite_150_180']['both_positive_rate']:.3f} Spur={mx['opposite_150_180']['spurious_top1_rate']:.3f}"
            )


def show_exp12():
    print("\n================ EXP 12: SCHWARTZ 20-VALUES & DISCOURSE ================")
    d = json.load(open(os.path.join(ROOT, "exp12", "exp12_crossdomain_results.json")))
    print("--- Part A: mE5-large 20-Values ---")
    for m, r in d["part_a_mE5_values"].items():
        print(f"  {m:22s}: VM={r['vm']:.3f} LP={r['lp_acc']:.3f} Sch-r={r['schwartz_r']:+.3f} rho={r['schwartz_rho']:+.3f} Conf-r={r['conf_schwartz_r']:+.3f} PCA2={r['pca2_vm']:.3f} PR={r['pr_c']:.2f}")
    for tag, key in [("Base", "part_bc_qwen25_base"), ("Instruct", "part_bc_qwen25_inst")]:
        print(f"--- Part B/C: Qwen2.5-3B-{tag} ---")
        sub = d[key]
        for l in ["18", "24", "30", "34", "36"]:
            vr, vp, vc = sub["values"]["raw"][l], sub["values"]["prompted"][l], sub["values"]["caa_diff"][l]
            dr, dp = sub["discourse"]["raw"][l], sub["discourse"]["prompted"][l]
            print(
                f"  L{l}: Val RAW(r={vr['raw']['sch_rho']:+.3f},a10={vr['abtt_10']['sch_rho']:+.3f}) PRM(c={vp['centered']['sch_rho']:+.3f},a3={vp['abtt_3']['sch_rho']:+.3f}) CAA(r={vc['raw_sch_rho']:+.3f},c={vc['cen_sch_rho']:+.3f}) "
                f"| Disc RAW(cVM={dr['centered']['vm']:.3f},a3VM={dr['abtt_3']['vm']:.3f}) PRM(cVM={dp['centered']['vm']:.3f},PR={dp['centered']['pr_c']:.2f},a3LP={dp['abtt_3']['lp_acc']:.3f})"
            )


if __name__ == "__main__":
    show_exp10()
    show_exp11()
    show_exp12()
