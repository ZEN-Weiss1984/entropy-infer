"""Combine within-model checks and grade the predeclared D-B criteria."""
from collections import Counter
import json
from pathlib import Path
from report8 import read, est, fmt


def summarize(folder):
    md = ["# Qwen3-8B 验证结论","",
        "主检验在 AIME 同题、同词类中匹配末层熵、最高概率、前两名间隔及前缀长度。D 与 B 同属高熵，C 与 A 同属低熵。D、C 在第 31 层或更晚首次达到收敛阈值。",
        "", "## 高熵位置是否总是晚收敛", "",
        "| 采样 | 题集 | 高熵中早收敛 | 低熵中晚收敛 | H 与收敛层秩相关 | 有 B / 有 C 的题数 |",
        "|---|---|---:|---:|---:|---:|"]
    quality=[]
    for regime,label in (("primary","主档"),("robustness","复核")):
        out=folder/regime/"analysis"
        stats=read(out/"summary.json")["cohorts"]
        rows=[json.loads(s) for s in (out/"sequences.jsonl").read_text(encoding="utf8").splitlines()]
        for y,title in (("aime","两年 AIME"),("aime24","AIME 24"),("aime25","AIME 25"),("hmmt25","HMMT 25")):
            if y not in stats: continue
            main=stats[y].get("main")
            if not main:
                md.append(f"| {label} | {title} | 无有效思考位置 | — | — | — |")
                continue
            eq=main["question_equal"]
            high=eq["deep_given_high"]
            inv=dict(mean=None if high["mean"] is None else 1-high["mean"],
                     ci95=[1-v for v in high["ci95"][::-1]] if high["ci95"] else None)
            md.append(f"| {label} | {title} | {est({'B':inv},'B',True)} | {est(eq,'deep_given_low',True)} | "
                f"{est(eq,'spearman_H_c')} | {main['questions'][1]} / {main['questions'][2]}（共 {main['n_questions']} 题） |")
            if y in ("aime24","aime25"):
                r=[q for q in rows if q["dataset"]==y]
                statuses = Counter(read(folder/regime/"raw"/(q["trace_id"]+".json"))["status"] for q in r)
                errors=sum(v for k,v in statuses.items() if k not in ("truncated","correct","incorrect"))
                quality.append(f"| {label} | {title} | {len(r)} | {statuses['correct']/len(r):.2%} | "
                               f"{statuses['truncated']} | {errors} | {stats[y]['empty_thinking']} |")
    md += ["", "表内区间按题聚类。B 和 C 的存在说明分组可以错开。是否有额外预测价值取决于下方分支检验。跨层读出的收敛时间不能直接解释为模型实际执行的推理步数。",
           "", "## 改选候选词的后果",""]
    path=folder/"primary/analysis/effects.json"
    if path.exists() and read(path).get("branches_complete"):
        data=read(path)
        groups=data["strata"]
        def effect(k):
            return groups.get(k,{}).get("effects",{}).get("Y",{}).get("mean")
        def positive(k):
            return (effect(k) or 0)>0
        def ci(k):
            return groups.get(k,{}).get("effects",{}).get("Y",{}).get("ci95")
        for k,label in (("DB","D−B 主检验"),("CA","C−A 次检验")):
            name=k+"_aime_main"
            if name not in groups:
                md.extend([label+"缺乏可比位置。",""])
                continue
            row=groups[name]
            md += [f"**{label}**　{row['questions']} 题，ΔY 为 {est(row['effects'],'Y')}，按前两候选概率加权后为 "
                   f"{est(row['effects'],'p1p2Y')}。",""]
        main="DB_aime_main"
        fail=[]
        if not data["db_meets_coverage"]: fail.append("D−B 覆盖不足 30 题")
        if not ci(main) or ci(main)[0]<=0: fail.append("主效应区间下界未能确认大于零")
        if not all(positive(f"DB_aime{y}_main") for y in (24,25)): fail.append("两年未同时观察到正方向")
        if not all(positive("DB_aime_"+v) for v in ("tail_js","tail_cos")): fail.append("去末层变化的两个子集未同时支持正方向")
        if fail:
            md += ["**主假设证据不足。** "+"，".join(fail)+"。这也不能证明两组等价。",""]
        else:
            md += ["**主对比达到预设的独立复核条件。** 仍须核查匹配平衡、阈值敏感性与加权结果，再用独立题集复核。",""]
        balance=read(folder/"primary/analysis/matching.json")["contrasts"]["DB"]["after"]
        if not balance or balance["imbalance"]:
            md+=["主对比存在配对失衡或无法估计平衡。优先检查主档报告的半宽卡尺子集。",""]
        md+=["Y 为前两候选续写成功率之差的平方估计。正的组间差表示强制改选对成功率的影响幅度较大，不能据此认定某一候选更优。去末层对照限定于原配对中层间变化方向相符的子集。",""]
    else:
        md += ["没有完整、可分析的分支效应。暂不判断同等输出不确定性下深度能否预测动作后果。",""]
    md += ["## 轨迹质量","","| 采样 | 题集 | 轨迹 | 单条正确率 | 截断 | 缺边界或答案格式异常 | 无思考正文 |",
           "|---|---|---:|---:|---:|---:|---:|",*quality,"",
           "截断和无法判分的 AIME 回答按失败计。MATH 与 HMMT 只做字符串匹配，未将等价性待复核的回答解释为答错。","",
           "[主档详情](primary/analysis/report.md) · [同模型复核](robustness/analysis/report.md)","",
           "当前结果只用于分析推理轨迹与受控改选。两类位置间的差别仍属观测关联，尚未检验训练收益。",""]
    (folder/"结论.md").write_text("\n".join(md),encoding="utf8")


if __name__=="__main__":
    summarize(Path(__file__).resolve().parent/"runs")
