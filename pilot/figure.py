"""Binned descriptive chart. Stdlib only."""
from pathlib import Path
import json,sys
base=Path(sys.argv[1])
data=json.loads((base/"bins.json").read_bytes())["H"]
rows=data["mass_first_stable_joint"]
assert len(rows)==14
labels=["0","10⁻⁶","10⁻⁴","0.001","0.01","0.05","0.10","0.20","0.35","0.534¹","0.70","1.00","1.50","2.00"]
blue="#1264a4";orange="#b34a1b";muted="#495e71";main="#122c46"
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 616" width="1120" height="616" role="img" aria-labelledby="title"><title id="title">按末层熵分箱的首次和持续晚收敛率</title><rect width="1120" height="616" fill="#fbfcfe"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif">']
def txt(x,y,s,size=15,col=main,align="start",weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{col}" text-anchor="{align}">{s}</text>')
def line(x,y,u,v,c,w=1):
    svg.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{c}" stroke-width="{w}"/>')
txt(38,45,"高低熵两组相近，细分后呈现非单调关系",26,weight=700)
txt(38,78,"Qwen3-8B　·　AIME 2024 / 2025　·　60 题　·　480 条轨迹　·　7,288,742 个有效位置",16,muted)
txt(38,117,"晚收敛率",16,weight=700)
for j,name,col in [(680,"首次达标 ≥ 31 层",blue),(882,"持续达标 ≥ 31 层",orange)]:
    line(j,111,j+28,111,col,4);txt(j+38,117,name,15,col)
X=lambda i:114+i*72
Y=lambda val:420-(val-35)*4.8
svg.append(f'<rect x="{X(9)-36}" y="140" width="360" height="381" fill="#e8f3f3"/>')
for a in [40,50,60,70,80,90]:
    line(78,Y(a),1086,Y(a),"#d4dfe7")
    txt(66,Y(a)+5,f"{a}%",14,muted,"end")
for col,j in [(blue,1),(orange,2)]:
    v=[r[j]*100/r[0] for r in rows]
    for i in range(13):line(X(i),Y(v[i]),X(i+1),Y(v[i+1]),col,2.5)
    for i,t in enumerate(v):
        svg.append(f'<circle cx="{X(i)}" cy="{Y(t)}" r="4.5" fill="{col}"/>')
        txt(X(i),Y(t)+(21 if j==1 else -12),f"{t:.1f}",14,col,"middle",600)
txt(64,449,"下界",14,muted,"end");txt(64,511,"权重",14,muted,"end")
for i,r in enumerate(rows):
    txt(X(i),449,labels[i],14,main,"middle",600 if i==9 else 400)
    h=r[0]*125
    svg.append(f'<rect x="{X(i)-23}" y="{488-h}" width="46" height="{h}" fill="#96b1c1" rx="1"/>')
    txt(X(i),511,f"{100*r[0]:.2f}%",13,muted,"middle")
txt(38,553,"横轴按 H（nat）区间等宽排列，每格含下界，不含下一格下界。最后一格为 H ≥ 2，权重仅约 0.25%。",15,muted)
txt(38,584,"¹ 阴影从校准集 P80（0.534107）起。权重按题及题内轨迹等权，图为描述统计，折线仅连接相邻分箱。",15,muted)
svg.append('</g></svg>')
Path(sys.argv[2]).write_text("\n".join(svg),encoding="utf8")
