"""Render the committed results as SVG using the standard library only."""
from pathlib import Path
import argparse
import json

def render(summary, output):
    names = ("stationary", "abrupt", "recurrent")
    policies = ("static-prior", "adaptive", "oracle")
    palette = ("#94a3b8", "#38bdf8", "#34d399")
    lookup = {(r["scenario"],r["policy"]):r["utility"] for r in summary if r["period"]=="overall"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="480" viewBox="0 0 1040 480">',
             '<rect width="1040" height="480" rx="12" fill="#0e1726"/>',
             '<text x="40" y="48" font-size="28" font-weight="700" font-family="Arial" fill="#f1f5f9">Utility across reliability scenarios</text>',
             '<text x="40" y="79" font-size="17" font-family="Arial" fill="#a8b6c7">12 paired seeds · 450 requests per seed · higher is better</text>']
    bottom = 390
    for tick in (0,.2,.4,.6,.8,1):
        y=bottom-tick*268
        parts.append(f'<line x1="90" x2="1000" y1="{y}" y2="{y}" stroke="#2c3c54" stroke-width="1"/>')
        parts.append(f'<text x="77" y="{y+5}" font-family="Arial" font-size="16" text-anchor="end" fill="#a8b6c7">{tick:.1f}</text>')
    for g,name in enumerate(names):
        cx=245+g*300
        for j,policy in enumerate(policies):
            v=lookup[name,policy]
            x=cx-81+j*57
            h=v*268
            parts.append(f'<rect x="{x}" y="{bottom-h:.2f}" width="47" height="{h:.2f}" rx="4" fill="{palette[j]}"/>')
            parts.append(f'<text x="{x+23.5}" y="{bottom-h-7:.2f}" text-anchor="middle" font-family="Arial" font-size="16" font-weight="bold" fill="#edf2f7">{v:.3f}</text>')
        parts.append(f'<text x="{cx}" y="419" font-family="Arial" font-size="19" text-anchor="middle" fill="#dce8f5">{name.title()}</text>')
    for i,(name,color) in enumerate(zip(policies,palette)):
        x=260+i*220
        parts.append(f'<rect x="{x}" y="448" width="13" height="13" rx="2" fill="{color}"/><text x="{x+22}" y="460" font-family="Arial" font-size="16" fill="#dce8f5">{name}</text>')
    parts.append("</svg>")
    Path(output).write_text("\n".join(parts)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=Path("results/summary.json"))
    p.add_argument("--output",type=Path,default=Path("results/utility-comparison.svg"))
    a=p.parse_args()
    render(json.loads(a.summary.read_text()),a.output)
