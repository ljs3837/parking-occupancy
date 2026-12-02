"""Select requested model inference settings on validation and write a report."""
from pathlib import Path
import argparse,json
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,help="Existing checkpoint path as recorded in the comparison metrics")
    p.add_argument("--metrics",default="outputs/train/line_improvement/yolo11_comparison/metrics.json")
    p.add_argument("--no-preference",action="store_true")
    p.add_argument("--min-precision",type=float,default=0.)
    p.add_argument("--report",default="outputs/train/line_improvement/report.md")
    args=p.parse_args()
    weights = ROOT / args.model
    if not weights.is_file():
        p.error(f"Model weights not found: {weights}")
    data=json.loads((ROOT/args.metrics).read_text(encoding="utf-8"))
    rows=data["rows"]
    candidates=[]
    for r in rows:
        if r["model"]==args.model:
            for stage in ("quad_only","refined"):
                if r[stage]["precision"] >= args.min_precision:
                    candidates.append((r,stage))
    if not candidates:raise RuntimeError("No requested model setting meets the precision requirement")
    selected,stage=max(candidates,key=lambda pair:(pair[0][pair[1]]["f1"],pair[0][pair[1]]["precision"],
                                                -pair[0]["imgsz"],not pair[0]["tiled"],pair[1]=="quad_only"))
    path=weights.with_suffix(".json")
    meta=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    meta.update({"inference_imgsz":selected["imgsz"],"tiled":selected["tiled"],"snap_lines":stage=="refined",
                 "selected_stage":stage,"quad_fit":selected.get("quad_fit","conservative"),"validation_polygon_metrics":selected[stage],
                 "selection_min_precision":args.min_precision,
                 "selection_scope":"validation settings selection, not an independent test"})
    path.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    if not args.no_preference:
        (ROOT/"models/preferred_parking_model.json").write_text(json.dumps({"model":args.model,"reason":f"Selected with validation metrics from {args.metrics}"},indent=2),encoding="utf-8")
    text=[f"# {weights.name} 주차칸 검증 결과", "", f"비교 파일 `{args.metrics}`", "",
          data.get("evaluation",""), "",
          "| 모델 | 입력 | 타일 | 처리/사각형 피팅 | 정밀도 | 재현율 | F1 | 맞춘 칸/정답 | ms/frame |",
          "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        for mode in ("raw","quad_only","refined"):
            m=r[mode]
            text.append(f"| {Path(r['model']).name} | {r['imgsz']} | {r['tiled']} | {mode}/{r.get('quad_fit','conservative')} | {m['precision']:.1%} | {m['recall']:.1%} | {m['f1']:.3f} | {m['tp']}/{m['tp']+m['fn']} | {r['mean_ms']:.0f} |")
    text += ["", "## 미리보기 설정", "",
             f"정밀도 {args.min_precision:.0%} 이상인 후보 중 F1이 가장 높은 설정을 선택했습니다.",
             f"입력 {selected['imgsz']}, 타일 {selected['tiled']}, 처리 `{stage}`, 사각형 피팅 `{selected.get('quad_fit','conservative')}`."]
    output=ROOT/args.report
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(text)+"\n",encoding="utf-8")
    print(json.dumps({"model":args.model,"imgsz":selected["imgsz"],"tiled":selected["tiled"],"stage":stage,"metrics":selected[stage],"report":str(output)},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
