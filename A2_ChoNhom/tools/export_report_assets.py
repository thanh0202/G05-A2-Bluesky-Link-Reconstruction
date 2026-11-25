"""Xuất bảng CSV và biểu đồ từ kết quả đã có.
Chạy sau toàn luồng; không huấn luyện lại và không tự tạo báo cáo Word."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

MODEL_LABELS = {
    "Random": "Random",
    "Directed_TwoHop": "Directed TwoHop",
    "Directed_Jaccard": "Directed Jaccard",
    "Directed_AdamicAdar": "Directed Adamic-Adar",
    "PA_OutIn": "PA Out-In",
    "Directed_RA": "Directed Resource Allocation",
    "Text_SBERT": "Cosine SBERT",
    "Reverse_Edge_Control": "Reverse Edge Control",
    "Structural_LR": "Structural LR",
    "Structural_RF": "Structural RF",
    "DirectedWalk_LR": "DirectedWalk LR",
    "Structure_DirectedWalk_RF": "Structure + DirectedWalk RF",
    "Structure_Text_RF": "Structure + Text RF",
    "DirectedWalk_Text_RF": "DirectedWalk + Text RF",
    "Fusion_RF": "Fusion RF",
    "Directed_GraphSAGE": "Directed GraphSAGE",
}
MAIN_MODELS = ("Structural_LR", "Structural_RF", "Structure_DirectedWalk_RF",
               "Structure_Text_RF", "DirectedWalk_Text_RF", "Fusion_RF", "Directed_GraphSAGE")
FIGURE_MODELS = ("Structural_LR", "Structural_RF", "Structure_DirectedWalk_RF",
                 "Structure_Text_RF", "Fusion_RF", "Directed_GraphSAGE")
RANK_MODELS = ("Structural_LR", "Text_SBERT", "Structural_RF", "Structure_Text_RF",
               "Structure_DirectedWalk_RF", "Fusion_RF", "Directed_GraphSAGE")
GROUPS = ("all", "structure_no_twohop", "both_weak", "both_strong", "cold_endpoint")

class Sources:
    """Đọc chỉ để xem và ghi hash: giúp truy ngược số xuất ra về file nguồn."""

    def __init__(self, root: Path):
        self.root = root
        self.inventory: dict[str, dict] = {}

    def read(self, relative: str) -> str:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Missing or invalid source: {relative}")
        raw = path.read_bytes()
        self.inventory[relative] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        return raw.decode("utf-8-sig")

    def csv(self, relative: str) -> list[dict]:
        values = list(csv.DictReader(io.StringIO(self.read(relative))))
        if not values:
            raise ValueError(f"Empty CSV: {relative}")
        return values

    def json(self, relative: str) -> dict:
        return json.loads(self.read(relative))

def number(value, name: str, unit_interval: bool = False) -> float:
    """Không âm thầm biến giá trị thiếu/NaN thành 0: dữ liệu lỗi thì dừng."""
    value = float(value)
    if not math.isfinite(value) or (unit_interval and not 0 <= value <= 1):
        raise ValueError(f"Invalid number for {name}: {value}")
    return value

def one(values: list[dict], **conditions) -> dict:
    """Chọn ĐÚNG MỘT hàng, tránh lấy nhầm random thay cho joint_matched."""
    matches = [r for r in values if all(r.get(k) == str(v) for k, v in conditions.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one row for {conditions}; got {len(matches)}")
    return matches[0]

def write_csv(path: Path, values: list[dict]) -> None:

    if not values:
        raise ValueError(f"Cannot export an empty table: {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)

# Chọn đúng hàng trong CSV/JSON nguồn để xuất các bảng báo cáo.
# [LOGIC] export_tables
# Đọc bảng số nguồn, chọn đúng profile/scheme/model và tạo các hàng cho bảng báo cáo.
# Giữ số gốc; làm tròn để trình bày không được làm thay đổi dữ liệu đánh giá.
# Đầu ra trong bộ nhớ được main ghi vào tables/; không có bước fit model ở đây.
def export_tables(source: Sources, seeds: list[int]) -> tuple[dict[str, list[dict]], list[dict]]:
    """Chuẩn bị các bảng; chỉ lấy số từ nguồn, giữ nguyên độ chính xác gốc.

    Hàm trả dữ liệu trong bộ nhớ để main kiểm tra xong mới tạo output. Cùng tên
    metric nhưng khác profile/scheme là các thí nghiệm khác nhau, không trộn hàng.
    """
    tables: dict[str, list[dict]] = {}
    plan = source.json("proposal_evidence/experimental_plan.json")
    tables["table_01_experimental_plan.csv"] = [
        {"experiment": key, "design": value}
        for key, value in plan["original_proposal_experiments"].items()
    ]
    if [r["experiment"] for r in tables["table_01_experimental_plan.csv"]] != ["TN1", "TN2", "TN3", "TN4"]:
        raise ValueError("Experimental plan does not contain TN1-TN4 in expected order")

    metrics = source.csv("results/metrics_summary.csv")

    def main_row(model: str) -> dict:
        joint = one(metrics, profile="joint_matched", model=model)
        random = one(metrics, profile="random", model=model)
        if int(joint["n_seeds"]) != len(seeds) or int(random["n_seeds"]) != len(seeds):
            raise ValueError(f"Seed coverage mismatch: {model}")
        keys = ("average_precision_mean", "average_precision_std", "roc_auc_mean", "f1_mean")
        for key in keys:
            number(joint[key], key, True)
        number(random["average_precision_mean"], "AP random", True)
        return {"model": model, "label": MODEL_LABELS[model], "n_seeds": len(seeds),
                "ap_joint_mean": joint["average_precision_mean"],
                "ap_joint_sample_sd": joint["average_precision_std"],
                "auc_joint_mean": joint["roc_auc_mean"], "f1_joint_mean": joint["f1_mean"],
                "ap_random_mean": random["average_precision_mean"]}

    all_models = {m: main_row(m) for m in MODEL_LABELS}
    tables["table_02_main_models.csv"] = [all_models[m] for m in MAIN_MODELS]
    tables["table_A1_all_models.csv"] = list(all_models.values())

    errors = source.csv("proposal_evidence/error_examples_selected.csv")
    tables["table_02b_error_examples.csv"] = [
        one(errors, seed=42, profile="joint_matched", model="Fusion_RF", u=u, v=v)
        for u, v in ((2485, 2498), (2504, 2100))
    ]
    for r in tables["table_02b_error_examples.csv"]:
        for key in ("score", "threshold_from_validation", "sbert_cosine"):
            number(r[key], key)

    dimensions = {"Fusion_RF": 74, "Structure_DirectedWalk_RF": 71,
                  "Structure_Text_RF": 10, "DirectedWalk_Text_RF": 67}
    full_ap = float(all_models["Fusion_RF"]["ap_joint_mean"])
    tables["table_03_ablation.csv"] = [
        {"model": m, "feature_dimensions": dim, "ap_mean": all_models[m]["ap_joint_mean"],
         "ap_sample_sd": all_models[m]["ap_joint_sample_sd"],
         "fusion_minus_variant_ap": full_ap-float(all_models[m]["ap_joint_mean"])}
        for m, dim in dimensions.items()
    ]

    positive = source.csv("positive_audit_results/metrics_summary.csv")
    group_rows = []
    for group in GROUPS:
        fusion = one(positive, group=group, scheme="balanced_matched", model="Fusion_RF")
        no_text = one(positive, group=group, scheme="balanced_matched", model="Structure_DirectedWalk_RF")
        if int(fusion["n_seeds"]) != len(seeds) or int(no_text["n_seeds"]) != len(seeds):
            raise ValueError(f"Seed coverage mismatch in group {group}")
        if number(fusion["n_positive_mean"], "positive count") != number(fusion["n_negative_mean"], "negative count"):
            raise ValueError(f"balanced_matched is not 1:1 for {group}")
        for key in ("average_precision_mean", "average_precision_std"):
            number(fusion[key], key, True)
            number(no_text[key], key, True)
        group_rows.append({"group": group, "scheme": "balanced_matched", "n_seeds": len(seeds),
                           "n_positive_mean": fusion["n_positive_mean"], "n_negative_mean": fusion["n_negative_mean"],
                           "ap_fusion_mean": fusion["average_precision_mean"],
                           "ap_fusion_sample_sd": fusion["average_precision_std"],
                           "ap_no_text_mean": no_text["average_precision_mean"],
                           "fusion_minus_no_text_ap": float(fusion["average_precision_mean"])-float(no_text["average_precision_mean"])})
    tables["table_04_balanced_matched.csv"] = group_rows

    ranking = source.csv("results/ranking_summary.csv")
    rank_rows = []
    for model in RANK_MODELS:
        r = one(ranking, profile="ratio100", model=model)
        if int(r['n_seeds']) != len(seeds):
            raise ValueError(f'Ranking seed mismatch: {model}')
        keys = ("mrr_mean", "recall_at_10_mean", "precision_at_10_mean", "ndcg_at_10_mean")
        for key in keys:
            number(r[key], key, True)
        rank_rows.append({"profile": "ratio100", "model": model, "n_seeds": len(seeds),
                          **{key: r[key] for key in keys}})
    tables["table_05_ranking_ratio100_k10.csv"] = rank_rows

    threshold = source.csv("threshold_audit_results/metrics_summary.csv")
    threshold_rows = []
    for policy in ("f1_validation", "balanced_accuracy_validation", "fpr10_validation"):
        r = one(threshold, profile="joint_matched", model="Fusion_RF", policy=policy)
        if int(r['n_seeds']) != len(seeds):
            raise ValueError(f'Threshold seed mismatch: {policy}')
        keys = ("positive_recall_mean", "negative_false_positive_rate_mean", "balanced_accuracy_mean", "precision_mean", "f1_mean")
        for key in keys:
            number(r[key], key, True)
        threshold_rows.append({"profile": "joint_matched", "model": "Fusion_RF", "policy": policy,
                               "n_seeds": len(seeds), **{key: r[key] for key in keys}})
    tables["table_06_thresholds.csv"] = threshold_rows

    split_rows = []
    for seed in seeds:
        prefix = f"results/seed{seed}"
        context_count = len(source.csv(prefix+"/prepared/context_edges.csv"))
        counts = {}
        for split, rel in (("train", "train_pairs.csv"), ("validation", "validation_pairs.csv"),
                           ("test", "joint_matched/test_pairs.csv")):
            pairs = source.csv(prefix+"/"+rel)
            if any((r['label'] not in ('0', '1') for r in pairs)):
                raise ValueError('Invalid binary label')
            positives = sum(r["label"] == "1" for r in pairs)
            negatives = len(pairs)-positives
            real_positive_count = len(source.csv(prefix+f"/prepared/{split}_positive.csv"))
            if positives != real_positive_count or positives <= 0 or negatives <= 0:
                raise ValueError(f"Inconsistent split count: seed{seed}/{split}")
            counts[split + '_positive'] = positives
            counts[split + '_negative'] = negatives
        split_rows.append({"seed": seed, "context_directed_edges": context_count, **counts})
    tables["table_07_split_sizes.csv"] = split_rows

    figure_rows = [{"model": m, "label": MODEL_LABELS[m], "profile": profile,
                    "average_precision_mean": one(metrics, profile=profile, model=m)["average_precision_mean"]}
                   for m in FIGURE_MODELS for profile in ("random", "joint_matched")]
    tables["figure_01_ap_data.csv"] = figure_rows
    return tables, figure_rows

# Vẽ lại biểu đồ AP từ số liệu, không dùng số gõ tay trong Word.
# [LOGIC] export_figure1
# Nhận AP của cùng sáu model trên hai profile; hai màu là hai cách lấy âm test.
# Dùng ReportLab vẽ biểu đồ vector SVG/PDF. Số lấy từ CSV, không gõ theo ảnh Word.
# Chỉ tạo tài sản hình; không tự chèn hình hoặc viết lại báo cáo Word.
def export_figure1(figure_rows: list[dict], out: Path) -> None:
    """Vẽ lại Hình1 bằng hai dãy AP thật; hình khác kiểu chữ không đổi số liệu.

    ReportLab là công cụ biểu đồ chuẩn. SVG/PDF là hình vector, phóng to không
    vỡ nét. Không cần matplotlib, không cần checkpoint, không chạy lại model.
    """
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.graphics.charts.barcharts import HorizontalBarChart
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics import renderSVG, renderPDF
    from reportlab.lib.colors import HexColor

    profiles = ("random", "joint_matched")
    values = [[number(one(figure_rows, model=m, profile=p)["average_precision_mean"], "AP figure", True)
               for m in FIGURE_MODELS] for p in profiles]
    drawing = Drawing(760, 370)
    drawing.add(String(380, 352, "Average precision under two test-negative profiles",
                       fontName="Helvetica-Bold", fontSize=13, textAnchor="middle"))
    chart = HorizontalBarChart()
    chart.x = 230
    chart.y = 65
    chart.width = 490
    chart.height = 240
    chart.data=values
    chart.categoryAxis.categoryNames=[MODEL_LABELS[m] for m in FIGURE_MODELS]
    chart.categoryAxis.labels.fontName = 'Helvetica'
    chart.categoryAxis.labels.fontSize = 10
    chart.categoryAxis.style="parallel"
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 0.9 if max(map(max, values)) <= 0.9 else 1
    chart.valueAxis.valueStep = 0.1
    chart.valueAxis.labelTextFormat = '%.1f'
    chart.valueAxis.labels.fontName = 'Helvetica'
    chart.valueAxis.labels.fontSize = 9
    chart.barSpacing = 2
    chart.groupSpacing = 10
    colors=(HexColor("#AFC1CE"), HexColor("#34556C"))
    for i, color in enumerate(colors):
        chart.bars[i].fillColor = color
    drawing.add(chart)
    legend = Legend()
    legend.x = 245
    legend.y = 330
    legend.fontName = 'Helvetica'
    legend.fontSize = 10
    legend.dx = 10
    legend.dy = 8
    legend.deltax = 210
    legend.columnMaximum = 1
    legend.colorNamePairs=[(colors[0],"Random + reverse"),(colors[1],"Joint matched + reverse")]
    drawing.add(legend)
    drawing.add(String(470, 33, "Average precision (mean across seeds)", fontSize=10,textAnchor="middle"))
    drawing.add(String(380, 12, "Same selected models and thresholds; AP is not accuracy.",fontSize=9,textAnchor="middle"))
    renderSVG.drawToFile(drawing,str(out/"figure_01_ap_comparison.svg"))
    renderPDF.drawToFile(drawing,str(out/"figure_01_ap_comparison.pdf"))

# ĐIỂM BẮT ĐẦU: nhận tham số và gọi các bước theo thứ tự.
# [LOGIC] main
# Kiểm nguồn đã hoàn tất đủ tám bước, thư viện và output mới/rỗng rồi mới xuất.
# export_tables tạo bảng; export_figure1 tạo hình; manifest ghi nguồn và hash để đối chiếu.
# Đây là lệnh chạy riêng sau khi đã có kết quả, không chạy lại GNN/RF.
def main(argv=None) -> int:
    package_root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir",type=Path,default=package_root/"results_reference")
    parser.add_argument("--out-dir",type=Path,default=package_root/"report_assets")
    args=parser.parse_args(argv)
    source_path = args.results_dir.expanduser().resolve()
    out = args.out_dir.expanduser().resolve()
    try:
        if not source_path.is_dir():
            raise ValueError(f'Results directory not found: {source_path}')
        if out.is_relative_to(source_path) or source_path.is_relative_to(out):
            raise ValueError("Output must be separate from the source results directory")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("Use a new or empty output directory; existing files are never overwritten")

        try:import reportlab
        except ImportError as error:
            raise ValueError("Install optional dependency: python -m pip install -r requirements-report.txt") from error
        source = Sources(source_path)
        status = source.json('run_status.json')
        seeds=status.get("seeds")
        if status.get("completed") is not True or len(status.get("completed_steps",[]))!=8:
            raise ValueError("Source run is not marked complete with all eight steps")
        if not isinstance(seeds,list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
            raise ValueError("Invalid declared seeds")
        tables,figure_rows=export_tables(source,seeds)

        out.mkdir(parents=True,exist_ok=True)
        table_dir = out / 'tables'
        figure_dir = out / 'figures'
        table_dir.mkdir()
        figure_dir.mkdir()
        for filename, values in tables.items():
            write_csv(table_dir / filename, values)
        export_figure1(figure_rows,figure_dir)
        manifest={"task":"report asset export only; no model training", "source_results":str(source_path),
                  "seeds":seeds,"reportlab_version":reportlab.Version,"source_files":source.inventory,
                  "table_row_counts":{"tables/"+name:len(values) for name,values in tables.items()},
                  "figure_01":{"models":list(FIGURE_MODELS),"profiles":["random","joint_matched"],
                               "metric":"average_precision_mean","data":"tables/figure_01_ap_data.csv"},
                  "limitations":["Does not create or modify the Word/PDF report", "No K=50 results are produced",
                                 "Table4 is balanced_matched; main classification includes reverse negatives",
                                 "Figure is regenerated from numeric values, not a pixel-identical old image"],
                  "outputs":{p.relative_to(out).as_posix():{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in sorted(out.rglob('*')) if p.is_file()}}
        (out/"asset_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        print(f"Exported {len(tables)} CSV files and Figure1 SVG/PDF to: {out}")
        return 0
    except (ValueError,KeyError,OSError) as error:
        parser.error(str(error))

if __name__=="__main__":
    raise SystemExit(main())
