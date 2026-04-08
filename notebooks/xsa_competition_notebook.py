import json
import math
from pathlib import Path

import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium", app_title="XSA Competition Notebook")


def load_json_with_fallback(filename: str):
    repo_root = Path(__file__).resolve().parents[1]
    primary = repo_root / "artifacts" / filename
    fallback = repo_root / "artifacts" / "examples" / filename
    path = primary if primary.exists() else fallback
    return json.loads(path.read_text(encoding="utf-8")), path


def html_table(headers, rows):
    head = "".join(f"<th>{header}</th>" for header in headers)
    body_rows = []
    for row in rows:
        body_rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def line_chart_svg(points, x_key, series, width=720, height=240):
    if not points:
        return "<p>No data available.</p>"
    x_values = [point[x_key] for point in points]
    y_values = [point[key] for _, key, _ in series for point in points if point.get(key) is not None]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_min == x_max:
        x_max += 1
    if y_min == y_max:
        y_max += 1
    pad = 32

    def project(point, key):
        x = pad + (point[x_key] - x_min) / (x_max - x_min) * (width - 2 * pad)
        y = height - pad - (point[key] - y_min) / (y_max - y_min) * (height - 2 * pad)
        return x, y

    polylines = []
    legend = []
    for label, key, color in series:
        coords = " ".join(
            f"{x:.1f},{y:.1f}" for point in points if point.get(key) is not None for x, y in [project(point, key)]
        )
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{coords}" />'
        )
        legend.append(f'<span style="margin-right: 16px; color: {color};">{label}</span>')
    return f"""
    <div>
      <div style="font-size: 14px; margin-bottom: 8px;">{''.join(legend)}</div>
      <svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background: #fffaf3; border-radius: 14px; border: 1px solid #e9dcc9;">
        <line x1="{pad}" x2="{pad}" y1="{pad}" y2="{height-pad}" stroke="#98795d" />
        <line x1="{pad}" x2="{width-pad}" y1="{height-pad}" y2="{height-pad}" stroke="#98795d" />
        {''.join(polylines)}
      </svg>
    </div>
    """


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # Exclusive Self Attention on nanoGPT

        这个 notebook 面向 `marimo notebook competition`：先用一个可交互 toy demo 解释 XSA，
        再展示 1.76B 主实验结果，以及三个最适合比赛叙事的 extension。
        """
    )
    return (mo,)


@app.cell
def _(mo):
    alpha = mo.ui.slider(start=0.0, stop=1.25, step=0.05, value=1.0, label="Soft-XSA alpha")
    cosine = mo.ui.slider(start=-0.95, stop=0.95, step=0.05, value=0.55, label="cos(Y, v_i)")
    mo.vstack([alpha, cosine])
    return alpha, cosine


@app.cell
def _(alpha, cosine, mo):
    yx = cosine.value
    yy = math.sqrt(max(1 - yx**2, 0.0))
    zx = yx * (1 - alpha.value)
    zy = yy
    svg = f"""
    <svg viewBox="0 0 320 220" width="100%" height="220" style="background:#fffaf3;border:1px solid #e9dcc9;border-radius:16px;">
      <line x1="30" y1="190" x2="290" y2="190" stroke="#98795d"/>
      <line x1="30" y1="190" x2="30" y2="30" stroke="#98795d"/>
      <line x1="30" y1="190" x2="250" y2="190" stroke="#c55a11" stroke-width="4"/>
      <line x1="30" y1="190" x2="{30 + 180*yx:.1f}" y2="{190 - 140*yy:.1f}" stroke="#0e7490" stroke-width="4"/>
      <line x1="30" y1="190" x2="{30 + 180*zx:.1f}" y2="{190 - 140*zy:.1f}" stroke="#15803d" stroke-width="4"/>
      <text x="252" y="182" fill="#c55a11">v_i</text>
      <text x="{34 + 180*yx:.1f}" y="{186 - 140*yy:.1f}" fill="#0e7490">Y</text>
      <text x="{34 + 180*zx:.1f}" y="{186 - 140*zy:.1f}" fill="#15803d">Z</text>
    </svg>
    """
    explanation = mo.md(
        f"""
        ## 1. 直觉入口

        当前设置下，`cos(Y, v_i) = {cosine.value:.2f}`，`alpha = {alpha.value:.2f}`。  
        XSA 做的事情是把 `Y` 在 self-value `v_i` 方向上的分量剔除，得到 `Z = Y - alpha * proj_{{v_i}}(Y)`。
        """
    )
    mo.vstack([explanation, mo.Html(svg)])
    return


@app.cell
def _(mo):
    train_curves, train_path = load_json_with_fallback("train_curves.json")
    diag_curves, diag_path = load_json_with_fallback("diag_bias_by_layer.json")
    soft_alpha, alpha_path = load_json_with_fallback("soft_xsa_alpha_sweep.json")
    seq_len, seq_path = load_json_with_fallback("seq_len_sweep.json")
    layer_selective, layer_path = load_json_with_fallback("layer_selective_sweep.json")
    mo.md(
        f"""
        ## 2. 数据来源

        当前 notebook 使用的 artifact 路径：

        - `{train_path}`
        - `{diag_path}`
        - `{alpha_path}`
        - `{seq_path}`
        - `{layer_path}`
        """
    )
    return alpha_path, diag_curves, layer_path, layer_selective, mo, seq_len, soft_alpha, train_curves


@app.cell
def _(mo, train_curves):
    _train_rows = []
    for _train_run in train_curves["runs"]:
        history = _train_run["history"]
        last = history[-1]
        _train_rows.append(
            [
                _train_run["label"],
                f"{_train_run['summary']['best_val_loss']:.3f}",
                f"{last['mfu']:.2f}" if last["mfu"] else "n/a",
            ]
        )
    # Rebuild the chart series against the merged points for simplicity.
    _merged_points = []
    max_points = max(len(run["history"]) for run in train_curves["runs"])
    for idx in range(max_points):
        _point = {"iter": train_curves["runs"][0]["history"][idx]["iter"]}
        for _curve_run in train_curves["runs"]:
            if idx < len(_curve_run["history"]):
                _point[f"{_curve_run['label']}_val_loss"] = _curve_run["history"][idx]["val_loss"]
        _merged_points.append(_point)
    _chart = line_chart_svg(
        _merged_points,
        "iter",
        [
            (f"{_curve_run['label']} val loss", f"{_curve_run['label']}_val_loss", color)
            for _curve_run, color in zip(train_curves["runs"], ["#b45309", "#15803d"])
        ],
    )
    mo.vstack(
        [
            mo.md("## 3. 主实验结果"),
            mo.Html(_chart),
            mo.Html(html_table(["Run", "Best val loss", "MFU (%)"], _train_rows)),
        ]
    )
    return


@app.cell
def _(diag_curves, mo):
    _diag_rows = []
    for _diag_run in diag_curves["runs"]:
        for _diag_layer in _diag_run["layers"]:
            _diag_rows.append(
                [
                    _diag_run["label"],
                    _diag_layer["layer_idx"],
                    f"{_diag_layer['diag_attn_mean']:.3f}",
                    f"{_diag_layer['cos_y_vi_mean']:.3f}",
                    f"{_diag_layer['cos_z_vi_mean']:.3f}",
                ]
            )
    mo.vstack(
        [
            mo.md("## 4. 论文现象复现"),
            mo.Html(
                html_table(
                    ["Run", "Layer", "diag a_ii", "cos(Y, v_i)", "cos(Z, v_i)"],
                    _diag_rows,
                )
            ),
        ]
    )
    return


@app.cell
def _(layer_selective, mo, seq_len, soft_alpha):
    _seq_rows = [
        [point["seq_len"], f"{point['baseline_val_loss']:.3f}", f"{point['xsa_val_loss']:.3f}", f"{point['delta']:.3f}"]
        for point in seq_len["points"]
    ]
    _alpha_rows = [[point["alpha"], f"{point['val_loss']:.3f}"] for point in soft_alpha["points"]]
    _layer_rows = [[point["mode"], f"{point['val_loss']:.3f}"] for point in layer_selective["points"]]
    mo.vstack(
        [
            mo.md("## 5. Extension 结果"),
            mo.Html(html_table(["Seq len", "Baseline", "XSA", "Gain"], _seq_rows)),
            mo.Html(html_table(["Alpha", "Best val loss"], _alpha_rows)),
            mo.Html(html_table(["Layer mode", "Best val loss"], _layer_rows)),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 6. Takeaways

        - XSA 的核心价值是抑制 attention 输出沿 self-value 的捷径分量，让参数容量更多用在 context mixing 上。
        - 如果长上下文 sweep 的收益随 `seq_len` 增大而扩大，这就是最适合比赛的主叙事。
        - `alpha` 扫描和 layer-selective XSA 是最值得扩展成“作者外延”的两个实验点。
        """
    )
    return


if __name__ == "__main__":
    app.run()
