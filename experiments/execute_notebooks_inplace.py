"""Execute all notebooks/*.ipynb in-process (zero ZMQ sockets) and embed rich outputs.

Captures stdout, pandas DataFrames (HTML + text), IPython Images (PNG base64),
and matplotlib figures (PNG base64) in standard nbformat 4.5 cell outputs.
"""
from __future__ import annotations

import base64
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
import nbformat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image as IPyImage


def execute_notebook(nb_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    # Normalize cell IDs cleanly
    for idx, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{idx:02d}"

    cwd_orig = os.getcwd()
    env: dict[str, object] = {}
    exec_count = 0

    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        exec_count += 1
        cell["execution_count"] = exec_count
        outputs: list[dict] = []

        def _display(*objs) -> None:
            for obj in objs:
                if isinstance(obj, pd.DataFrame):
                    outputs.append(
                        nbformat.v4.new_output(
                            "display_data",
                            data={
                                "text/html": obj.to_html(max_rows=60, border=0),
                                "text/plain": obj.to_string(),
                            },
                        )
                    )
                elif isinstance(obj, IPyImage):
                    raw = obj.data
                    if raw is None and getattr(obj, "filename", None):
                        raw = Path(obj.filename).read_bytes()
                    if raw is not None:
                        b64 = base64.b64encode(raw).decode("ascii")
                        outputs.append(
                            nbformat.v4.new_output(
                                "display_data",
                                data={"image/png": b64, "text/plain": "<IPython.core.display.Image>"},
                            )
                        )
                else:
                    outputs.append(
                        nbformat.v4.new_output(
                            "display_data",
                            data={"text/plain": repr(obj)},
                        )
                    )

        def _show(*args, **kwargs) -> None:
            for num in plt.get_fignums():
                fig = plt.figure(num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                outputs.append(
                    nbformat.v4.new_output(
                        "display_data",
                        data={"image/png": b64, "text/plain": "<Figure>"},
                    )
                )
            plt.close("all")

        env["display"] = _display
        plt.show = _show  # type: ignore[assignment]

        buf_out = io.StringIO()
        code = cell.source
        with redirect_stdout(buf_out):
            exec(compile(code, str(nb_path), "exec"), env)

        # Ensure any un-shown matplotlib figures are closed cleanly
        plt.close("all")

        printed = buf_out.getvalue()
        if printed:
            outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=printed))

        cell["outputs"] = outputs

    os.chdir(cwd_orig)
    nbformat.write(nb, nb_path)
    total_out = sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
    print(f"[OK] Executed {nb_path.name}: {exec_count} code cells, {total_out} rich outputs ({nb_path.stat().st_size/1024:.1f} KB)")


def main() -> None:
    sys.path.insert(0, os.getcwd())
    for nb_path in sorted(Path("notebooks").glob("*.ipynb")):
        execute_notebook(nb_path)


if __name__ == "__main__":
    main()
