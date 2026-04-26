from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


DEFAULT_DEMAND_FILE = Path(__file__).resolve().parent / "demand.npz"
DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent / "demand_modified.npz"
DEFAULT_PREVIEW_FILE = Path(__file__).resolve().parent / "demand_modified_preview.xlsx"


def transform_demand(demand: np.ndarray) -> np.ndarray:
    reduced_demand = demand.astype(np.float32) - np.float32(20)
    max_reduced_demand = float(np.max(reduced_demand))

    if max_reduced_demand <= 0:
        raise ValueError("Cannot normalize demand because the max value after subtracting 20 is <= 0.")

    normalized_demand = reduced_demand / np.float32(max_reduced_demand) * np.float32(200)
    shifted_demand = normalized_demand + np.float32(20)
    return shifted_demand / np.float32(np.max(shifted_demand)) * np.float32(200)


def get_excel_column_name(column_index: int) -> str:
    column_name = ""
    current_index = column_index

    while current_index:
        current_index, remainder = divmod(current_index - 1, 26)
        column_name = chr(65 + remainder) + column_name

    return column_name


def get_excel_cell_xml(value: Any, row_index: int, column_index: int) -> str:
    cell_ref = f"{get_excel_column_name(column_index)}{row_index}"

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (int, float)) and np.isfinite(value):
        return f'<c r="{cell_ref}"><v>{value}</v></c>'

    escaped_value = escape(str(value))
    return f'<c r="{cell_ref}" t="inlineStr"><is><t>{escaped_value}</t></is></c>'


def get_excel_row_xml(values: list[Any], row_index: int) -> str:
    cells = [get_excel_cell_xml(value, row_index, column_index) for column_index, value in enumerate(values, start=1)]
    return f'<row r="{row_index}">{"".join(cells)}</row>'


def save_preview_xlsx(
    output_path: Path,
    ids: np.ndarray,
    gender: np.ndarray,
    dates: np.ndarray,
    demand: np.ndarray,
    preview_rows: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    headers = ["product_id", "gender", *dates.tolist()]
    rows = [get_excel_row_xml(headers, 1)]

    for row_offset in range(min(preview_rows, demand.shape[0])):
        rows.append(
            get_excel_row_xml(
                [
                    ids[row_offset],
                    gender[row_offset],
                    *demand[row_offset].tolist(),
                ],
                row_offset + 2,
            )
        )

    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows)}</sheetData>'
        "</worksheet>"
    )

    with ZipFile(output_path, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            "</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
            'Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
            'Target="docProps/app.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="preview" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        archive.writestr(
            "docProps/core.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            "<dc:creator>modify_demand_npz.py</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{created_at}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{created_at}</dcterms:modified>'
            "</cp:coreProperties>",
        )
        archive.writestr(
            "docProps/app.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            "<Application>Python</Application>"
            "</Properties>",
        )


def load_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Subtract 20 from demand, normalize the global max to 200, add 20 back, "
            "and save a transformed .npz plus an Excel preview."
        )
    )
    parser.add_argument("--file", type=Path, default=DEFAULT_DEMAND_FILE, help="Input .npz file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Output .npz file.")
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW_FILE, help="Output .xlsx preview file.")
    parser.add_argument("--preview-rows", type=int, default=10, help="Number of product rows to preview.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    archive_data = load_archive(args.file)
    required_keys = {"ids", "gender", "dates", "demand"}
    missing_keys = required_keys - set(archive_data)

    if missing_keys:
        raise KeyError(f"Missing required .npz keys: {', '.join(sorted(missing_keys))}")

    original_demand = archive_data["demand"]
    transformed_demand = transform_demand(original_demand)
    archive_data["demand"] = transformed_demand

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **archive_data)
    save_preview_xlsx(
        output_path=args.preview,
        ids=archive_data["ids"],
        gender=archive_data["gender"],
        dates=archive_data["dates"],
        demand=transformed_demand,
        preview_rows=args.preview_rows,
    )

    print(f"Loaded: {args.file}")
    print(f"Original demand min/max: {float(np.min(original_demand)):.6f} / {float(np.max(original_demand)):.6f}")
    print(f"Modified demand min/max: {float(np.min(transformed_demand)):.6f} / {float(np.max(transformed_demand)):.6f}")
    print(f"Saved modified .npz: {args.output}")
    print(f"Saved Excel preview: {args.preview}")


if __name__ == "__main__":
    main()
