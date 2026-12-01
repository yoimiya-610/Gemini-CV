"""On-disk forms of the stage-one Synthetic Data, generated reproducibly by pytest."""

import csv
from pathlib import Path

from openpyxl import Workbook

from echem_screening.io import ElectrochemData


def write_synthetic_acquisition(
    path: Path, data: ElectrochemData, *, missing_indices: tuple[int, ...] = (), current_unit: str = "µA",
) -> Path:
    """Use distinct instrument-like layouts and convert the reference truth to source units."""
    header = ["Elapsed time (ms)", "Ewe/mV", f"<I>/{current_unit}"]
    if data.cycle is not None:
        header.append("cycle number")
    header.extend(["Scan rate (mV s⁻¹)", "Electrode area [mm²]", "Reference electrode",
                   "OCP/mV", "Ru [kΩ]", "iR compensation status", "dataset_kind"])
    rows = []
    for index, (time, voltage, current) in enumerate(zip(data.time_s, data.potential_v, data.current_a)):
        row = [float(time * 1e3), float(voltage * 1e3), None if index in missing_indices else float(current * 1e6)]
        if data.cycle is not None:
            row.append(int(data.cycle[index]))
        metadata = data.metadata
        row.extend([
            metadata.scan_rate_v_s * 1e3 if index == 0 and metadata.scan_rate_v_s is not None else None,
            metadata.electrode_area_cm2 * 1e2 if index == 0 and metadata.electrode_area_cm2 is not None else None,
            metadata.reference_electrode if index == 0 else None,
            metadata.ocp_v * 1e3 if index == 0 and metadata.ocp_v is not None else None,
            metadata.uncompensated_resistance_ohm / 1e3 if index == 0 and metadata.uncompensated_resistance_ohm is not None else None,
            metadata.ir_compensation_status if index == 0 else None,
            "Synthetic Data",
        ])
        rows.append(row)

    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Acquisition"
        for row in (header, *rows):
            sheet.append(row)
        workbook.save(path)
        workbook.close()
    else:
        delimiter, encoding = (";", "utf-16") if suffix == ".txt" else (",", "utf-8-sig")
        with path.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream, delimiter=delimiter)
            writer.writerow(header)
            writer.writerows(rows)
    return path
