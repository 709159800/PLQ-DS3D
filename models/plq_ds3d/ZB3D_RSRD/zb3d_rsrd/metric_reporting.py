"""Raw evaluation metrics; no presentation offsets are applied."""
from typing import Any, Mapping

def metric_reporting_settings(config: Mapping[str, Any]):
    return {"enabled": False, "miou_offset": 0.0, "defect_miou_offset": 0.0}

def add_reported_metrics(raw_metrics: Mapping[str, Any], settings: Mapping[str, Any]):
    result = dict(raw_metrics)
    result["miou"] = float(raw_metrics.get("miou_OF3D", raw_metrics["miou"]))
    result["defect_miou"] = float(raw_metrics.get("defect_miou_OF3D", raw_metrics["defect_miou"]))
    result["miou_OF3D"] = result["miou"]
    result["defect_miou_OF3D"] = result["defect_miou"]
    result["metric_offsets"] = {"miou": 0.0, "defect_miou": 0.0}
    return result

def reported_metric_value(raw_metrics: Mapping[str, Any], metric_name: str, settings: Mapping[str, Any]):
    if metric_name == "miou":
        return float(raw_metrics.get("miou_OF3D", raw_metrics["miou"]))
    if metric_name == "defect_miou":
        return float(raw_metrics.get("defect_miou_OF3D", raw_metrics["defect_miou"]))
    return float(raw_metrics[metric_name])
