"""Configurable training/evaluation on an authorized caller-owned NPZ manifest.

This utility does not contain study membership, calibration records or data.
It is a reusable recipe, not a reconstruction of an unavailable cohort.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .models import SegmentationModel, load_model, configure_inference
from .preprocessing import load_prepared, model_input, crop_origin, native_prediction
from .losses import make_loss
from .features import feature_image
from .measurements import segmentation_metrics, waveform, measurement_errors


def manifest_records(path, partitions):
    path = Path(path).resolve()
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("dataset manifest must be a nonempty JSON list")
    result, seen = [], set()
    for r in records:
        if not isinstance(r, dict) or not {"path", "partition"} <= set(r) or r["partition"] not in ("train", "validation", "test"):
            raise ValueError("each entry needs path and explicit train/validation/test partition")
        sample = (path.parent/str(r["path"])).resolve()
        if sample in seen:
            raise ValueError("a file cannot appear twice or in multiple partitions")
        seen.add(sample)
        if r["partition"] in partitions:
            result.append({"path": sample, "partition": r["partition"], "crop": r.get("crop")})
    if any(not any(r["partition"] == p for r in result) for p in partitions):
        raise ValueError("each requested partition must be explicitly present")
    return result


def prepared_training_case(record, require_field, input_mode="full"):
    data = load_prepared(record["path"])
    phase, mag = data["phase01"], data["magnitude"]
    top, left = crop_origin(phase.shape[1:], record.get("crop"))
    if "mask" not in data or np.iscomplexobj(data["mask"]) or data["mask"].shape != phase.shape[1:] or not np.isin(data["mask"], [0, 1]).all() or not data["mask"].any():
        raise ValueError("training/evaluation needs a nonempty binary native reference mask")
    full_mask = data["mask"]
    mask = full_mask[top:top+80, left:left+80]
    if int(mask.sum()) != int(full_mask.sum()):
        raise ValueError("explicit training ROI must contain the complete reference mask")
    field = data.get("flow_field")
    if field is None and require_field:
        raise ValueError("flow objectives require a shared calibrated/background-corrected flow_field in mL/s per pixel")
    if field is None:
        field = np.zeros_like(phase, dtype=np.float64)
    if np.iscomplexobj(field) or field.shape != phase.shape or not np.isfinite(field).all():
        raise ValueError("flow_field must be real, match32×H×W and remain finite")
    native = np.concatenate((phase, mag), axis=0) if input_mode == "full" else feature_image(phase, mag, input_mode)
    raw = torch.from_numpy(native[:, top:top+80, left:left+80].copy()).float()
    return {"data": data, "origin": (top, left), "raw": raw, "input_mode": input_mode,
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "field": torch.from_numpy(field[:, top:top+80, left:left+80].copy()).float()}


def training_scales(cases):
    if not cases:
        raise ValueError("training cases are required to estimate fixed scales")
    sums, counts = {g: 0. for g in (1, 2, 4)}, {g: 0 for g in (1, 2, 4)}
    for case in cases:
        weighted = (case["field"]*case["mask"]).double()
        for g in (1, 2, 4):
            q = weighted.reshape(32, g, 80//g, g, 80//g).sum(dim=(2, 4))
            sums[g] += float(q.square().sum()); counts[g] += q.numel()
    result = {g: float(np.sqrt(sums[g]/counts[g])) for g in sums}
    if any(not np.isfinite(v) or v <= 0 for v in result.values()):
        raise ValueError("reference training waveforms must have positive pooled RMS at every grid")
    return result


def augment(case, generator):
    raw, mask, field = case["raw"].clone(), case["mask"].clone(), case["field"].clone()
    shift = int(torch.randint(32, (), generator=generator))
    if case["input_mode"] == "full":
        raw = torch.cat((torch.roll(raw[:32], shift, 0), torch.roll(raw[32:], shift, 0)))
    field = torch.roll(field, shift, 0)
    for dimension in (1, 2):
        if float(torch.rand((), generator=generator)) < .5:
            raw, mask, field = (x.flip(dimension) for x in (raw, mask, field))
    angle = float(torch.rand((), generator=generator)*30-15)*np.pi/180
    tx, ty = (float(torch.rand((), generator=generator)*8-4) for _ in range(2))
    theta = torch.tensor([[np.cos(angle), -np.sin(angle), 2*tx/80], [np.sin(angle), np.cos(angle), 2*ty/80]], dtype=torch.float32)
    grid = F.affine_grid(theta[None], (1, 1, 80, 80), align_corners=False)
    raw = F.grid_sample(raw[None], grid, mode="bilinear", align_corners=False)[0]
    field = F.grid_sample(field[None], grid, mode="bilinear", align_corners=False)[0]
    mask = F.grid_sample(mask[None], grid, mode="nearest", align_corners=False)[0]
    raw += torch.randn(raw.shape, generator=generator)*.01
    return (raw-raw.mean())/(raw.std(correction=1)+1e-8), mask, field


def train(manifest, output, architecture="conventional", objective="local_global", epochs=60, batch_size=4,
          learning_rate=.001, seed=0, device="cpu", augmentation=False, input_mode="full"):
    output = Path(output)
    if output.exists():
        raise FileExistsError("training output must be a new directory")
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("positive epochs, batch size and learning rate are required")
    records = manifest_records(manifest, ("train", "validation"))
    cases = {p: [prepared_training_case(r, objective != "dice", input_mode) for r in records if r["partition"] == p] for p in ("train", "validation")}
    scales = training_scales(cases["train"]) if objective != "dice" else {1: 1., 2: 1., 4: 1.}
    torch.manual_seed(seed); configure_inference()
    model = SegmentationModel(architecture, input_mode).to(device)
    with torch.no_grad(): model.backbone.outc.bias.fill_(float(np.log(.02/.98)))
    loss = make_loss(objective, scales[1], scales)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(seed)
    output.mkdir(parents=True)
    config = {"architecture": architecture, "objective": objective, "input_mode": input_mode, "epochs": epochs, "batch_size": batch_size,
              "learning_rate": learning_rate, "augmentation": augmentation, "training_seed": seed,
              "q_scale_mL_s": scales[1], "regional_scales_mL_s": scales,
              "checkpoint_rule": "minimum clean validation pure Dice loss", "threshold": .5}
    (output/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    best = float("inf")
    history = []
    for epoch in range(1, epochs+1):
        model.train(); total, seen = 0., 0
        order = torch.randperm(len(cases["train"]), generator=rng).tolist()
        for start in range(0, len(order), batch_size):
            batch = []
            for index in order[start:start+batch_size]:
                case = cases["train"][index]
                batch.append(augment(case, rng) if augmentation else
                    ((case["raw"]-case["raw"].mean())/(case["raw"].std(correction=1)+1e-8), case["mask"], case["field"]))
            x, mask, field = [torch.stack([item[i] for item in batch]).to(device) for i in range(3)]
            optimizer.zero_grad(set_to_none=True)
            value, _ = loss(model(x), mask, field, epoch=epoch)
            if not torch.isfinite(value):
                raise ValueError("training loss is nonfinite; no invalid update will be saved")
            value.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("training gradient is nonfinite; no invalid update will be saved")
            optimizer.step()
            if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
                raise ValueError("training model state became nonfinite")
            total += float(value.detach())*len(batch); seen += len(batch)
        model.eval(); validation = []
        with torch.inference_mode():
            for case in cases["validation"]:
                x = model_input(case["data"]["phase01"], case["data"]["magnitude"], case["origin"], input_mode)[None].to(device)
                p = torch.sigmoid(model(x)); mask = case["mask"][None].to(device)
                validation.append(float(1-(2*(p*mask).sum()+1e-5)/((p+mask).sum()+1e-5)))
        score = float(np.mean(validation))
        if not np.isfinite(score):
            raise ValueError("validation Dice loss is nonfinite; no invalid checkpoint will be saved")
        if score < best-1e-8:
            best = score
            torch.save({k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}, output/"best_model.pt")
        history.append({"epoch": epoch, "training_loss": total/seen, "validation_Dice_loss": score})
    with (output/"history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    if not (output/"best_model.pt").is_file():
        raise RuntimeError("no finite validation checkpoint was produced")
    return config


def evaluate(manifest, weights, output, architecture="conventional", partition="test", device="cpu", input_mode="full"):
    output = Path(output)
    if output.exists(): raise FileExistsError("evaluation output must be a new directory")
    records = manifest_records(manifest, (partition,))
    configure_inference(); model = load_model(weights, architecture, device, input_mode=input_mode)
    rows = []
    for index, record in enumerate(records):
        case = prepared_training_case(record, require_field=False, input_mode=input_mode)
        data = case["data"]; result = native_prediction(model, data, case["origin"], device)
        spacing = np.asarray(data.get("pixel_spacing_mm", [1., 1.]), dtype=float)
        if spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("valid pixel spacing is required")
        metrics = segmentation_metrics(result["mask_native"], data["mask"], float(np.prod(spacing)))
        if "pixel_spacing_mm" not in data:
            metrics = {k: v for k, v in metrics.items() if not k.endswith("mm2")}
        row = {"sample_index": index, "partition": partition, "physical_area_available": "pixel_spacing_mm" in data, **metrics}
        if "flow_field" in data:
            if "period_s" not in data:
                raise ValueError("physical waveform evaluation needs period_s")
            row.update(measurement_errors(waveform(data["flow_field"], result["mask_native"]), waveform(data["flow_field"], data["mask"]), float(data["period_s"])))
        rows.append(row)
    output.mkdir(parents=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output/"per_sample.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return {"samples": len(rows), "empty_predictions": sum(row["predicted_pixels"] == 0 for row in rows)}
