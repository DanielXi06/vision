import argparse
import json
import random
import time
from pathlib import Path

import torch
from torchvision.io import read_image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.transforms.functional import convert_image_dtype, to_pil_image
from torchvision.utils import draw_bounding_boxes


MODEL_BUILDERS = {
    "fasterrcnn_resnet50_fpn": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.DEFAULT),
    "fasterrcnn_resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Faster R-CNN predictions on random COCO val images.")
    parser.add_argument("--data-root", required=True, type=Path, help="COCO root containing val2017/")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for visualizations and JSON output")
    parser.add_argument("--model", default="fasterrcnn_resnet50_fpn", choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--num-images", default=100, type=int, help="Number of random images to visualize")
    parser.add_argument("--seed", default=42, type=int, help="Random seed for reproducible sampling")
    parser.add_argument("--score-thresh", default=0.5, type=float, help="Minimum score to draw a prediction")
    parser.add_argument("--max-detections", default=30, type=int, help="Max predictions to draw per image")
    parser.add_argument("--device", default="cuda", help="Use cuda or cpu")
    parser.add_argument("--box-width", default=3, type=int, help="Bounding box line width")
    return parser.parse_args()


def load_model(model_name, device):
    builder, weights = MODEL_BUILDERS[model_name]
    model = builder(weights=weights)
    model.eval()
    model.to(device)
    return model, weights.meta["categories"]


def find_images(data_root):
    image_dir = data_root / "val2017"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"COCO image directory not found: {image_dir}")
    image_paths = sorted(image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images found in: {image_dir}")
    return image_paths


def format_prediction(box, label, score, categories):
    category = categories[label] if 0 <= label < len(categories) else f"class_{label}"
    return {
        "box": [round(float(v), 2) for v in box],
        "label": int(label),
        "category": category,
        "score": round(float(score), 4),
    }


def draw_predictions(image_uint8, predictions, categories, score_thresh, max_detections, box_width):
    scores = predictions["scores"].detach().cpu()
    keep = torch.where(scores >= score_thresh)[0][:max_detections]
    if keep.numel() == 0:
        return image_uint8, []

    boxes = predictions["boxes"].detach().cpu()[keep]
    labels = predictions["labels"].detach().cpu()[keep]
    kept_scores = scores[keep]
    text_labels = []
    json_predictions = []
    for box, label, score in zip(boxes, labels, kept_scores):
        pred = format_prediction(box, int(label), score, categories)
        text_labels.append(f"{pred['category']} {pred['score']:.2f}")
        json_predictions.append(pred)

    drawn = draw_bounding_boxes(
        image_uint8.cpu(),
        boxes=boxes,
        labels=text_labels,
        width=box_width,
        colors="red",
    )
    return drawn, json_predictions


def main():
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(args.data_root)
    rng = random.Random(args.seed)
    sample_count = min(args.num_images, len(image_paths))
    sampled_paths = rng.sample(image_paths, sample_count)

    model, categories = load_model(args.model, device)
    records = []
    total_model_time = 0.0

    with torch.inference_mode():
        for index, image_path in enumerate(sampled_paths, 1):
            image_uint8 = read_image(str(image_path))
            model_input = convert_image_dtype(image_uint8, torch.float32).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = model([model_input])[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            model_time = time.perf_counter() - start
            total_model_time += model_time

            drawn, json_predictions = draw_predictions(
                image_uint8,
                output,
                categories,
                args.score_thresh,
                args.max_detections,
                args.box_width,
            )
            output_path = vis_dir / image_path.name
            to_pil_image(drawn).save(output_path)

            records.append(
                {
                    "image_id": int(image_path.stem),
                    "file_name": image_path.name,
                    "source_path": str(image_path),
                    "visualization_path": str(output_path),
                    "model_time_sec": round(model_time, 4),
                    "predictions": json_predictions,
                }
            )

            print(
                f"[{index:03d}/{sample_count:03d}] {image_path.name}: "
                f"{len(json_predictions)} predictions, {model_time:.3f}s"
            )

    sampled_txt = args.output_dir / "sampled_images.txt"
    sampled_txt.write_text("\n".join(path.name for path in sampled_paths) + "\n", encoding="utf-8")

    summary = {
        "model": args.model,
        "device": str(device),
        "data_root": str(args.data_root),
        "num_images": sample_count,
        "seed": args.seed,
        "score_thresh": args.score_thresh,
        "max_detections": args.max_detections,
        "avg_model_time_sec": round(total_model_time / max(sample_count, 1), 4),
        "records": records,
    }
    predictions_json = args.output_dir / "predictions.json"
    predictions_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved visualizations to: {vis_dir}")
    print(f"Saved sampled image list to: {sampled_txt}")
    print(f"Saved predictions to: {predictions_json}")


if __name__ == "__main__":
    main()
