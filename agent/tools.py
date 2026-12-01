# agent/tools.py

from pathlib import Path
from langchain_core.tools import tool
from ultralytics import YOLO
from typing import Literal
import operator
import torch

from agent.store import put_object, get_object

model = YOLO("yolo11s-obb.pt")


@tool
def detect_objects(image_path: str) -> dict:
    """Detect objects in an aerial image using YOLO-OBB.

    Runs object detection inference and stores the complete detection
    result in the shared object store.

    Detections are sorted in descending order of confidence.
    The first detection has the highest confidence score.

    Args:
        image_path: Path to an existing aerial image.

    Returns:
        dict containing:
            key: Identifier of the stored detection result.
            type: Type of the stored object (detection_result).
            total_objects: Total number of detected objects.
            image: Source image filename.

        Use the returned key with get_metadata to retrieve metadata
        or inspect_object to retrieve individual detections.

        Returns an error dictionary if the image cannot be found.
    """
    path = Path(image_path)

    if not path.is_file():
        return {"error": f"Image not found: {image_path}"}

    result = model.predict(
        source=str(path),
        imgsz=1024,
        conf=0.25,
        device=0,
        verbose=False,
        save=False
    )[0]

    # make sure that objects are already sorted by confidence
    indices = result.obb.conf.argsort(descending=True, stable=True)
    result = result[indices]

    key = put_object(
        data=result.cpu(),
        object_type="detection_result",
        source="detect_objects",
    )

    return {
        "key": key,
        "type": "detection_result",
        "total_objects": len(result.obb),
        "image": path.name,
    }


@tool
def inspect_object(key: str, limit: int = 5) -> dict:
    """
    Returns detections in their existing stored order.
    No additional sorting is performed.

    Args:
        key: Identifier of a stored detection result.
        limit: Maximum number of detections to preview (0-20).

    Returns:
        dict containing:
            key: Identifier of the stored object.
            total_objects: Total number of detections.
            image_shape: Original image dimensions (height, width).
            preview: List of detections, each containing:
                name: Predicted class name.
                class: Numerical class ID.
                confidence: Detection confidence score.
                box: Four oriented bounding box corner coordinates
                    (x1, y1, ..., x4, y4) in pixels.

        Returns an error dictionary if the key is invalid or
        the stored object type is unsupported.
    """
    try:
        entry = get_object(key)
    except KeyError as e:
        return {"error": str(e)}

    if entry["type"] != "detection_result":
        return {"error": "Unsupported object type"}

    result = entry["data"]
    limit = max(0, min(limit, 20))

    return {
        "key": key,
        "total_objects": len(result.obb),
        "image_shape": result.orig_shape,
        "preview": result[:limit].summary(),
    }


@tool
def get_metadata(key: str) -> dict:
    """Retrieve descriptive metadata about a stored object.

    Use this tool to discover the image dimensions, supported object
    classes, number of detections, and available bounding box formats
    before performing further analysis.

    Does not run model inference or return individual detections.

    Args:
        key: Identifier of a stored object.

    Returns:
        For a detection_result, returns a dict containing:
            key: Identifier of the stored object.
            type: Type of the stored object.
            image: Dictionary containing the source image path,
                height, and width in pixels.
            classes: Mapping of supported class IDs to class names.
                Includes all classes supported by the detector,
                not just classes detected in the image.
            num_classes: Number of supported object classes.
            total_objects: Total number of detected objects.
            bounding_box_formats: Dictionary describing all available
                bounding box representations (xywhr, xyxyxyxy,
                xyxyxyxyn, xyxy), including their dimensions,
                coordinate conventions, and units.
            coordinate_origin: Origin of the image coordinate system.

        Returns an error dictionary if the key is invalid or the
        stored object type is unsupported.
    """
    try:
        entry = get_object(key)
    except KeyError as e:
        return {"error": str(e)}

    if entry["type"] != "detection_result":
        return {"error": "Unsupported object type"}

    result = entry["data"]

    return {
    "key": key,
    "type": entry["type"],
    "image": {
        "path": result.path,
        "height": result.orig_shape[0],
        "width": result.orig_shape[1],
    },
    "classes": result.names,
    "num_classes": len(result.names),
    "total_objects": len(result.obb),
    "bounding_box_formats": {
        "xywhr": {
            "fields": ["cx", "cy", "w", "h", "r"],
            "shape": [5],
            "coordinate_units": "pixels",
            "rotation_units": "radians",
        },
        "xyxyxyxy": {
            "description": "Four oriented bounding box corners",
            "shape": [4, 2],
            "coordinate_units": "pixels",
        },
        "xyxyxyxyn": {
            "description": "Four normalized bounding box corners",
            "shape": [4, 2],
            "coordinate_units": "normalized",
        },
        "xyxy": {
            "fields": ["xmin", "ymin", "xmax", "ymax"],
            "shape": [4],
            "coordinate_units": "pixels",
        },
    },
    "coordinate_origin": "top-left",
}


@tool
def slice_objects(
    key: str,
    start: int = 0,
    stop: int | None = None,
) -> dict:
    """Select a range of detections from a stored detection result.

    Uses zero-based Python slicing with an inclusive start and
    exclusive stop. Preserves the existing detection order.

    Args:
        key: Identifier of a stored detection result.
        start: Starting index (inclusive).
        stop: Ending index (exclusive). None selects through the end.

    Returns:
        key: Identifier of the new detection result.
        type: Type of the stored object.
        source_key: Identifier of the original detection result.
        total_objects: Number of selected detections.
    """
    try:
        entry = get_object(key)
    except KeyError as e:
        return {"error": str(e)}

    if entry["type"] != "detection_result":
        return {"error": "Unsupported object type"}

    result = entry["data"]
    sliced_result = result[start:stop]

    new_key = put_object(
        data=sliced_result,
        object_type="detection_result",
        source="slice_objects",
    )

    return {
        "key": new_key,
        "type": "detection_result",
        "source_key": key,
        "total_objects": len(sliced_result.obb),
    }

@tool
def filter_objects_by_confidence(
    key: str,
    threshold: float,
    comparison: Literal[">", ">=", "<", "<=", "==", "!="],
) -> dict:
    """Filter detections by their confidence scores.
    
    Retains detections whose confidence scores satisfy the
    specified comparison against the threshold.
    Preserves the relative ordering of retained detections.

    Args:
        key: Identifier of a stored detection result.
        threshold: Confidence threshold between 0 and 1.
        comparison: Comparison operator applied as
            confidence <comparison> threshold.
            Supported operators are:
                ">": Strictly greater than.
                ">=": Greater than or equal to.
                "<": Strictly less than.
                "<=": Less than or equal to.
                "==": Equal to.
                "!=": Not equal to.
            Use the exact operator symbols listed above.
            Do not use HTML-escaped representations such as
            "&gt;" or "&lt;".

    Returns:
        key: Identifier of the filtered detection result.
        type: Type of the stored object.
        source_key: Identifier of the original detection result.
        total_objects: Number of detections satisfying the condition.
    """
    try:
        entry = get_object(key)
    except KeyError as e:
        return {"error": str(e)}

    if entry["type"] != "detection_result":
        return {"error": "Unsupported object type"}

    if not 0 <= threshold <= 1:
        return {"error": "Confidence threshold must be between 0 and 1"}

    result = entry["data"]

    comparisons = {
        ">": operator.gt,
        ">=": operator.ge,
        "<": operator.lt,
        "<=": operator.le,
        "==": operator.eq,
        "!=": operator.ne,
    }

    mask = comparisons[comparison](result.obb.conf, threshold)
    filtered_result = result[mask]

    new_key = put_object(
        data=filtered_result,
        object_type="detection_result",
        source="filter_objects_by_confidence",
    )

    return {
        "key": new_key,
        "type": "detection_result",
        "source_key": key,
        "total_objects": len(filtered_result.obb),
    }


@tool
def filter_objects_by_class(
    key: str,
    class_names: list[str],
) -> dict:
    """Filter detections by their predicted object classes.

    Retains detections belonging to any of the specified classes.
    Preserves the relative ordering of retained detections.
    Use get_metadata to discover supported class names.

    Args:
        key: Identifier of a stored detection result.
        class_names: List of class names to retain. Class names
            must match those supported by the detection model.

    Returns:
        key: Identifier of the filtered detection result.
        type: Type of the stored object.
        source_key: Identifier of the original detection result.
        total_objects: Number of retained detections.
    """
    try:
        entry = get_object(key)
    except KeyError as e:
        return {"error": str(e)}

    if entry["type"] != "detection_result":
        return {"error": "Unsupported object type"}

    result = entry["data"]

    name_to_id = {
        name: idx for idx, name in result.names.items()
    }

    invalid_names = set(class_names) - set(name_to_id)

    if invalid_names:
        return {"error": f"Unknown classes: {sorted(invalid_names)}"}

    class_ids = [name_to_id[name] for name in class_names]

    mask = torch.isin(
        result.obb.cls,
        result.obb.cls.new_tensor(class_ids),
    )

    filtered_result = result[mask]

    new_key = put_object(
        data=filtered_result,
        object_type="detection_result",
        source="filter_objects_by_class",
    )

    return {
        "key": new_key,
        "type": "detection_result",
        "source_key": key,
        "total_objects": len(filtered_result.obb),
    }