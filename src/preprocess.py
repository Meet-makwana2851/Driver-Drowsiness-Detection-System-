from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import keras
import numpy as np
from sklearn.model_selection import train_test_split


DEFAULT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_image_files(directory: str | Path) -> List[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
    )


def split_dataset(
    raw_dataset_dir: str | Path,
    output_dir: str | Path,
    class_names: Sequence[str] | None = None,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Dict[str, List[str]]]:
    """Split a raw dataset into train/validation/test folders."""
    raw_dir = Path(raw_dataset_dir)
    output_root = Path(output_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {raw_dir}")
    if validation_ratio <= 0 or test_ratio <= 0 or (validation_ratio + test_ratio) >= 1.0:
        raise ValueError("validation_ratio and test_ratio must be > 0 and sum to < 1.0.")

    if class_names is None:
        class_names = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())

    split_map: Dict[str, Dict[str, List[str]]] = {"train": {}, "validation": {}, "test": {}}

    for split in ("train", "validation", "test"):
        for class_name in class_names:
            (output_root / split / class_name).mkdir(parents=True, exist_ok=True)
            split_map.setdefault(split, {}).setdefault(class_name, [])

    for class_name in class_names:
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            continue

        files = list_image_files(class_dir)
        if not files:
            continue

        train_files, temp_files = train_test_split(
            files, test_size=validation_ratio + test_ratio, random_state=seed, shuffle=True
        )

        if len(temp_files) < 2:
            validation_files, test_files = temp_files, []
        else:
            validation_size = validation_ratio / (validation_ratio + test_ratio)
            validation_files, test_files = train_test_split(
                temp_files, test_size=1 - validation_size, random_state=seed, shuffle=True
            )

        for source_file in train_files:
            target = output_root / "train" / class_name / source_file.name
            shutil.copy2(source_file, target)
            split_map["train"].setdefault(class_name, []).append(str(target))

        for source_file in validation_files:
            target = output_root / "validation" / class_name / source_file.name
            shutil.copy2(source_file, target)
            split_map["validation"].setdefault(class_name, []).append(str(target))

        for source_file in test_files:
            target = output_root / "test" / class_name / source_file.name
            shutil.copy2(source_file, target)
            split_map["test"].setdefault(class_name, []).append(str(target))

    return split_map


def build_generators(
    train_dir: str | Path,
    validation_dir: str | Path,
    test_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment_data: bool = True,
):
    rescale = keras.layers.Rescaling(1.0 / 255.0)
    augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.05),
            keras.layers.RandomZoom(0.1),
            keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    train_ds = keras.utils.image_dataset_from_directory(
        str(train_dir),
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
    )
    validation_ds = keras.utils.image_dataset_from_directory(
        str(validation_dir),
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = keras.utils.image_dataset_from_directory(
        str(test_dir),
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)

    def _prepare(ds, augment=False):
        ds = ds.map(lambda x, y: (rescale(x), y))
        if augment:
            ds = ds.map(lambda x, y: (augmentation(x, training=True), y))
        return ds

    train_dataset = _prepare(train_ds, augment=augment_data)
    validation_dataset = _prepare(validation_ds, augment=False)
    test_dataset = _prepare(test_ds, augment=False)
    test_dataset.class_names = class_names

    return train_dataset, validation_dataset, test_dataset


def preprocess_image(image: np.ndarray | str | Path, target_size=(224, 224)) -> np.ndarray:
    if isinstance(image, (str, Path)):
        image_array = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if image_array is None:
            raise FileNotFoundError(f"Unable to read image: {image}")
    else:
        image_array = image

    if image_array.ndim == 2:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    elif image_array.shape[-1] == 4:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGRA2RGB)
    elif image_array.shape[-1] == 3:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(image_array, target_size)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)
