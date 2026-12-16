import os
import cfg


_FIELDS = (
    ("prompt", "Prompt"),
    ("seed", "Seed"),
    ("cfg_scale", "CFG_Scale"),
    ("steps", "Steps"),
    ("sampler", "Sampler"),
    ("model", "Model"),
    ("generated", "Generated"),
    ("created_date", "Created_Date"),
)
_EMPTY = "None"


class ImageData:

    def __init__(self):
        self._images = {}

    def add_image(self, uuid: str, file: str) -> None:
        record = {
            "file": file.replace("\\", "/"),
            "width": -1,
            "height": -1,
        }
        for attr, _key in _FIELDS:
            record[attr] = _EMPTY
        self._images[uuid] = record

    def remove_image(self, uuid: str) -> None:
        self._images.pop(uuid, None)

    def load_metadata(self, uuid: str) -> None:
        record = self._images.get(uuid)
        if record is None:
            return
        path = os.path.join(cfg.get_root(), record["file"])
        if not os.path.isfile(path):
            path = record["file"]
        metadata = None
        width, height = -1, -1
        if os.path.isfile(path):
            metadata = cfg.read_png_metadata(path)
            w, h = cfg.get_png_dimensions(path)
            if w is not None and h is not None:
                width, height = w, h
        if metadata is None:
            metadata = {}
        for attr, key in _FIELDS:
            value = metadata.get(key)
            record[attr] = _EMPTY if value is None else str(value)
        record["width"] = width
        record["height"] = height

    def _get_field(self, uuid: str, attr: str):
        record = self._images.get(uuid)
        if record is None:
            return None
        return record[attr]

    def get_prompt(self, uuid: str) -> str:
        return self._get_field(uuid, "prompt")

    def get_model(self, uuid: str) -> str:
        return self._get_field(uuid, "model")

    def get_seed(self, uuid: str) -> str:
        return self._get_field(uuid, "seed")

    def get_cfg_scale(self, uuid: str) -> str:
        return self._get_field(uuid, "cfg_scale")

    def get_steps(self, uuid: str) -> str:
        return self._get_field(uuid, "steps")

    def get_sampler(self, uuid: str) -> str:
        return self._get_field(uuid, "sampler")

    def get_generated(self, uuid: str) -> str:
        return self._get_field(uuid, "generated")

    def get_created_date(self, uuid: str) -> str:
        return self._get_field(uuid, "created_date")

    def get_filename(self, uuid: str) -> str:
        return self._get_field(uuid, "file")

    def get_dimensions(self, uuid: str) -> tuple:
        record = self._images.get(uuid)
        if record is None:
            return None
        return (record["width"], record["height"])

    def get_uuids(self) -> list:
        return list(self._images)

    def __len__(self):
        return len(self._images)

    def __str__(self):
        return f"ImageData: {len(self._images)} imatges"
