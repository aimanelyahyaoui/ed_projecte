import os
import cfg


class ImageFiles:

    def __init__(self):
        self.current_files = set()
        self.previous_files = set()

    def reload_fs(self, path: str) -> None:
        self.previous_files = self.current_files
        self.current_files = set()
        if not path or not os.path.isdir(path):
            return
        scan_root = cfg.ROOT_DIR if os.path.realpath(path) == cfg.get_root() else path
        for dirpath, _dirnames, filenames in os.walk(scan_root):
            for filename in filenames:
                if filename.lower().endswith(".png"):
                    full_path = os.path.normpath(os.path.join(dirpath, filename))
                    if os.path.isfile(full_path):
                        self.current_files.add(full_path)

    def files_added(self) -> list:
        return list(self.current_files - self.previous_files)

    def files_removed(self) -> list:
        return list(self.previous_files - self.current_files)

    def __len__(self):
        return len(self.current_files)

    def __str__(self):
        return (
            f"ImageFiles: {len(self.current_files)} fitxers "
            f"({len(self.files_added())} afegits, "
            f"{len(self.files_removed())} eliminats)"
        )
