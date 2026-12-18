# Error bersama


class ModelNotFoundError(FileNotFoundError):
    """Artefak model belum ada / tidak bisa dibaca (klasik maupun YOLO)."""
