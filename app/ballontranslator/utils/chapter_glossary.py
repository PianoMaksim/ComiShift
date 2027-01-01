"""Glossary filenames used by the portable chapter workflow."""

from pathlib import Path
from typing import Optional, Union


CHAPTER_GLOSSARY = "术语表.txt"


def chapter_glossary_path(directory: Optional[Union[str, Path]]) -> str:
    """Return the current chapter's glossary, or an empty configuration value."""
    if directory:
        path = Path(directory) / CHAPTER_GLOSSARY
        if path.is_file():
            return str(path)
    return ""
