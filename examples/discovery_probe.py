"""The probe client moved into the package. Use aivudu.probe in new scripts."""

from aivudu.probe import Lab, open_lab

__all__ = ["Lab", "open_lab"]
