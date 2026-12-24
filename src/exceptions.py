class SegmentationError(Exception):
    """Base exception for the Customer Segmentation application."""


class EmptyDatasetError(SegmentationError):
    """Raised when the uploaded dataset has no rows."""


class InvalidFeatureError(SegmentationError):
    """Raised when selected features are missing, non-numeric, or all-null."""


class InvalidKError(SegmentationError):
    """Raised when the requested cluster count K is outside valid bounds."""


class InsufficientSamplesError(SegmentationError):
    """Raised when usable sample count is too small for clustering."""