"""Domain exceptions. Mapped to problem+json in exactly one place (api/problem.py)."""


class BondcalError(Exception):
    """Base class for domain errors."""


class ValidationFailed(BondcalError):
    def __init__(self, errors: list[dict]) -> None:
        super().__init__(f"{len(errors)} validation errors")
        self.errors = errors


class ModelNotReady(BondcalError):
    """No verified model is loaded."""


class ArtifactTampered(BondcalError):
    """An artifact file does not match the sha256 recorded in card.json."""


class UnknownRequest(BondcalError):
    """An observation references a request_id that was never served."""


class DuplicateObservation(BondcalError):
    """An observation for this request_id already exists."""
