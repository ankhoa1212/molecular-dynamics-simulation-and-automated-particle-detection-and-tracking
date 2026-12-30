"""Errors whose message is meant for the person using the tool."""


class LabelerError(Exception):
    """Something the user can act on. The message names the file and the problem."""


class SetError(LabelerError):
    """A label set can't be opened at all."""


class FrameError(LabelerError):
    """One frame's image, labels or corrections can't be read in full, so it can't be edited."""


class ActionError(LabelerError):
    """An edit that makes no sense for the frame, such as moving a particle that isn't there."""


class ConflictError(LabelerError):
    """An edit based on labels that have changed since the page loaded them."""
