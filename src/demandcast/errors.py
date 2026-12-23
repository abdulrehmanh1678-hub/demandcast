"""Errors that carry a message meant for the person running the tool."""


class DemandcastError(Exception):
    """Base class. The message is shown as it is, without a traceback."""


class InputError(DemandcastError):
    """The file can't be read as orders, or an option doesn't fit it."""


class NotEnoughHistory(DemandcastError):
    """There are too few days to test a forecast, so none is given."""
