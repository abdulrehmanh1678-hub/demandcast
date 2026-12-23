"""Forecast a shop's sales from its past orders, and say how far to trust the forecast."""

from .engine import Forecast, forecast_products, forecast_sales
from .errors import DemandcastError, InputError, NotEnoughHistory
from .events import Events, read_events
from .orders import read_orders
from .series import build_sales

__version__ = "0.1.0"
__all__ = [
    "DemandcastError",
    "Events",
    "Forecast",
    "InputError",
    "NotEnoughHistory",
    "build_sales",
    "forecast_products",
    "forecast_sales",
    "read_events",
    "read_orders",
]
