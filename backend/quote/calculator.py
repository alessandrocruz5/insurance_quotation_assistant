"""Deterministic dummy pricing formulas for ShieldBase quotes."""

from backend.quote.schemas import AutoQuoteData, HomeQuoteData, LifeQuoteData


def calculate_auto(data: AutoQuoteData) -> float:
    base = 500
    rate = (2024 - data.vehicle_year) * 5
    rate += max(0, (25 - data.driver_age)) * 20
    rate += {"clean": 0, "minor": 100, "major": 300}[data.driving_history]
    multiplier = {"basic": 1.0, "standard": 1.3, "comprehensive": 1.6}[data.coverage_level]
    return round((base + rate) * multiplier, 2)


def calculate_home(data: HomeQuoteData) -> float:
    base = data.estimated_value * 0.005
    multiplier = {"basic": 1.0, "standard": 1.25, "comprehensive": 1.5}[data.coverage_level]
    return round(base * multiplier, 2)


def calculate_life(data: LifeQuoteData) -> float:
    base = data.coverage_amount * 0.002
    age_surcharge = max(0, (data.age - 30)) * 0.0001 * data.coverage_amount
    health_mult = {"excellent": 0.9, "good": 1.0, "fair": 1.2, "poor": 1.5}[data.health_status]
    term_factor = data.term_years / 10
    return round((base + age_surcharge) * health_mult * term_factor, 2)
