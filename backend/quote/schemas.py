"""Pydantic schemas for transactional quote collection."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _current_year() -> int:
    return datetime.now(timezone.utc).year


class QuoteBaseModel(BaseModel):
    """Shared strict model configuration for quote payloads."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AutoQuoteData(QuoteBaseModel):
    vehicle_year: int
    vehicle_make: str = Field(min_length=1)
    vehicle_model: str = Field(min_length=1)
    driver_age: int
    driving_history: Literal["clean", "minor", "major"]
    coverage_level: Literal["basic", "standard", "comprehensive"]

    @field_validator("vehicle_year")
    @classmethod
    def validate_vehicle_year(cls, value: int) -> int:
        if 1900 <= value <= _current_year():
            return value
        raise ValueError("vehicle_year must be between 1900 and the current year")

    @field_validator("driver_age")
    @classmethod
    def validate_driver_age(cls, value: int) -> int:
        if 16 <= value <= 100:
            return value
        raise ValueError("driver_age must be between 16 and 100")


class HomeQuoteData(QuoteBaseModel):
    property_type: Literal["house", "condo", "apartment"]
    location: str = Field(min_length=1)
    estimated_value: float
    coverage_level: Literal["basic", "standard", "comprehensive"]

    @field_validator("estimated_value")
    @classmethod
    def validate_estimated_value(cls, value: float) -> float:
        if value > 0:
            return value
        raise ValueError("estimated_value must be greater than 0")


class LifeQuoteData(QuoteBaseModel):
    age: int
    health_status: Literal["excellent", "good", "fair", "poor"]
    coverage_amount: float
    term_years: int

    @field_validator("age")
    @classmethod
    def validate_age(cls, value: int) -> int:
        if 18 <= value <= 80:
            return value
        raise ValueError("age must be between 18 and 80")

    @field_validator("coverage_amount")
    @classmethod
    def validate_coverage_amount(cls, value: float) -> float:
        if value > 0:
            return value
        raise ValueError("coverage_amount must be greater than 0")

    @field_validator("term_years")
    @classmethod
    def validate_term_years(cls, value: int) -> int:
        if 1 <= value <= 30:
            return value
        raise ValueError("term_years must be between 1 and 30")
