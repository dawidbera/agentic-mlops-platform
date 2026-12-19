"""Feast entity, file source, and feature view definitions for industrial assets."""

from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String
from feast.value_type import ValueType

asset = Entity(
    name="asset",
    join_keys=["asset_id"],
    value_type=ValueType.STRING,
    description="Industrial equipment asset identifier",
)

asset_telemetry_source = FileSource(
    name="asset_telemetry_source",
    path="data/asset_telemetry.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

asset_telemetry_features = FeatureView(
    name="asset_telemetry_features",
    entities=[asset],
    ttl=timedelta(days=365),
    schema=[
        Field(name="temperature_c", dtype=Float64),
        Field(name="vibration_mm_s", dtype=Float64),
        Field(name="pressure_bar", dtype=Float64),
        Field(name="rpm", dtype=Float64),
        Field(name="operating_hours", dtype=Float64),
        Field(name="error_count_24h", dtype=Int64),
        Field(name="facility_region", dtype=String),
    ],
    online=True,
    source=asset_telemetry_source,
)

predictive_maintenance_v1 = FeatureService(
    name="predictive_maintenance_v1",
    features=[asset_telemetry_features],
)
