# Definición de métrica con histograma nativo en Azure Monitor
from azure.monitor.query import MetricsQueryClient

client = MetricsQueryClient(credential)
result = client.query(
    workspace_id=ws_id,
    metric_names=["LatencyMs"],
    aggregations=["percentile50", "percentile95", "percentile5"],
    granularity="1m",
    timespan=timedelta(hours=1),
)

# p5 se calcula nativo — sin agregación custom
p5_faithfulness = next(
    v for ts in result.metrics[0].timeseries
    for v in ts.valuations
    if v.percentile_value == 5
)