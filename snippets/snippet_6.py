client.invoke_model(
    modelId="anthropic.claude-3-sonnet",
    body=json.dumps({"messages": [...], "temperature": 0.0})
)