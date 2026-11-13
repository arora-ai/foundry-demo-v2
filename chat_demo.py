"""
Chat Completions Demo - Azure OpenAI vs Foundry Local
======================================================
Same code, same API - just change the endpoint!
"""

from openai import AzureOpenAI, OpenAI

# =============================================================================
# STEP 1: Azure OpenAI (Cloud) - Uncomment this section to use Azure
# =============================================================================

# client = AzureOpenAI(
#     azure_endpoint="https://YOUR-RESOURCE.openai.azure.com/",
#     api_key="YOUR-API-KEY",
#     api_version="2024-02-15-preview"
# )
# MODEL = "gpt-4o-mini"  # Your deployment name

# =============================================================================
# STEP 2: Foundry Local - Comment above, uncomment this to switch to local
# =============================================================================

client = OpenAI(
    base_url="http://127.0.0.1:59624/v1",
    api_key="not-needed"
)
MODEL = "qwen2.5-0.5b-instruct-generic-cpu:4"  # Full model ID

# =============================================================================
# THE SAME CHAT COMPLETIONS CODE - Works with BOTH!
# =============================================================================

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Be brief."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    temperature=0.7,
    max_tokens=100
)

print("Model:", MODEL)
print("Response:", response.choices[0].message.content)
