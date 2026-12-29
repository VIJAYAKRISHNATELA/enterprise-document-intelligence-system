from config import client

print("\nAVAILABLE GEMINI GENERATION MODELS\n")

for model in client.models.list():

    name = model.name

    if "generateContent" in (model.supported_actions or []):
        print(name)