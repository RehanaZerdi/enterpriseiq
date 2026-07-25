# fix_qdrant_index.py - project root mein banao
from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType
from dotenv import load_dotenv
import os

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

tenants = ["techcorp", "medicare", "finbank"]

for tenant in tenants:
    client.create_payload_index(
        collection_name=tenant,
        field_name="tenant_id",
        field_schema=PayloadSchemaType.KEYWORD
    )
    print(f"Index created for {tenant}")

print("All indexes created successfully!")