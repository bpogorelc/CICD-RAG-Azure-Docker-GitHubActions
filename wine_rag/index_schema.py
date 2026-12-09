"""Azure AI Search index definition for the hybrid wine index.

The original notebook index (``demo-index``) has id, name, grape, region,
variety, rating, notes and content. This schema keeps those fields with the
same names and adds filter tags and a dense vector field.
"""

from typing import Dict, List

from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

ID = "id"
NAME = "name"
GRAPE = "grape"
REGION = "region"
VARIETY = "variety"
RATING = "rating"
NOTES = "notes"
CONTENT = "content"
GRAPE_TAGS = "grape_tags"
REGION_TAGS = "region_tags"
GRAPE_SOURCE = "grape_source"
CONTENT_VECTOR = "content_vector"

# Fields that exist in both the legacy and the hybrid index, so lexical
# retrieval against the legacy index keeps working.
SELECT_FIELDS = [ID, NAME, GRAPE, REGION, VARIETY, RATING, NOTES]

HNSW_CONFIG_NAME = "wine-hnsw"
VECTOR_PROFILE_NAME = "wine-vector-profile"


def describe_embedding(embedding_deployment: str, dimensions: int, text_version: str) -> str:
    return (
        f"Wine RAG hybrid index; embedding_deployment={embedding_deployment}; "
        f"dimensions={dimensions}; embedding_text={text_version}"
    )


def parse_description(description: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for part in (description or "").split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def build_index(name: str, embedding_deployment: str, dimensions: int, text_version: str) -> SearchIndex:
    fields = [
        SimpleField(name=ID, type=SearchFieldDataType.String, key=True, filterable=True),
        SearchableField(name=NAME, type=SearchFieldDataType.String),
        SearchableField(name=GRAPE, type=SearchFieldDataType.String),
        SearchableField(name=REGION, type=SearchFieldDataType.String),
        SearchableField(name=VARIETY, type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name=RATING, type=SearchFieldDataType.Double, filterable=True, sortable=True, facetable=True),
        SearchableField(name=NOTES, type=SearchFieldDataType.String),
        SearchableField(name=CONTENT, type=SearchFieldDataType.String),
        SimpleField(name=GRAPE_TAGS, type=SearchFieldDataType.Collection(SearchFieldDataType.String),
                    filterable=True, facetable=True),
        SimpleField(name=REGION_TAGS, type=SearchFieldDataType.Collection(SearchFieldDataType.String),
                    filterable=True, facetable=True),
        SimpleField(name=GRAPE_SOURCE, type=SearchFieldDataType.String, filterable=True, facetable=True),
        # Vectors are only used for ranking, never returned, so they are not
        # stored for retrieval; this roughly halves vector storage.
        SearchField(
            name=CONTENT_VECTOR,
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            retrievable=False,
            stored=False,
            vector_search_dimensions=dimensions,
            vector_search_profile_name=VECTOR_PROFILE_NAME,
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name=HNSW_CONFIG_NAME, parameters=HnswParameters(metric="cosine"))],
        profiles=[VectorSearchProfile(name=VECTOR_PROFILE_NAME, algorithm_configuration_name=HNSW_CONFIG_NAME)],
    )
    return SearchIndex(
        name=name,
        description=describe_embedding(embedding_deployment, dimensions, text_version),
        fields=fields,
        vector_search=vector_search,
    )


def compatibility_problems(index: SearchIndex, embedding_deployment: str, dimensions: int,
                           text_version: str) -> List[str]:
    """Reasons why an existing index must not be written to (empty if OK)."""
    problems: List[str] = []
    fields = {fld.name: fld for fld in index.fields or []}
    expected = build_index(index.name, embedding_deployment, dimensions, text_version)
    for wanted in expected.fields:
        if wanted.name not in fields:
            problems.append(f"missing field '{wanted.name}'")
    vector_field = fields.get(CONTENT_VECTOR)
    if vector_field is not None and vector_field.vector_search_dimensions != dimensions:
        problems.append(
            f"'{CONTENT_VECTOR}' has {vector_field.vector_search_dimensions} dimensions, "
            f"EMBEDDING_DIMENSIONS is {dimensions}"
        )
    meta = parse_description(index.description or "")
    if meta.get("embedding_deployment") not in (None, embedding_deployment):
        problems.append(
            f"index was built with embedding deployment '{meta['embedding_deployment']}', "
            f"EMBEDDING_DEPLOYMENT is '{embedding_deployment}'"
        )
    if meta.get("embedding_text") not in (None, text_version):
        problems.append(
            f"index was built with embedding text {meta['embedding_text']}, current is {text_version}"
        )
    return problems
