import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")


def normalize_tag(value: str) -> str:
    """Normalise a value for exact-match filtering.

    Lowercases, strips accents, unifies apostrophes and collapses whitespace so
    that "Côtes du Rhône" and "cotes du rhone" produce the same tag. The same
    function is applied when indexing and when building filters.
    """
    value = value.replace("’", "'").replace("‘", "'")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return _WHITESPACE.sub(" ", value).strip().lower()
