"""Pre-download the configured Hugging Face models so the first request is not slow
(and so air-gapped deployments can bake them into an image).

Usage: python -m scripts.download_models
"""
from app.config import get_settings


def main() -> None:
    s = get_settings()
    cache = s.hf_cache_dir or None
    if s.embedding_backend == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(s.embedding_model, cache_folder=cache)
        print(f"embedding model ready: {s.embedding_model}")
    if s.phi_ner_model:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        AutoTokenizer.from_pretrained(s.phi_ner_model, cache_dir=cache)
        AutoModelForTokenClassification.from_pretrained(s.phi_ner_model, cache_dir=cache)
        print(f"PHI NER model ready: {s.phi_ner_model}")
    if s.eval_mode == "nli":
        from sentence_transformers import CrossEncoder

        CrossEncoder(s.nli_model, cache_folder=cache)
        print(f"NLI judge model ready: {s.nli_model}")


if __name__ == "__main__":
    main()
