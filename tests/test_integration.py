# tests/test_integration.py

from src.pipeline.ambedkargpt import AmbedkarGPTPipeline

def test_pipeline_run():
    pipeline = AmbedkarGPTPipeline("config.yaml")
    # Use a dummy query
    answer = pipeline.run("Who was B.R. Ambedkar?")
    assert isinstance(answer, str)
    assert len(answer) > 0
