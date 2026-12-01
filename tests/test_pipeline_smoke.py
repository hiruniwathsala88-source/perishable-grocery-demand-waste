import os
from src.main import main
from src.config.config import MODEL_PATH, INFERENCE_OUTPUT_PATH


def test_pipeline_runs_end_to_end():
    main()
    assert os.path.exists(MODEL_PATH)
    assert os.path.exists(INFERENCE_OUTPUT_PATH)
