import subprocess
import sys

import pytest


def _telemetry_value_after_import(preset):
    setup = "import os; os.environ.pop('MLFLOW_DISABLE_TELEMETRY', None); "
    if preset is not None:
        setup = f"import os; os.environ['MLFLOW_DISABLE_TELEMETRY'] = '{preset}'; "
    code = setup + "import sagemaker_mlflow; print(os.environ.get('MLFLOW_DISABLE_TELEMETRY'))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return result.stdout.strip()


@pytest.mark.parametrize("preset,expected", [(None, "true"), ("false", "false"), ("true", "true")])
def test_telemetry_default_off_and_user_choice_kept(preset, expected):
    assert _telemetry_value_after_import(preset) == expected
