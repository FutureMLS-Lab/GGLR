"""Config-driven pure-data validation adapter for Charlie-MoE checkpoints.

The existing validation ``main`` and observers remain the implementation owner;
this module only supplies a contract-driven collector setup for one selected
Charlie-MoE method at a time.
"""

from __future__ import annotations

import os
from pathlib import Path

from flame import train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics as metrics


def configure_reused_collectors() -> None:
    os.environ["FORMAL_V3_VALIDATION_SUITE_CONFIG"] = str(
        Path(os.environ["FORMAL_V3_VALIDATION_SUITE_CONFIG"]).resolve()
    )


def main() -> None:
    configure_reused_collectors()
    metrics.main()


if __name__ == "__main__":
    main()
