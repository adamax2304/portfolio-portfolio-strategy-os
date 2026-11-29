"""Quality auditor for Emerging Business Discovery."""
from services.agents.quality_auditor_common import run_mode


def run(cfg, conn, payload, *, client=None, run_id=None, job_name=None):
    return run_mode(
        cfg, conn, "EMERGING", payload, client=client,
        run_id=run_id, job_name=job_name,
    )
