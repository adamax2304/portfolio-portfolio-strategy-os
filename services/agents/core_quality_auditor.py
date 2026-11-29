"""Quality auditor for CORE portfolio research and allocation workflow."""
from services.agents.quality_auditor_common import run_mode


def run(cfg, conn, payload, *, client=None, run_id=None, job_name=None):
    return run_mode(
        cfg, conn, "CORE", payload, client=client,
        run_id=run_id, job_name=job_name,
    )
